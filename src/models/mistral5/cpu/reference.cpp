// src/models/mistral5/cpu/reference.cpp
#include "models/mistral5/cpu/reference.hpp"

#include "basalt/ggml/ggml.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>

namespace basalt::models::mistral5::cpu {
namespace {

inline float sigmoidf(float x) { return 1.f / (1.f + std::exp(-x)); }
inline float siluf(float x) { return x / (1.f + std::exp(-x)); }
inline float softplusf(float x) { return x > 20.f ? x : std::log1p(std::exp(x)); }
/// llama.cpp's build_relu_clamp(16) then sqr: relu(16 * tanh(x/16))^2.
inline float relu_sq(float x) {
    const float y = 16.f * std::tanh(x / 16.f);
    const float z = y > 0.f ? y : 0.f;
    return z * z;
}

/// y = x / sqrt(mean(x^2) + eps) * w  (w may be null)
void rms_norm(const float* x, const float* w, float* y, int64_t n, float eps) {
    double s = 0.0;
    for (int64_t i = 0; i < n; ++i) s += (double) x[i] * x[i];
    const float r = 1.f / std::sqrt((float) (s / (double) n) + eps);
    for (int64_t i = 0; i < n; ++i) y[i] = x[i] * r * (w ? w[i] : 1.f);
}

/// build_gdn_l2_norm: x / sqrt(sum(x^2) + eps)
void l2_norm_row(float* x, int64_t n, float eps) {
    double s = 0.0;
    for (int64_t i = 0; i < n; ++i) s += (double) x[i] * x[i];
    const float r = 1.f / std::sqrt((float) s + eps);
    for (int64_t i = 0; i < n; ++i) x[i] *= r;
}

/// LLM_NORM: (x - mean) / sqrt(var + eps) * w + b
void layer_norm(const float* x, const float* w, const float* b, float* y, int64_t n, float eps) {
    double m = 0.0;
    for (int64_t i = 0; i < n; ++i) m += x[i];
    m /= (double) n;
    double v = 0.0;
    for (int64_t i = 0; i < n; ++i) v += ((double) x[i] - m) * ((double) x[i] - m);
    v /= (double) n;
    const float r = 1.f / std::sqrt((float) v + eps);
    for (int64_t i = 0; i < n; ++i) y[i] = ((float) ((double) x[i] - m)) * r * w[i] + b[i];
}

/// MISTRAL5_REF_TRACE=<block> prints the block's intermediate statistics (the oracle's own CB log's fields).
int trace_block() {
    static const int b = [] {
        const char* e = std::getenv("MISTRAL5_REF_TRACE");
        return e ? std::atoi(e) : -1;
    }();
    return b;
}

void traceb(int64_t l, const char* name, const float* v, int64_t n) {
    const char* e = std::getenv("MISTRAL5_REF_TRACE_BLOCKS");
    if (!e) return;
    double s = 0.0, m = 0.0;
    float mx = -1e30f, mn = 1e30f;
    for (int64_t i = 0; i < n; ++i) {
        const float x = v[i];
        s += (double) x * x;
        m += x;
        if (x > mx) mx = x;
        if (x < mn) mn = x;
    }
    std::fprintf(stderr, "BL %lld %s rms=%.6f mean=%.6f min=%.4f max=%.4f v0=%.5f v1=%.5f\n", (long long) l, name,
                 std::sqrt(s / (double) n), m / (double) n, mn, mx, v[0], n > 1 ? v[1] : 0.f);
}

void trace(const char* name, const float* v, int64_t n) {
    if (n <= 0) return;
    double s = 0.0, m = 0.0;
    float mx = -1e30f, mn = 1e30f;
    for (int64_t i = 0; i < n; ++i) {
        const float x = v[i];
        s += (double) x * x;
        m += x;
        if (x > mx) mx = x;
        if (x < mn) mn = x;
    }
    std::fprintf(stderr, "TR %-18s rms=%.6f mean=%.6f min=%.4f max=%.4f v0=%.5f v1=%.5f\n", name,
                 std::sqrt(s / (double) n), m / (double) n, mn, mx, v[0], n > 1 ? v[1] : 0.f);
}

int64_t gdp_channels(const Geometry& g) { return g.gdp_head * (g.gdp_d + g.gdp_r * (g.gdp_d + g.gdp_v)); }

}  // namespace

const Tensor* Reference::tensor(const std::string& name, std::string& err) {
    auto it = tensors_.find(name);
    if (it != tensors_.end()) return &it->second;
    Tensor t;
    if (!reader_.read(name, t, err)) return nullptr;
    return &tensors_.emplace(name, std::move(t)).first->second;
}

const Mat* Reference::mat(const std::string& name, std::string& err) {
    const Tensor* t = tensor(name, err);
    if (!t) return nullptr;
    auto it = mats_.find(name);
    if (it != mats_.end()) return &it->second;
    Mat m;
    if (!as_mat(*t, m, err)) return nullptr;
    return &mats_.emplace(name, m).first->second;
}

const float* Reference::f32(const std::string& name, std::string& err) {
    auto it = decoded_.find(name);
    if (it != decoded_.end()) return it->second.data();
    const Mat* m = mat(name, err);
    if (!m) return nullptr;
    std::vector<float> v;
    if (!to_f32(*m, v, err)) return nullptr;
    return decoded_.emplace(name, std::move(v)).first->second.data();
}

bool Reference::row_f32(const std::string& name, int64_t row, std::vector<float>& out, std::string& err) {
    const Mat* m = mat(name, err);
    if (!m) return false;
    out.assign((size_t) m->ne0, 0.f);
    if (m->type == kTypeF32) {
        std::memcpy(out.data(), m->row(row), (size_t) m->ne0 * 4);
        return true;
    }
    const ggml_type_traits* t = ggml_get_type_traits((ggml_type) m->type);
    if (m->type == kTypeF16 || m->type == kTypeBF16) {
        const uint16_t* h = (const uint16_t*) m->row(row);
        for (int64_t i = 0; i < m->ne0; ++i) {
            if (m->type == kTypeF16) {
                out[(size_t) i] = ggml_fp16_to_fp32(h[i]);
            } else {
                const uint32_t u = (uint32_t) h[i] << 16;
                std::memcpy(&out[(size_t) i], &u, 4);
            }
        }
        return true;
    }
    if (!t || !t->to_float) {
        err = "no dequantizer for " + name;
        return false;
    }
    t->to_float(m->row(row), out.data(), m->ne0);
    return true;
}

bool Reference::expert(int64_t layer, int64_t which, std::string& err) {
    auto& have = expert_have_[layer];
    if ((int64_t) have.size() != pack_.g.n_expert) have.assign((size_t) pack_.g.n_expert, 0);
    if (have[(size_t) which]) return true;
    auto& blobs = expert_blobs_[layer];
    if (blobs.size() != (size_t) pack_.g.n_expert) blobs.resize((size_t) pack_.g.n_expert);
    Tensor up, down;
    if (!reader_.read_expert(layer, which, up, down, err)) return false;
    blobs[(size_t) which][0] = std::move(up);
    blobs[(size_t) which][1] = std::move(down);
    have[(size_t) which] = 1;
    return true;
}

bool Reference::open(const std::string& path, std::string& err) {
    if (!pack_.open(path, err)) return false;
    if (!reader_.open(pack_, err)) return false;
    const Geometry& g = pack_.g;
    const int64_t n = g.n_block;
    conv_state_.assign((size_t) n, {});
    ssm_state_.assign((size_t) n, {});
    k_cache_.assign((size_t) n, {});
    v_cache_.assign((size_t) n, {});
    idx_k_.assign((size_t) n, {});
    streams_.assign((size_t) (g.n_stream * g.n_embd), 0.f);
    for (int64_t l = 0; l < n; ++l) {
        if (pack_.blocks[(size_t) l].mixer != Mixer::Gdp) continue;
        conv_state_[(size_t) l].assign((size_t) ((g.gdp_conv - 1) * gdp_channels(g)), 0.f);
        ssm_state_[(size_t) l].assign((size_t) (g.gdp_head * g.gdp_d * g.gdp_d), 0.f);
    }
    return true;
}

void Reference::reset() {
    std::fill(streams_.begin(), streams_.end(), 0.f);
    for (auto& s : conv_state_) s.assign(s.size(), 0.f);
    for (auto& s : ssm_state_) s.assign(s.size(), 0.f);
    for (auto& c : k_cache_) c.clear();
    for (auto& c : v_cache_) c.clear();
    for (auto& c : idx_k_) c.clear();
    n_past_ = 0;
}

std::vector<float> Reference::linear(const std::string& name, const std::vector<float>& x, int64_t n_out,
                                     std::string& err) {
    std::vector<float> y((size_t) n_out, 0.f);
    const Mat* m = mat(name, err);
    if (!m || m->ne1 != n_out || m->ne0 != (int64_t) x.size()) {
        if (err.empty()) err = "linear " + name + ": shape mismatch";
        return {};
    }
    if (!gemm(*m, x.data(), 1, y.data(), err)) return {};
    return y;
}

std::vector<float> Reference::hc_read(const std::string& prefix, const std::string& weights, const std::string& norm,
                                      std::string& err) {
    const Geometry& g = pack_.g;
    const int64_t E = g.n_embd;
    const float* w = f32(prefix + weights, err);
    const float* nw = f32(prefix + norm, err);
    if (!w || !nw) return {};
    const int64_t ns = (int64_t) pack_.g.n_stream;
    std::vector<float> sum((size_t) E, 0.f);
    for (int64_t s = 0; s < ns; ++s) {
        const float* st = streams_.data() + s * E;
        const float ws = w[s];
        for (int64_t i = 0; i < E; ++i) sum[(size_t) i] += ws * st[i];
    }
    std::vector<float> out((size_t) E);
    rms_norm(sum.data(), nw, out.data(), E, g.rms_eps);
    return out;
}

void Reference::hc_write(const std::string& prefix, const std::string& mix, const std::string& weights,
                         const std::vector<float>& u, std::string& err) {
    const int64_t E = pack_.g.n_embd, ns = pack_.g.n_stream;
    const float* mx = f32(prefix + mix, err);
    const float* w = f32(prefix + weights, err);
    if (!mx || !w) return;
    std::vector<float> next((size_t) (ns * E), 0.f);
    for (int64_t i = 0; i < ns; ++i) {
        float* dst = next.data() + i * E;
        for (int64_t k = 0; k < ns; ++k) {
            const float c = mx[i * ns + k];
            const float* src = streams_.data() + k * E;
            for (int64_t j = 0; j < E; ++j) dst[j] += c * src[j];
        }
        const float wi = w[i];
        for (int64_t j = 0; j < E; ++j) dst[j] += wi * u[(size_t) j];
    }
    streams_.swap(next);
}

std::vector<float> Reference::gdp(int64_t l, const std::vector<float>& x, std::string& err) {
    const Geometry& g = pack_.g;
    const std::string pre = "blk." + std::to_string(l) + ".";
    const int64_t h = g.gdp_head, d = g.gdp_d, v = g.gdp_v, r = g.gdp_r;
    const int64_t C = gdp_channels(g);
    const int64_t E = g.n_embd;
    std::vector<float> qkv((size_t) C, 0.f);
    const Mat* wq = mat(pre + "attn_q.weight", err);
    const Mat* wk = mat(pre + "attn_k.weight", err);
    const Mat* wv = mat(pre + "attn_v.weight", err);
    if (!wq || !wk || !wv) return {};
    if (!gemm(*wq, x.data(), 1, qkv.data(), err)) return {};
    if (!gemm(*wk, x.data(), 1, qkv.data() + h * d, err)) return {};
    if (!gemm(*wv, x.data(), 1, qkv.data() + h * d * (1 + r), err)) return {};
    const bool tr = trace_block() == l;
    if (tr) {
        trace("wq", qkv.data(), h * d);
        trace("wk", qkv.data() + h * d, h * d * r);
        trace("wv", qkv.data() + h * d * (1 + r), h * v * r);
    }

    // 4-tap causal conv, state of the 3 previous rows
    const float* cw = f32(pre + "ssm_conv1d.weight", err);
    if (!cw) return {};
    auto& st = conv_state_[(size_t) l];
    std::vector<float> mixed((size_t) C);
    for (int64_t c = 0; c < C; ++c) {
        const float* row = cw + c * g.gdp_conv;
        float acc = 0.f;
        for (int64_t j = 0; j < g.gdp_conv - 1; ++j) acc += row[j] * st[(size_t) (j * C + c)];
        acc += row[g.gdp_conv - 1] * qkv[(size_t) c];
        mixed[(size_t) c] = siluf(acc);
    }
    for (int64_t j = 0; j < g.gdp_conv - 2; ++j)
        std::copy(st.begin() + (size_t) ((j + 1) * C), st.begin() + (size_t) ((j + 2) * C), st.begin() + (size_t) (j * C));
    std::copy(qkv.begin(), qkv.end(), st.begin() + (size_t) ((g.gdp_conv - 2) * C));

    if (tr) trace("mixed", mixed.data(), C);
    // q: h heads of d, one step (the last one: the earlier steps' q is zero)
    std::vector<float> q((size_t) (h * d));
    std::copy(mixed.begin(), mixed.begin() + h * d, q.begin());
    for (int64_t hh = 0; hh < h; ++hh) l2_norm_row(q.data() + hh * d, d, 1e-6f);
    // k: r steps x h heads of d, each l2-normalised
    std::vector<float> k((size_t) (r * h * d));
    std::copy(mixed.begin() + h * d, mixed.begin() + h * d + r * h * d, k.begin());
    for (int64_t i = 0; i < r * h; ++i) l2_norm_row(k.data() + i * d, d, 1e-6f);
    // v: r steps x h heads of v (zero-padded to d)
    const float* vbase = mixed.data() + h * d * (1 + r);

    // beta (h*r, [step][head]) and g (h)
    std::vector<float> beta = linear(pre + "ssm_beta.weight", x, h * r, err);
    if (beta.empty() && !err.empty()) return {};
    for (float& b : beta) b = sigmoidf(b);
    std::vector<float> alpha = linear(pre + "ssm_alpha.weight", x, h, err);
    if (alpha.empty() && !err.empty()) return {};
    const float* dtb = f32(pre + "ssm_dt.bias", err);
    const float* sa = f32(pre + "ssm_a.weight", err);
    if (!dtb || !sa) return {};
    std::vector<float> gval((size_t) h);
    for (int64_t hh = 0; hh < h; ++hh) gval[(size_t) hh] = softplusf(alpha[(size_t) hh] + dtb[hh]) * sa[hh];
    if (tr) {
        trace("q", q.data(), h * d);
        trace("k", k.data(), r * h * d);
        trace("beta", beta.data(), h * r);
        trace("g", gval.data(), h);
    }

    // the recurrence: r steps, decaying at step 0, read at step r-1
    std::vector<float> out((size_t) (h * v), 0.f);
    float* S = ssm_state_[(size_t) l].data();
    std::vector<float> kv((size_t) d), delta((size_t) d);
    for (int64_t hh = 0; hh < h; ++hh) {
        float* Sh = S + hh * d * d;
        for (int64_t step = 0; step < r; ++step) {
            const float gs = step == 0 ? std::exp(gval[(size_t) hh]) : 1.f;
            const float bs = beta[(size_t) (step * h + hh)];
            const float* ks = k.data() + (step * h + hh) * d;
            const float* vs = vbase + (step * h + hh) * v;
            for (int64_t col = 0; col < d; ++col) {
                float acc = 0.f;
                for (int64_t i = 0; i < d; ++i) acc += Sh[i * d + col] * ks[i];
                kv[(size_t) col] = acc;
            }
            for (int64_t col = 0; col < d; ++col) {
                const float vv = col < v ? vs[col] : 0.f;
                delta[(size_t) col] = (vv - gs * kv[(size_t) col]) * bs;
            }
            for (int64_t col = 0; col < d; ++col) {
                float* sc = Sh + col;
                const float dc = delta[(size_t) col];
                for (int64_t i = 0; i < d; ++i) sc[i * d] = gs * sc[i * d] + ks[i] * dc;
            }
            if (step == r - 1) {
                // the op scales its output by 1/sqrt(S_v) (ggml-cuda/gated_delta_net.cu)
                const float qscale = 1.f / std::sqrt((float) d);
                const float* qh = q.data() + hh * d;
                for (int64_t col = 0; col < v; ++col) {
                    float acc = 0.f;
                    for (int64_t i = 0; i < d; ++i) acc += Sh[i * d + col] * qh[i];
                    out[(size_t) (hh * v + col)] = acc * qscale;
                }
            }
        }
    }
    if (tr) trace("delta_out", out.data(), h * v);
    // output gate, per-head RMSNorm, ssm_norm
    const std::vector<float> gate = linear(pre + "attn_gate.weight", x, h * v, err);
    if (gate.empty() && !err.empty()) return {};
    for (size_t i = 0; i < out.size(); ++i) out[i] *= siluf(gate[i]);
    if (tr) trace("gated", out.data(), h * v);
    const float* sn = f32(pre + "ssm_norm.weight", err);
    if (!sn) return {};
    std::vector<float> normed((size_t) (h * v));
    for (int64_t hh = 0; hh < h; ++hh)
        rms_norm(out.data() + hh * v, nullptr, normed.data() + hh * v, v, g.rms_eps);
    if (tr) trace("ssm_normed", normed.data(), h * v);
    for (size_t i = 0; i < normed.size(); ++i) normed[i] *= sn[i];
    std::vector<float> gdpo = linear(pre + "attn_output.weight", normed, E, err);
    if (tr && !gdpo.empty()) trace("gdp_wo", gdpo.data(), E);
    return gdpo;
}

std::vector<float> Reference::attention(int64_t l, int64_t pos, const std::vector<float>& x, std::string& err) {
    const Geometry& g = pack_.g;
    const std::string pre = "blk." + std::to_string(l) + ".";
    const int64_t E = g.n_embd, hd = g.head_dim, nh = g.n_head;
    const std::vector<float> qv = linear(pre + "attn_q.weight", x, nh * hd, err);
    if (qv.empty() && !err.empty()) return {};
    const std::vector<float> kv_ = linear(pre + "attn_k.weight", x, hd, err);
    if (kv_.empty() && !err.empty()) return {};
    const std::vector<float> vv = linear(pre + "attn_v.weight", x, hd, err);
    if (vv.empty() && !err.empty()) return {};

    // the indexer key of this position, always stored
    {
        const std::vector<float> kraw = linear(pre + "indexer.attn_k.weight", x, g.idx_dim, err);
        if (kraw.empty() && !err.empty()) return {};
        const float* kn = f32(pre + "indexer.k_norm.weight", err);
        const float* kb = f32(pre + "indexer.k_norm.bias", err);
        if (!kn || !kb) return {};
        std::vector<float> kln((size_t) g.idx_dim);
        layer_norm(kraw.data(), kn, kb, kln.data(), g.idx_dim, g.idx_eps);
        idx_k_[(size_t) l].insert(idx_k_[(size_t) l].end(), kln.begin(), kln.end());
    }
    k_cache_[(size_t) l].insert(k_cache_[(size_t) l].end(), kv_.begin(), kv_.end());
    v_cache_[(size_t) l].insert(v_cache_[(size_t) l].end(), vv.begin(), vv.end());
    const int64_t kv_len = pos + 1;

    // which positions may be attended: all of them up to the indexer's top-k, else its top-2048
    std::vector<int32_t> allowed;
    if (kv_len <= g.idx_topk) {
        allowed.resize((size_t) kv_len);
        for (int64_t j = 0; j < kv_len; ++j) allowed[(size_t) j] = (int32_t) j;
    } else {
        const float* qn = f32(pre + "indexer.q_norm.weight", err);
        const float* qb = f32(pre + "indexer.q_norm.bias", err);
        if (!qn || !qb) return {};
        std::vector<float> xq((size_t) E);
        layer_norm(x.data(), qn, qb, xq.data(), E, g.idx_eps);
        const Mat* qb_m = mat(pre + "indexer.attn_q_b.weight", err);
        if (!qb_m) return {};
        std::vector<float> qidx((size_t) (g.idx_head * g.idx_dim), 0.f);
        if (!gemm(*qb_m, xq.data(), 1, qidx.data(), err)) return {};
        const std::vector<float> wraw = linear(pre + "indexer.proj.weight", x, g.idx_head, err);
        if (wraw.empty() && !err.empty()) return {};
        const float wscale = 1.f / std::sqrt((float) (g.idx_dim * g.idx_head));
        std::vector<std::pair<float, int32_t>> scores((size_t) kv_len);
        const auto& kk = idx_k_[(size_t) l];
        for (int64_t j = 0; j < kv_len; ++j) {
            const float* kj = kk.data() + j * g.idx_dim;
            float sc = 0.f;
            for (int64_t hh = 0; hh < g.idx_head; ++hh) {
                const float* qh = qidx.data() + hh * g.idx_dim;
                float dot = 0.f;
                for (int64_t i = 0; i < g.idx_dim; ++i) dot += qh[i] * kj[i];
                sc += wraw[(size_t) hh] * wscale * (dot > 0.f ? dot : 0.f);
            }
            scores[(size_t) j] = {sc, (int32_t) j};
        }
        const int64_t keep = g.idx_topk < kv_len ? g.idx_topk : kv_len;
        std::partial_sort(scores.begin(), scores.begin() + keep, scores.end(),
                          [](const auto& a, const auto& b) { return a.first > b.first; });
        allowed.resize((size_t) keep);
        for (int64_t j = 0; j < keep; ++j) allowed[(size_t) j] = scores[(size_t) j].second;
        std::sort(allowed.begin(), allowed.end());
    }

    const float scale = 1.f / std::sqrt((float) hd);
    std::vector<float> outv((size_t) (nh * hd), 0.f);
    const auto& kc = k_cache_[(size_t) l];
    const auto& vc = v_cache_[(size_t) l];
    std::vector<float> sc(allowed.size());
    for (int64_t hh = 0; hh < nh; ++hh) {
        const float* qh = qv.data() + hh * hd;
        float mx = -INFINITY;
        for (size_t j = 0; j < allowed.size(); ++j) {
            const float* kj = kc.data() + (size_t) allowed[j] * hd;
            float dot = 0.f;
            for (int64_t i = 0; i < hd; ++i) dot += qh[i] * kj[i];
            sc[j] = dot * scale;
            mx = sc[j] > mx ? sc[j] : mx;
        }
        double sum = 0.0;
        for (size_t j = 0; j < sc.size(); ++j) {
            sc[j] = std::exp(sc[j] - mx);
            sum += sc[j];
        }
        const float inv = (float) (1.0 / sum);
        float* oh = outv.data() + hh * hd;
        for (size_t j = 0; j < allowed.size(); ++j) {
            const float p = sc[j] * inv;
            const float* vj = vc.data() + (size_t) allowed[j] * hd;
            for (int64_t i = 0; i < hd; ++i) oh[i] += p * vj[i];
        }
    }
    return linear(pre + "attn_output.weight", outv, E, err);
}

std::vector<float> Reference::moe(int64_t l, const std::vector<float>& x, const std::vector<float>& routed,
                                  std::string& err) {
    const Geometry& g = pack_.g;
    const std::string pre = "blk." + std::to_string(l) + ".";
    const int64_t E = g.n_embd, L = g.latent, F = g.n_ff_exp;
    std::vector<float> logits = linear(pre + "ffn_gate_inp.weight", routed, g.n_expert, err);
    if (logits.empty() && !err.empty()) return {};
    const float* bias = f32(pre + "exp_probs_b.bias", err);
    if (!bias) return {};
    std::vector<float> probs(logits.size());
    for (size_t i = 0; i < logits.size(); ++i) probs[i] = sigmoidf(logits[i]);
    std::vector<std::pair<float, int32_t>> sel(probs.size());
    for (size_t i = 0; i < probs.size(); ++i) sel[i] = {probs[i] + bias[i], (int32_t) i};
    const int64_t k = g.n_expert_used;
    std::partial_sort(sel.begin(), sel.begin() + k, sel.end(),
                      [](const auto& a, const auto& b) { return a.first > b.first; });
    std::vector<int32_t> idx((size_t) k);
    double wsum = 0.0;
    for (int64_t j = 0; j < k; ++j) {
        idx[(size_t) j] = sel[(size_t) j].second;
        wsum += probs[(size_t) idx[(size_t) j]];
    }
    const float inv = g.expert_scale / (float) std::max(wsum, 6.103515625e-5);

    std::vector<float> latent = linear(pre + "ffn_latent_down.weight", routed, L, err);
    if (latent.empty() && !err.empty()) return {};
    std::vector<float> combined((size_t) L, 0.f);
    std::vector<float> hbuf((size_t) F);
    for (int64_t j = 0; j < k; ++j) {
        if (!expert(l, idx[(size_t) j], err)) return {};
        const Tensor& up_t = expert_blobs_[l][(size_t) idx[(size_t) j]][0];
        const Tensor& dn_t = expert_blobs_[l][(size_t) idx[(size_t) j]][1];
        Mat up, down;
        if (!as_mat(up_t, up, err) || !as_mat(dn_t, down, err)) return {};
        if (!gemm(up, latent.data(), 1, hbuf.data(), err)) return {};
        for (float& hv : hbuf) hv = relu_sq(hv);
        std::vector<float> y((size_t) L, 0.f);
        if (!gemm(down, hbuf.data(), 1, y.data(), err)) return {};
        const float wj = probs[(size_t) idx[(size_t) j]] * inv;
        for (int64_t i = 0; i < L; ++i) combined[(size_t) i] += wj * y[(size_t) i];
    }
    const float* rn = f32(pre + "ffn_routed_norm.weight", err);
    if (!rn) return {};
    std::vector<float> normed((size_t) L);
    rms_norm(combined.data(), rn, normed.data(), L, g.rms_eps);
    std::vector<float> up_lat = linear(pre + "ffn_latent_up.weight", normed, E, err);
    if (up_lat.empty() && !err.empty()) return {};

    // the shared expert, on the FFN read
    std::vector<float> sh = linear(pre + "ffn_up_shexp.weight", x, F, err);
    if (sh.empty() && !err.empty()) return {};
    for (float& hv : sh) hv = relu_sq(hv);
    std::vector<float> shared = linear(pre + "ffn_down_shexp.weight", sh, E, err);
    if (shared.empty() && !err.empty()) return {};
    for (int64_t i = 0; i < E; ++i) shared[(size_t) i] += up_lat[(size_t) i];
    return shared;
}

std::vector<float> Reference::dense_mlp(int64_t l, const std::vector<float>& x, std::string& err) {
    const Geometry& g = pack_.g;
    const std::string pre = "blk." + std::to_string(l) + ".";
    std::vector<float> h = linear(pre + "ffn_up.weight", x, g.n_ff_dense, err);
    if (h.empty() && !err.empty()) return {};
    const bool tr = trace_block() == l;
    if (tr) trace("ffn_up", h.data(), (int64_t) h.size());
    for (float& hv : h) hv = relu_sq(hv);
    if (tr) trace("ffn_relu_sqr", h.data(), (int64_t) h.size());
    std::vector<float> out = linear(pre + "ffn_down.weight", h, g.n_embd, err);
    if (tr && !out.empty()) trace("ffn_down", out.data(), (int64_t) out.size());
    return out;
}

bool Reference::block(int64_t l, int64_t pos, std::string& err) {
    const Block& b = pack_.blocks[(size_t) l];
    const std::string pre = "blk." + std::to_string(l) + ".";
    std::vector<float> cur = hc_read(pre, "hc_attn_read.weight", "attn_norm.weight", err);
    if (cur.empty()) return false;
    const bool tr = trace_block() == l;
    if (tr) trace("attn_norm", cur.data(), (int64_t) cur.size());
    std::vector<float> shortcut;
    if (b.ffn == Ffn::Moe) {
        shortcut = hc_read(pre, "hc_moe_read.weight", "ffn_pre_exp_norm.weight", err);
        if (shortcut.empty()) return false;
    }
    cur = b.mixer == Mixer::Gdp ? gdp(l, cur, err) : attention(l, pos, cur, err);
    if (cur.empty()) return false;
    hc_write(pre, "hc_attn_mix.weight", "hc_attn_write.weight", cur, err);
    if (!err.empty()) return false;
    if (tr) trace("streams_attn", streams_.data(), (int64_t) streams_.size());
    if (b.ffn != Ffn::None) {
        cur = hc_read(pre, "hc_ffn_read.weight", "ffn_norm.weight", err);
        if (cur.empty()) return false;
        if (tr) trace("ffn_norm", cur.data(), (int64_t) cur.size());
        cur = b.ffn == Ffn::Moe ? moe(l, cur, shortcut, err) : dense_mlp(l, cur, err);
        if (cur.empty()) return false;
        hc_write(pre, "hc_ffn_mix.weight", "hc_ffn_write.weight", cur, err);
        if (!err.empty()) return false;
        if (tr) trace("streams_out", streams_.data(), (int64_t) streams_.size());
        traceb(l, "l_out", streams_.data(), (int64_t) streams_.size());
    }
    return true;
}

bool Reference::row_logits(const std::vector<float>& h, std::vector<float>& logits, std::string& err) {
    const int64_t n = pack_.g.n_vocab;
    logits.assign((size_t) n, 0.f);
    const Mat* m = mat("output.weight", err);
    if (!m || m->ne1 != n || m->ne0 != (int64_t) h.size()) {
        if (err.empty()) err = "output.weight: shape mismatch";
        return false;
    }
    return gemm(*m, h.data(), 1, logits.data(), err);
}

bool Reference::forward(const std::vector<int32_t>& tokens, std::vector<float>* logits, std::string& err) {
    std::vector<std::vector<float>> all;
    if (!run(tokens, false, all, err)) return false;
    if (logits) {
        if (all.empty()) {
            err = "nothing to score";
            return false;
        }
        *logits = std::move(all.back());
    }
    return true;
}

bool Reference::forward_all(const std::vector<int32_t>& tokens, std::vector<std::vector<float>>& logits,
                            std::string& err) {
    return run(tokens, true, logits, err);
}

bool Reference::run(const std::vector<int32_t>& tokens, bool all_positions,
                    std::vector<std::vector<float>>& logits, std::string& err) {
    const Geometry& g = pack_.g;
    const int64_t E = g.n_embd, ns = g.n_stream;
    logits.clear();
    for (size_t ti = 0; ti < tokens.size(); ++ti) {
        const int32_t tok = tokens[ti];
        if (tok < 0 || tok >= g.n_vocab) {
            err = "token " + std::to_string(tok) + " out of range";
            return false;
        }
        std::vector<float> emb;
        if (!row_f32("token_embd.weight", tok, emb, err)) return false;
        if (trace_block() >= 0) trace("embd", emb.data(), (int64_t) emb.size());
        for (int64_t s = 0; s < ns; ++s) std::copy(emb.begin(), emb.end(), streams_.begin() + s * E);
        const int64_t pos = n_past_;
        for (int64_t l = 0; l < g.n_block; ++l)
            if (!block(l, pos, err)) return false;
        if (all_positions || ti + 1 == tokens.size()) {
            const std::vector<float> h = hc_read("", "hc_head_read.weight", "output_norm.weight", err);
            if (h.empty()) return false;
            std::vector<float> lg;
            if (!row_logits(h, lg, err)) return false;
            logits.push_back(std::move(lg));
        }
        ++n_past_;
    }
    return true;
}

}  // namespace basalt::models::mistral5::cpu
