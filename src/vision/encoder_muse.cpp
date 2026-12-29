// src/vision/encoder_muse.cpp - the Muse Glimmer 1.5 ViT reference encoder.
#include "basalt/vision/encoder_cpu.hpp"

#include "gemm_cpu.hpp"
#include "basalt/vision/muse_glimmer_layout.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <thread>

namespace basalt::vision {
namespace {

void parallel_muse(int threads, int count, const std::function<void(int, int)>& fn) {
    threads = std::max(1, std::min(threads, count));
    if (threads <= 1) { fn(0, count); return; }
    std::vector<std::thread> workers;
    workers.reserve((size_t) threads);
    for (int t = 0; t < threads; ++t) {
        const int begin = (int) ((int64_t) count * t / threads);
        const int end = (int) ((int64_t) count * (t + 1) / threads);
        workers.emplace_back([&, begin, end] { fn(begin, end); });
    }
    for (auto& worker : workers) worker.join();
}

void layer_norm_muse(const float* x, const float* w, const float* b, float* y,
                     int rows, int width, float eps, int threads) {
    parallel_muse(threads, rows, [&](int begin, int end) {
        for (int row = begin; row < end; ++row) {
            const float* src = x + (size_t) row * width;
            float* dst = y + (size_t) row * width;
            double sum = 0.0;
            for (int c = 0; c < width; ++c) sum += src[c];
            const float mean = (float) (sum / width);
            double square_sum = 0.0;
            for (int c = 0; c < width; ++c) {
                const double delta = (double) src[c] - mean;
                square_sum += delta * delta;
            }
            const float scale = 1.0f / sqrtf((float) (square_sum / width) + eps);
            for (int c = 0; c < width; ++c) dst[c] = (src[c] - mean) * scale * w[c] + b[c];
        }
    });
}

bool load_muse_f32(const Mmproj& mp, const std::string& name, size_t count,
                   std::vector<float>& out, bool required, float fallback, std::string& err) {
    const TensorRef* tensor = mp.find(name);
    if (tensor == nullptr) {
        if (required) { err = "Muse Glimmer projector is missing " + name; return false; }
        out.assign(count, fallback);
        return true;
    }
    if (tensor->elems() != (int64_t) count) {
        err = "Muse Glimmer tensor " + name + " has an unexpected element count";
        return false;
    }
    return tensor_to_f32(*tensor, out, err);
}

bool load_muse_matrix(const Mmproj& mp, const std::string& name, int64_t in, int64_t out,
                      std::vector<uint16_t>& weights, std::string& err) {
    const TensorRef* tensor = mp.find(name);
    // a matrix is [in, out]; a conv kernel states its inner dims separately ([kw, kh, ch, out])
    int64_t inner = 1;
    const bool rank_ok = tensor != nullptr && !tensor->ne.empty() && tensor->ne.back() == out;
    if (rank_ok) for (size_t d = 0; d + 1 < tensor->ne.size(); ++d) inner *= tensor->ne[d];
    if (!rank_ok || inner != in) {
        err = "Muse Glimmer matrix " + name + " must have shape [" + std::to_string((long long) in) +
              ", " + std::to_string((long long) out) + "]";
        return false;
    }
    return tensor_to_f16(*tensor, weights, err);
}

}  // namespace

bool CpuEncoder::init_muse(const Mmproj& mp, std::string& err) {
    const Hparams& hp = mp.hp();
    if (hp.embd <= 0 || hp.ffn <= 0 || hp.layers <= 0 || hp.heads <= 0 || hp.embd % hp.heads != 0 ||
        hp.patch != 14 || hp.merge != 2 || hp.proj <= 0 || hp.window_side <= 0 ||
        (hp.embd / hp.heads) % 4 != 0 || hp.sparse_factor <= 0) {
        err = "invalid Muse Glimmer vision hyper-parameters";
        return false;
    }

    const int embd = hp.embd, ffn = hp.ffn, input = 3 * hp.patch * hp.patch;
    const TensorRef* position = mp.find("v.position_embd.weight");
    if (position == nullptr || position->ne.size() != 2 || position->ne[0] != embd ||
        position->ne[1] != (int64_t) hp.window_side * hp.window_side) {
        err = "Muse Glimmer position embedding has an incompatible shape";
        return false;
    }

    geometry_ = Geometry{};
    geometry_.patch = hp.patch;
    geometry_.merge = hp.merge;
    geometry_.min_tokens = 1;
    geometry_.max_tokens = hp.max_tokens;
    geometry_.min_pixels = hp.min_pixels;
    geometry_.muse_glimmer = true;
    geometry_.lanczos = hp.use_lanczos;
    geometry_.video_pool_factor = hp.video_pool_factor;
    const int cell = hp.patch * hp.merge;
    geometry_.min_tokens = std::max(1, (hp.min_pixels + cell * cell - 1) / (cell * cell));
    round_ = false;
    for (int c = 0; c < 3; ++c) {
        geometry_.mean[c] = hp.mean[c];
        geometry_.std[c] = hp.std[c];
    }

    if (!load_muse_matrix(mp, "v.patch_embd.weight", input, embd, muse_patch_w0_, err) ||
        !load_muse_matrix(mp, "v.patch_embd.weight.1", input, embd, muse_patch_w1_, err) ||
        !load_muse_f32(mp, "v.patch_embd.bias", (size_t) embd, muse_patch_bias_, false, 0.0f, err) ||
        !load_muse_f32(mp, "v.position_embd.weight", (size_t) embd * hp.window_side * hp.window_side,
                       muse_position_, true, 0.0f, err) ||
        !load_muse_f32(mp, "v.pre_ln.weight", (size_t) embd, muse_pre_ln_w_, false, 1.0f, err) ||
        !load_muse_f32(mp, "v.pre_ln.bias", (size_t) embd, muse_pre_ln_b_, false, 0.0f, err) ||
        !load_muse_f32(mp, "v.post_ln.weight", (size_t) embd, muse_post_ln_w_, false, 1.0f, err) ||
        !load_muse_f32(mp, "v.post_ln.bias", (size_t) embd, muse_post_ln_b_, false, 0.0f, err)) {
        return false;
    }
    if (mp.find("v.pre_ln.weight") == nullptr) {
        muse_pre_ln_w_.clear();
        muse_pre_ln_b_.clear();
    }
    if (mp.find("v.post_ln.weight") == nullptr) {
        muse_post_ln_w_.clear();
        muse_post_ln_b_.clear();
    }

    muse_layers_.clear();
    muse_layers_.resize((size_t) hp.layers);
    for (int layer = 0; layer < hp.layers; ++layer) {
        const std::string prefix = "v.blk." + std::to_string(layer) + ".";
        MuseLayer& dst = muse_layers_[(size_t) layer];
        if (!load_muse_matrix(mp, prefix + "attn_q.weight", embd, embd, dst.q, err) ||
            !load_muse_matrix(mp, prefix + "attn_k.weight", embd, embd, dst.k, err) ||
            !load_muse_matrix(mp, prefix + "attn_v.weight", embd, embd, dst.v, err) ||
            !load_muse_matrix(mp, prefix + "attn_out.weight", embd, embd, dst.out, err) ||
            !load_muse_matrix(mp, prefix + "ffn_up.weight", embd, ffn, dst.up, err) ||
            !load_muse_matrix(mp, prefix + "ffn_down.weight", ffn, embd, dst.down, err) ||
            !load_muse_f32(mp, prefix + "ln1.weight", (size_t) embd, dst.ln1w, true, 0.0f, err) ||
            !load_muse_f32(mp, prefix + "ln1.bias", (size_t) embd, dst.ln1b, false, 0.0f, err) ||
            !load_muse_f32(mp, prefix + "ln2.weight", (size_t) embd, dst.ln2w, true, 0.0f, err) ||
            !load_muse_f32(mp, prefix + "ln2.bias", (size_t) embd, dst.ln2b, false, 0.0f, err) ||
            !load_muse_f32(mp, prefix + "attn_q.bias", (size_t) embd, dst.q_bias, false, 0.0f, err) ||
            !load_muse_f32(mp, prefix + "attn_k.bias", (size_t) embd, dst.k_bias, false, 0.0f, err) ||
            !load_muse_f32(mp, prefix + "attn_v.bias", (size_t) embd, dst.v_bias, false, 0.0f, err) ||
            !load_muse_f32(mp, prefix + "attn_out.bias", (size_t) embd, dst.out_bias, false, 0.0f, err) ||
            !load_muse_f32(mp, prefix + "ffn_up.bias", (size_t) ffn, dst.up_bias, false, 0.0f, err) ||
            !load_muse_f32(mp, prefix + "ffn_down.bias", (size_t) embd, dst.down_bias, false, 0.0f, err)) {
            return false;
        }
    }

    const TensorRef* mm0 = mp.find("mm.0.weight");
    const TensorRef* mm1 = mp.find("mm.1.weight");
    const TensorRef* mm2 = mp.find("mm.2.weight");
    if (mm0 == nullptr || mm1 == nullptr || mm2 == nullptr || mm0->ne.size() != 2 ||
        mm1->ne.size() != 2 || mm2->ne.size() != 2 || mm0->ne[0] != (int64_t) 4 * embd ||
        mm1->ne[0] != mm0->ne[1] || mm2->ne[0] != mm1->ne[1] || mm2->ne[1] != hp.proj) {
        err = "Muse Glimmer projector MLP has incompatible mm.0/mm.1/mm.2 tensor shapes";
        return false;
    }
    muse_mm0_hidden_ = (int) mm0->ne[1];
    muse_mm1_hidden_ = (int) mm1->ne[1];
    if (!load_muse_matrix(mp, "mm.0.weight", 4 * embd, muse_mm0_hidden_, muse_mm0_, err) ||
        !load_muse_matrix(mp, "mm.1.weight", muse_mm0_hidden_, muse_mm1_hidden_, muse_mm1_, err) ||
        !load_muse_matrix(mp, "mm.2.weight", muse_mm1_hidden_, hp.proj, muse_mm2_, err)) {
        return false;
    }

    muse_pos_side_ = hp.window_side;
    muse_ = true;
    hy4_ = false;
    cls_ = false;
    return true;
}

Size CpuEncoder::output_grid(Size canvas, bool video) const {
    if (!muse_) return {canvas.w / 32, canvas.h / 32};
    const int pool = video ? mp_->hp().video_pool_factor : 1;
    const int merge = mp_->hp().merge;
    return {canvas.w / geometry_.patch / pool / merge, canvas.h / geometry_.patch / pool / merge};
}

bool CpuEncoder::encode_muse(const std::vector<float>& patches, Size canvas, std::vector<float>& out, const TapFn& tap) {
    const Hparams& hp = mp_->hp();
    const int embd = hp.embd, ffn = hp.ffn, heads = hp.heads, head_dim = embd / heads;
    const int patch = hp.patch;
    const int grid_w = canvas.w / patch, grid_h = canvas.h / patch;
    const int tokens = grid_w * grid_h;
    const size_t patch_values = (size_t) 3 * patch * patch;
    const bool video = patches.size() == (size_t) tokens * patch_values * 2;
    if (canvas.w <= 0 || canvas.h <= 0 || grid_w * patch != canvas.w || grid_h * patch != canvas.h ||
        patches.size() != (size_t) tokens * patch_values * (video ? 2 : 1)) return false;

    const int pool = video ? hp.video_pool_factor : 1;
    MuseGlimmerLayout layout;
    std::string layout_error;
    if (!muse_glimmer_layout(grid_w, grid_h, muse_pos_side_, pool, layout, layout_error)) return false;

    std::vector<float> x((size_t) tokens * embd), tmp((size_t) tokens * embd), hidden((size_t) tokens * embd);
    std::vector<float> frame0, frame1;
    const float* patch0 = patches.data();
    const float* patch1 = patches.data();
    if (video) {
        frame0.resize((size_t) tokens * patch_values);
        frame1.resize((size_t) tokens * patch_values);
        for (int token = 0; token < tokens; ++token) {
            const float* row = patches.data() + (size_t) token * 2 * patch_values;
            std::memcpy(frame0.data() + (size_t) token * patch_values, row, patch_values * sizeof(float));
            std::memcpy(frame1.data() + (size_t) token * patch_values, row + patch_values, patch_values * sizeof(float));
        }
        patch0 = frame0.data();
        patch1 = frame1.data();
    }
    gemm_f16w(patch0, muse_patch_w0_.data(), x.data(), tokens, embd, (int) patch_values, threads_, round_);
    gemm_f16w(patch1, muse_patch_w1_.data(), tmp.data(), tokens, embd, (int) patch_values, threads_, round_);

    auto pos_axis = [&](int output, int index, int& i0, int& i1, float& fraction) {
        const float source = ((float) index + 0.5f) * (float) muse_pos_side_ / (float) output - 0.5f;
        const float floored = std::floor(source);
        const int base = (int) floored;
        i0 = std::max(0, std::min(base, muse_pos_side_ - 1));
        i1 = std::max(0, std::min(base + 1, muse_pos_side_ - 1));
        fraction = std::max(0.0f, std::min(source - floored, 1.0f));
    };
    for (int token = 0; token < tokens; ++token) {
        const int y = token / grid_w, x_pos = token % grid_w;
        int x0, x1, y0, y1;
        float dx, dy;
        pos_axis(grid_w, x_pos, x0, x1, dx);
        pos_axis(grid_h, y, y0, y1, dy);
        for (int c = 0; c < embd; ++c) {
            const size_t p00 = ((size_t) y0 * muse_pos_side_ + x0) * embd + c;
            const size_t p01 = ((size_t) y0 * muse_pos_side_ + x1) * embd + c;
            const size_t p10 = ((size_t) y1 * muse_pos_side_ + x0) * embd + c;
            const size_t p11 = ((size_t) y1 * muse_pos_side_ + x1) * embd + c;
            const float top = muse_position_[p00] * (1.0f - dx) + muse_position_[p01] * dx;
            const float bottom = muse_position_[p10] * (1.0f - dx) + muse_position_[p11] * dx;
            x[(size_t) token * embd + c] += tmp[(size_t) token * embd + c] +
                muse_patch_bias_[(size_t) c] + top * (1.0f - dy) + bottom * dy;
        }
    }
    if (tap) tap("embed", x.data(), x.size());

    if (!muse_pre_ln_w_.empty())
        layer_norm_muse(x.data(), muse_pre_ln_w_.data(), muse_pre_ln_b_.data(),
                        hidden.data(), tokens, embd, hp.eps, threads_);
    else
        hidden = x;

    std::vector<float> sparse((size_t) tokens * embd);
    for (int token = 0; token < tokens; ++token) {
        const float* src = hidden.data() + (size_t) layout.perm[(size_t) token] * embd;
        std::memcpy(sparse.data() + (size_t) token * embd, src, (size_t) embd * sizeof(float));
    }
    x.swap(sparse);
    if (tap) tap("after_sp_perm", x.data(), x.size());

    std::vector<float> normed((size_t) tokens * embd), q((size_t) tokens * embd);
    std::vector<float> k((size_t) tokens * embd), v((size_t) tokens * embd);
    std::vector<float> attention((size_t) tokens * embd);
    for (int layer = 0; layer < hp.layers; ++layer) {
        const MuseLayer& weights = muse_layers_[(size_t) layer];
        layer_norm_muse(x.data(), weights.ln1w.data(), weights.ln1b.data(), normed.data(),
                        tokens, embd, hp.eps, threads_);
        gemm_f16w(normed.data(), weights.q.data(), q.data(), tokens, embd, embd, threads_, round_);
        gemm_f16w(normed.data(), weights.k.data(), k.data(), tokens, embd, embd, threads_, round_);
        gemm_f16w(normed.data(), weights.v.data(), v.data(), tokens, embd, embd, threads_, round_);

        for (int token = 0; token < tokens; ++token) {
            float* qr = q.data() + (size_t) token * embd;
            float* kr = k.data() + (size_t) token * embd;
            float* vr = v.data() + (size_t) token * embd;
            for (int c = 0; c < embd; ++c) {
                qr[c] += weights.q_bias[(size_t) c];
                kr[c] += weights.k_bias[(size_t) c];
                vr[c] += weights.v_bias[(size_t) c];
            }
            const float pos_w = (float) layout.pos_w[(size_t) token];
            const float pos_h = (float) layout.pos_h[(size_t) token];
            const int axis_dim = head_dim / 2;
            for (int head = 0; head < heads; ++head) {
                float* qh = qr + head * head_dim;
                float* kh = kr + head * head_dim;
                for (int pair = 0; pair < axis_dim / 2; ++pair) {
                    const float inv = powf(hp.rope_theta, -(2.0f * pair) / (float) axis_dim);
                    const float cw = cosf(pos_w * inv), sw = sinf(pos_w * inv);
                    const float q0 = qh[2 * pair], q1 = qh[2 * pair + 1];
                    const float k0 = kh[2 * pair], k1 = kh[2 * pair + 1];
                    qh[2 * pair] = q0 * cw - q1 * sw;
                    qh[2 * pair + 1] = q0 * sw + q1 * cw;
                    kh[2 * pair] = k0 * cw - k1 * sw;
                    kh[2 * pair + 1] = k0 * sw + k1 * cw;

                    const int second = axis_dim + 2 * pair;
                    const float ch = cosf(pos_h * inv), sh = sinf(pos_h * inv);
                    const float q2 = qh[second], q3 = qh[second + 1];
                    const float k2 = kh[second], k3 = kh[second + 1];
                    qh[second] = q2 * ch - q3 * sh;
                    qh[second + 1] = q2 * sh + q3 * ch;
                    kh[second] = k2 * ch - k3 * sh;
                    kh[second + 1] = k2 * sh + k3 * ch;
                }
            }
        }

        const bool global = (layer + 1) % hp.sparse_factor == 0 || layer == hp.layers - 1;
        const float scale = 1.0f / sqrtf((float) head_dim);
        parallel_muse(threads_, tokens * heads, [&](int begin, int end) {
            std::vector<float> scores((size_t) tokens);
            for (int task = begin; task < end; ++task) {
                const int head = task / tokens, token = task % tokens;
                const int key_begin = global ? 0 : layout.window_begin[(size_t) token];
                const int key_end = global ? tokens : layout.window_end[(size_t) token];
                const float* qr = q.data() + (size_t) token * embd + head * head_dim;
                float maximum = -std::numeric_limits<float>::infinity();
                for (int key = key_begin; key < key_end; ++key) {
                    const float* kr = k.data() + (size_t) key * embd + head * head_dim;
                    float sum = 0.0f;
                    for (int d = 0; d < head_dim; ++d) sum += qr[d] * kr[d];
                    const float score = sum * scale;
                    scores[(size_t) (key - key_begin)] = score;
                    maximum = std::max(maximum, score);
                }
                float denom = 0.0f;
                for (int key = key_begin; key < key_end; ++key) {
                    float& score = scores[(size_t) (key - key_begin)];
                    score = expf(score - maximum);
                    denom += score;
                }
                float* dst = attention.data() + (size_t) token * embd + head * head_dim;
                std::fill_n(dst, head_dim, 0.0f);
                const float inv = 1.0f / denom;
                for (int key = key_begin; key < key_end; ++key) {
                    const float probability = scores[(size_t) (key - key_begin)] * inv;
                    const float* vr = v.data() + (size_t) key * embd + head * head_dim;
                    for (int d = 0; d < head_dim; ++d) dst[d] += probability * vr[d];
                }
            }
        });

        gemm_f16w(attention.data(), weights.out.data(), tmp.data(), tokens, embd, embd, threads_, round_);
        for (int token = 0; token < tokens; ++token) {
            float* residual = x.data() + (size_t) token * embd;
            for (int c = 0; c < embd; ++c)
                residual[c] += tmp[(size_t) token * embd + c] + weights.out_bias[(size_t) c];
        }
        if (tap) tap("ffn_inp." + std::to_string(layer), x.data(), x.size());

        layer_norm_muse(x.data(), weights.ln2w.data(), weights.ln2b.data(), normed.data(),
                        tokens, embd, hp.eps, threads_);
        std::vector<float> up((size_t) tokens * ffn);
        gemm_f16w(normed.data(), weights.up.data(), up.data(), tokens, ffn, embd, threads_, round_);
        for (size_t i = 0; i < up.size(); ++i) {
            const float value = up[i] + weights.up_bias[i % (size_t) ffn];
            up[i] = 0.5f * value * (1.0f + erff(value * 0.70710678118654752440f));
        }
        gemm_f16w(up.data(), weights.down.data(), tmp.data(), tokens, embd, ffn, threads_, round_);
        for (int token = 0; token < tokens; ++token) {
            float* residual = x.data() + (size_t) token * embd;
            for (int c = 0; c < embd; ++c)
                residual[c] += tmp[(size_t) token * embd + c] + weights.down_bias[(size_t) c];
        }
        if (tap) tap("layer_out." + std::to_string(layer), x.data(), x.size());
    }

    if (!muse_post_ln_w_.empty()) {
        layer_norm_muse(x.data(), muse_post_ln_w_.data(), muse_post_ln_b_.data(),
                        hidden.data(), tokens, embd, hp.eps, threads_);
        x.swap(hidden);
    }

    std::vector<float> raster((size_t) tokens * embd);
    for (int original = 0; original < tokens; ++original) {
        const float* src = x.data() + (size_t) layout.inv_perm[(size_t) original] * embd;
        std::memcpy(raster.data() + (size_t) original * embd, src, (size_t) embd * sizeof(float));
    }
    if (tap) tap("after_inv_perm", raster.data(), raster.size());

    const int pool_w = layout.pooled_w, pool_h = layout.pooled_h;
    std::vector<float> pooled((size_t) pool_w * pool_h * embd);
    for (int y = 0; y < pool_h; ++y) {
        for (int x_pos = 0; x_pos < pool_w; ++x_pos) {
            float* dst = pooled.data() + ((size_t) y * pool_w + x_pos) * embd;
            if (pool == 1) {
                const float* src = raster.data() + ((size_t) y * grid_w + x_pos) * embd;
                std::memcpy(dst, src, (size_t) embd * sizeof(float));
            } else {
                const int sy = y * pool, sx = x_pos * pool;
                for (int dy = 0; dy < pool; ++dy)
                    for (int dx = 0; dx < pool; ++dx) {
                        const float* src = raster.data() + ((size_t) (sy + dy) * grid_w + sx + dx) * embd;
                        for (int c = 0; c < embd; ++c) dst[c] += src[c] / (float) (pool * pool);
                    }
            }
        }
    }

    const int output_tokens = layout.output_tokens();
    std::vector<float> shuffled((size_t) output_tokens * 4 * embd);
    for (int token = 0; token < output_tokens; ++token) {
        float* dst = shuffled.data() + (size_t) token * 4 * embd;
        for (int sub = 0; sub < 4; ++sub) {
            const int source = layout.ds_perm[(size_t) token * 4 + sub];
            const float* src = pooled.data() + (size_t) source * embd;
            // channel-outer: out[c * 4 + sub] = x[source(sub)][c]
            for (int c = 0; c < embd; ++c) dst[(size_t) c * 4 + sub] = src[c];
        }
    }
    if (tap) tap("pixel_shuffle", shuffled.data(), shuffled.size());

    std::vector<float> mm0((size_t) output_tokens * muse_mm0_hidden_);
    std::vector<float> mm1((size_t) output_tokens * muse_mm1_hidden_);
    out.resize((size_t) output_tokens * hp.proj);
    gemm_f16w(shuffled.data(), muse_mm0_.data(), mm0.data(), output_tokens, muse_mm0_hidden_,
              4 * embd, threads_, round_);
    for (float& value : mm0) value = 0.5f * value * (1.0f + erff(value * 0.70710678118654752440f));
    gemm_f16w(mm0.data(), muse_mm1_.data(), mm1.data(), output_tokens, muse_mm1_hidden_,
              muse_mm0_hidden_, threads_, round_);
    for (float& value : mm1) value = 0.5f * value * (1.0f + erff(value * 0.70710678118654752440f));
    gemm_f16w(mm1.data(), muse_mm2_.data(), out.data(), output_tokens, hp.proj,
              muse_mm1_hidden_, threads_, round_);
    if (tap) tap("out", out.data(), out.size());
    return true;
}

}  // namespace basalt::vision
