#pragma once
// Internal host-side implementation. Include through iq_kernels.cu.
namespace basalt::kernels {

// The rows a down block covers: the n_ff 640 fast paths take 32 (40-call formats) or 16 (type 42); every other width and
// the old kernels run native_down_kernel / native_down_multi_kernel's generic 256-thread path, kIqDownRows a block.
// A grid built from any other count leaves rows of the output unwritten.
inline int down_grid_rows(const NativeExpertLayout& L) {
    if (!g_old_kernels && L.n_ff == 640) return kDown40Type(L.d_type) ? 32 : (L.d_type == 42 ? 16 : kIqDownRows);
    return kIqDownRows;
}

#ifndef IQ_DEV_ONLY   // host side: another translation unit takes only the device code above

void iq_set_old_kernels(bool old) { g_old_kernels = old; }
int native_grouped_gu2() { return g_gu2; }
void native_grouped_set_gu2(int mode) { g_gu2 = mode; }
bool iq_old_kernels() { return g_old_kernels; }
// Retained compatibility controls. GFX900 uses the Wave64 DP4A implementation.
void iq_set_mmvq_mma(bool) {}
bool iq_mmvq_mma() { return false; }
bool iq_mmvq_mma_available() { return false; }
long iq_mmvq_mma_launches() { return 0; }

bool iq_supported(int t) noexcept { return is_iq(t); }
bool embed_type_supported(int t) noexcept { return is_iq(t) || t == 14 || t == 30; }   // Q6_K: the embedding and the expert gate/up

size_t iq_row_bytes(int t, int64_t n) noexcept {
    switch (t) {
        case 41: return (size_t) (n / 128) * sizeof(block_q1_0);
        case 2: return (size_t) (n / 32) * sizeof(block_q4_0);
        case 3: return (size_t) (n / 32) * sizeof(block_q4_1);
        case 34: return (size_t) (n / 256) * sizeof(block_tq1_0);
        case 35: return (size_t) (n / 256) * sizeof(block_tq2_0);
        case 143: return (size_t) (n / 128) * sizeof(block_ptq1_0);
        case 43: return (size_t) n;
        case 16: return (size_t) (n / 256) * sizeof(block_iq2_xxs);
        case 17: return (size_t) (n / 256) * sizeof(block_iq2_xs);
        case 18: return (size_t) (n / 256) * sizeof(block_iq3_xxs);
        case 20: return (size_t) (n / 32) * sizeof(block_iq4_nl);
        case 21: return (size_t) (n / 256) * sizeof(block_iq3_s);
        case 22: return (size_t) (n / 256) * sizeof(block_iq2_s);
        case 29: return (size_t) (n / 256) * sizeof(block_iq1_m);
        case 19: return (size_t) (n / 256) * sizeof(block_iq1_s);
        case 23: return (size_t) (n / 256) * sizeof(block_iq4_xs);
        case 10: return (size_t) (n / 256) * sizeof(block_q2_K);
        case 11: return (size_t) (n / 256) * sizeof(block_q3_K);
        case 42: return (size_t) (n / 64) * sizeof(block_q2_0);
        case 12: return (size_t) (n / 256) * sizeof(block_q4_K);
        case 13: return (size_t) (n / 256) * sizeof(block_q5_K);
        case 14: return (size_t) (n / 256) * sizeof(block_q6_K);
        case 7: return (size_t) (n / 32) * sizeof(block_q5_1);
        case 6: return (size_t) (n / 32) * sizeof(block_q5_0);
        case 8: return (size_t) (n / 32) * sizeof(block_q8_0);
        case 39: return (size_t) (n / 32) * sizeof(block_mxfp4);
        case 40: return (size_t) (n / 64) * sizeof(block_nvfp4);
        case 46: return (size_t) (n / 128) * sizeof(block_mxfp8);
        case 30: return (size_t) n * 2;   // BF16: the token embedding only (iq_embed_rows, iq_dequant_f32)
        default: return 0;
    }
}

void quantize_q8_1_rows(const float* x, int64_t n_rows, int64_t n_cols, void* y, void* stream) {
    const long long n = (long long) n_rows * n_cols;
    if (n <= 0) return;
    quantize_q8_1_kernel<<<(unsigned) ((n + 255) / 256), 256, 0, (hipStream_t) stream>>>(x, (block_q8_1*) y, n);
    check("quantize_q8_1_rows");
}

void quantize_q8_1_rows_copy(const float* x, int64_t n_rows, int64_t n_cols, void* y, const void* src, void* dst,
                             int n_words, void* stream) {
    const long long n = (long long) n_rows * n_cols;
    const unsigned qblocks = (unsigned) ((n + 255) / 256), cblocks = (unsigned) ((n_words + 255) / 256);
    if (qblocks + cblocks == 0) return;
    quantize_q8_1_copy_kernel<<<qblocks + cblocks, 256, 0, (hipStream_t) stream>>>(
        x, (block_q8_1*) y, n, qblocks, (const uint32_t*) src, (uint32_t*) dst, n_words);
    check("quantize_q8_1_rows_copy");
}

void iq_mmvq(int t, const void* w, const void* x_q8_1, float* y, int n_in, int n_out, int ncols, void* stream) {
    const size_t rb = iq_row_bytes(t, n_in);
    hipStream_t s = (hipStream_t) stream;
    const auto* W = (const uint8_t*) w;
    const auto* X = (const block_q8_1*) x_q8_1;
    switch (t) {
#define MMVQ_CASE(T) case T: launch_mmvq<T>(W, rb, X, y, n_in, n_out, ncols, s); break;
        MMVQ_FMTS(MMVQ_CASE)
#undef MMVQ_CASE
        default: basalt::log::error("basalt", "iq_mmvq: type %d is not supported", t); std::exit(1);
    }
    check("iq_mmvq");
}

void iq_dequant_f16(int t, const void* src, int64_t n, uint16_t* dst, void* stream, const float* scale) {
    if (n % 256 != 0 || !is_iq(t)) { basalt::log::error("basalt", "iq_dequant_f16: bad arguments"); std::exit(1); }
    dequant_flat_kernel<__half><<<(unsigned) (n / 256), 32, 0, (hipStream_t) stream>>>(t, src, (__half*) dst, scale);
    check("iq_dequant_f16");
}

namespace {
__global__ void embed_rows_kernel(int ty, const uint8_t* __restrict__ table, const uint8_t* __restrict__ hot,
                                  int64_t n_hot, size_t row_bytes, const int32_t* __restrict__ tokens, int64_t n_embd,
                                  float* __restrict__ y) {
    const int t = blockIdx.y;
    const int64_t b = blockIdx.x;
    const int32_t tok = tokens[t];
    const uint8_t* row = (tok < n_hot ? hot : table) + (size_t) tok * row_bytes;
    dq_dispatch<float>(ty, row, b, y + (size_t) t * n_embd + b * QK_K, threadIdx.x);
}
}  // namespace

void iq_embed_rows(int t, const void* table, size_t row_bytes, const int32_t* tokens, int64_t n_tok, int64_t n_embd,
                   float* out, void* stream, const void* hot, int64_t n_hot) {
    if (n_tok <= 0) return;
    if (n_embd % 256 != 0 || !embed_type_supported(t)) { basalt::log::error("basalt", "iq_embed_rows: bad arguments"); std::exit(1); }
    if (hot == nullptr) n_hot = 0;
    embed_rows_kernel<<<dim3((unsigned) (n_embd / 256), (unsigned) n_tok), 32, 0, (hipStream_t) stream>>>(
        t, (const uint8_t*) table, (const uint8_t*) hot, n_hot, row_bytes, tokens, n_embd, out);
    check("iq_embed_rows");
}

void iq_dequant_f32(int t, const void* src, int64_t n, float* dst, void* stream) {
    if (n % 256 != 0 || !embed_type_supported(t)) { basalt::log::error("basalt", "iq_dequant_f32: bad arguments"); std::exit(1); }
    dequant_flat_kernel<float><<<(unsigned) (n / 256), 32, 0, (hipStream_t) stream>>>(t, src, dst);
    check("iq_dequant_f32");
}

void iq_dequant_gu_f16(int t, const void* gate, const void* up, int64_t n_ff, int64_t n_embd, uint16_t* dst, void* stream,
                       const float* scale, int up_type) {
    if (up_type < 0) up_type = t;
    // checked like the other entry points: an unknown type would leave `dst` unwritten, a wrong prompt and no error
    if (n_embd % 256 != 0 || !is_iq(t) || !is_iq(up_type)) { basalt::log::error("basalt", "iq_dequant_gu_f16: type %d / %d / %lld", t, up_type, (long long) n_embd); std::exit(1); }
    const int64_t per_row = n_embd / 256;
    dequant_gu_kernel<<<dim3((unsigned) (n_ff * per_row), 2), 32, 0, (hipStream_t) stream>>>(t, up_type, gate, up, per_row,
                                                                                           (__half*) dst, scale);
    check("iq_dequant_gu_f16");
}

bool native_expert_supported(int gu_type, int d_type, int64_t n_embd, int64_t n_ff, int up_type) noexcept {
    const int qg = gu_qk(gu_type), qd = d_qk(d_type);
    bool mix = up_type < 0 || up_type == gu_type;
    switch (gu_type * 100 + up_type) {
#define MIX_OK(TG, TU) case TG * 100 + TU: mix = true; break;
        GU_MIX(MIX_OK)
#undef MIX_OK
        default: break;
    }
    return mix && qg > 0 && qd > 0 && is_iq(gu_type) && is_iq(d_type) && n_embd % qg == 0 && n_ff % qd == 0 &&
           n_embd % 256 == 0 && (n_ff * n_embd) % 256 == 0;
}

NativeExpertLayout native_expert_layout(int gu_type, int d_type, int64_t n_embd, int64_t n_ff, float swiglu_limit,
                                        int up_type) {
    NativeExpertLayout L;
    L.swiglu_limit = swiglu_limit;
    L.gu_type = gu_type;
    L.up_type = up_type < 0 ? gu_type : up_type;
    L.d_type = d_type;
    L.n_embd = n_embd;
    L.n_ff = n_ff;
    L.gu_row = iq_row_bytes(gu_type, n_embd);
    L.up_row = iq_row_bytes(L.up_type, n_embd);
    L.d_row = iq_row_bytes(d_type, n_ff);
    L.up_off = (size_t) n_ff * L.gu_row;
    L.down_off = L.up_off + (size_t) n_ff * L.up_row;
    L.bytes = L.down_off + (size_t) n_embd * L.d_row + (gu_type == 40 ? kNvfp4Tail : 0);   // NVFP4's scale tail
    return L;
}

void native_expert_gateless(NativeExpertLayout& L, float cap) {
    L.relu2_cap = cap;
    L.up_off = 0;
    L.down_off = (size_t) L.n_ff * L.up_row;
    L.bytes = L.down_off + (size_t) L.n_embd * L.d_row + (L.gu_type == 40 ? kNvfp4Tail : 0);
}

size_t native_expert_scratch_bytes(int64_t cap, int64_t n_ff) {
    const size_t f = (size_t) cap * (size_t) n_ff * sizeof(float);
    return 3 * ((f + 255) & ~(size_t) 255) + (((size_t) cap * (size_t) (n_ff / 32) * sizeof(block_q8_1) + 255) & ~(size_t) 255);
}


int g_exp_phase = 0;   // the bench: 0 all, 1 gate/up + swiglu + quantize only, 2 down only

void native_expert_set_mode(int mode, int phase) {
    (void) mode;
    g_exp_phase = phase;
}

void native_grouped_set_v1(bool v1) { g_grouped_v1 = v1; }
bool native_grouped_v1() { return g_grouped_v1; }
int native_expert_phase() { return g_exp_phase; }
void native_grouped_set_mma_hint(bool on) {
    // GFX900 uses the Wave64 integer dot-product implementation, not tensor-core MMA.
    (void) on;
}

namespace {

// SwiGLU with a limit, then the q8_1 blocks (the same pass as swiglu_q8_1_entries_kernel): gate is capped above at
// `limit`, up is clamped to [-limit, limit], silu is expf-exact.
template<bool PDL>
__global__ void __launch_bounds__(256) swiglu_clamp_q8_1_entries_kernel(const float* __restrict__ gate,
                                                                        const float* __restrict__ up,
                                                                        const int32_t* __restrict__ grp_start,
                                                                        const int32_t* __restrict__ n_groups, int n_ff,
                                                                        float limit, block_q8_1* __restrict__ hq) {
    if constexpr (PDL) pdl_trigger();
    const long long lo = (long long) grp_start[0] * n_ff, hi = (long long) grp_start[*n_groups] * n_ff;
    if constexpr (PDL) pdl_wait();
    for (long long i = lo + (long long) blockIdx.x * blockDim.x + threadIdx.x; i < hi;
         i += (long long) gridDim.x * blockDim.x) {
        const float g = fminf(gate[i], limit);
        const float u = fmaxf(fminf(up[i], limit), -limit);
        const float h = __fmul_rn(g / (1.0f + expf(-g)), u);
        q8_1_store(h, hq, i);
    }
}

// The softcapped SwiGLU, then the q8_1 blocks (the same pass as swiglu_q8_1_entries_kernel): h = cg tanh(g / cg) sigmoid(g)
// cu tanh(u / cu), in fp32.
__device__ __forceinline__ float fast_tanhf_hip(float x) {
    const float ax = fabsf(x);
    if (ax < 0.125f) {
        const float x2 = x * x;
        return x * (1.0f - x2 * (1.0f / 3.0f - x2 * (2.0f / 15.0f)));
    }
    const float e = __expf(-2.0f * ax);
    return copysignf((1.0f - e) / (1.0f + e), x);
}

template<bool PDL>
__global__ void __launch_bounds__(256) swiglu_softcap_q8_1_entries_kernel(const float* __restrict__ gate,
                                                                          const float* __restrict__ up,
                                                                          const int32_t* __restrict__ grp_start,
                                                                          const int32_t* __restrict__ n_groups, int n_ff,
                                                                          float cg, float cu, block_q8_1* __restrict__ hq) {
    if constexpr (PDL) pdl_trigger();
    const long long lo = (long long) grp_start[0] * n_ff, hi = (long long) grp_start[*n_groups] * n_ff;
    if constexpr (PDL) pdl_wait();
    for (long long i = lo + (long long) blockIdx.x * blockDim.x + threadIdx.x; i < hi;
         i += (long long) gridDim.x * blockDim.x) {
        const float g = gate[i], u = up[i];
        const float h = __fmul_rn(__fmul_rn(cg * fast_tanhf_hip(g / cg), 1.0f / (1.0f + __expf(-g))),
                                  cu * fast_tanhf_hip(u / cu));
        q8_1_store(h, hq, i);
    }
}

// A gateless expert's squared ReLU. The gate/up kernels hold the two halves of one up projection separately.
template<bool PDL>
__global__ void __launch_bounds__(256) relu2_q8_1_entries_kernel(const float* __restrict__ gate, const float* __restrict__ up,
                                                                 const int32_t* __restrict__ grp_start,
                                                                 const int32_t* __restrict__ n_groups, int n_ff, float cap,
                                                                 block_q8_1* __restrict__ hq) {
    if constexpr (PDL) pdl_trigger();
    const long long lo = (long long) grp_start[0] * n_ff, hi = (long long) grp_start[*n_groups] * n_ff;
    if constexpr (PDL) pdl_wait();
    const int half = n_ff / 2;
    for (long long i = lo + (long long) blockIdx.x * blockDim.x + threadIdx.x; i < hi;
         i += (long long) gridDim.x * blockDim.x) {
        const long long e = i / n_ff;
        const int c = (int) (i - e * n_ff);
        const float u = c < half ? gate[e * half + c] : up[e * half + c - half];
        const float r = fmaxf(cap * tanhf(u / cap), 0.0f);
        q8_1_store(__fmul_rn(r, r), hq, i);
    }
}

enum class Act { Plain, Clamp, Softcap, Relu2 };

// native_expert_grouped's body; ACT selects the activation at compile time, so the plain instantiation is the original
// launch sequence.
template<Act ACT>
void grouped_impl(const NativeExpertLayout& L, const unsigned long long* grp_ptr, const int32_t* grp_start,
                  const int32_t* n_groups, const int32_t* ent_dst, const int32_t* ent_tok, int64_t cap_groups,
                  int64_t cap_entries, const void* x_q8_1, void* scratch, float* out, void* stream,
                  int64_t grid_groups, [[maybe_unused]] float limit) {
    constexpr bool CLAMP = ACT == Act::Clamp;
    if (cap_groups <= 0 || cap_entries <= 0) return;
    if (L.n_ff % 32 != 0) { basalt::log::error("basalt", "native_expert_grouped: n_ff %lld", (long long) L.n_ff); std::exit(1); }
    hipStream_t s = (hipStream_t) stream;
    const size_t f = (size_t) cap_entries * (size_t) L.n_ff * sizeof(float), fa = (f + 255) & ~(size_t) 255;
    float* gate = (float*) scratch;
    float* up = (float*) ((uint8_t*) scratch + fa);
    float* h = (float*) ((uint8_t*) scratch + 2 * fa);
    block_q8_1* hq = (block_q8_1*) ((uint8_t*) scratch + 3 * fa);
    const auto* X = (const block_q8_1*) x_q8_1;
    const bool v1 = g_grouped_v1;
    const bool chain = g_gu2 >= 2 && !v1 && !g_old_kernels;   // SwiGLU and down as dependents
    int64_t gy = (v1 || grid_groups <= 0 || grid_groups > cap_groups) ? cap_groups : grid_groups;
    if (chain && grid_groups <= 0 && g_dec_gy > 0 && gy > g_dec_gy) gy = g_dec_gy;
    NativeExpertLayout Lh = L;
    if constexpr (ACT == Act::Relu2) {
        Lh.n_ff = L.n_ff / 2;
        Lh.gu_row = L.up_row;
        Lh.up_off = L.up_off + (size_t) Lh.n_ff * L.up_row;
    }
    const NativeExpertLayout& Lg = Lh;
    const dim3 ggu((unsigned) ((2 * Lg.n_ff + GU_ROWS - 1) / GU_ROWS), (unsigned) gy);
    if (g_exp_phase != 2) {
    if constexpr (ACT == Act::Relu2) {
        if (L.up_type != L.gu_type || L.n_ff % 64 != 0 || !(L.relu2_cap > 0.0f)) {
            basalt::log::error("basalt", "native_expert_grouped: gateless experts need one type, positive cap and n_ff %% 64 == 0");
            std::exit(1);
        }
    }
    if (L.up_type != L.gu_type) {   // a mixed layer: the gu2 rows only
        if (v1 || !g_gu2 || g_old_kernels || !gu2_usable(L)) {
            basalt::log::error("basalt", "native_expert_grouped: gate %d / up %d rows need the default kernels",
                               L.gu_type, L.up_type);
            std::exit(1);
        }
        const dim3 g2((unsigned) ((2 * L.n_ff + GU2_ROWS - 1) / GU2_ROWS), ggu.y);
        switch (L.gu_type * 100 + L.up_type) {
#define GU_MIX_CASE(TG, TU) case TG * 100 + TU: \
            native_gu2_kernel<TG, TU><<<g2, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up); break;
            GU_MIX(GU_MIX_CASE)
#undef GU_MIX_CASE
            default: basalt::log::error("basalt", "native_expert_grouped: gate %d / up %d", L.gu_type, L.up_type); std::exit(1);
        }
    } else
    switch (L.gu_type) {
#define GU_CASE(T) case T: launch_gu<T>(ggu, s, grp_ptr, grp_start, n_groups, ent_tok, X, Lg, gate, up, !v1, cap_groups, cap_entries); break;
        GU_FMTS(GU_CASE)
#undef GU_CASE
        default: basalt::log::error("basalt", "native_expert_grouped: gate/up type %d", L.gu_type); std::exit(1);
    }
    check("native_expert_grouped/gu");
    const long long nh = (long long) cap_entries * L.n_ff;
    const bool sw_v1 = v1;
    if constexpr (ACT == Act::Relu2) {
        if (chain)
            launch_dependent(relu2_q8_1_entries_kernel<true>, dim3((unsigned) ((nh + 255) / 256)), s, (const float*) gate,
                             (const float*) up, grp_start, n_groups, (int) L.n_ff, L.relu2_cap, hq);
        else
            relu2_q8_1_entries_kernel<false><<<(unsigned) ((nh + 255) / 256), 256, 0, s>>>(
                gate, up, grp_start, n_groups, (int) L.n_ff, L.relu2_cap, hq);
    } else if constexpr (ACT == Act::Softcap) {
        if (chain)
            launch_dependent(swiglu_softcap_q8_1_entries_kernel<true>, dim3((unsigned) ((nh + 255) / 256)), s,
                             (const float*) gate, (const float*) up, grp_start, n_groups, (int) L.n_ff, L.gate_softcap,
                             L.up_softcap, hq);
        else
            swiglu_softcap_q8_1_entries_kernel<false><<<(unsigned) ((nh + 255) / 256), 256, 0, s>>>(
                gate, up, grp_start, n_groups, (int) L.n_ff, L.gate_softcap, L.up_softcap, hq);
    } else if constexpr (CLAMP) {
        if (chain)
            launch_dependent(swiglu_clamp_q8_1_entries_kernel<true>, dim3((unsigned) ((nh + 255) / 256)), s,
                             (const float*) gate, (const float*) up, grp_start, n_groups, (int) L.n_ff, limit, hq);
        else
            swiglu_clamp_q8_1_entries_kernel<false><<<(unsigned) ((nh + 255) / 256), 256, 0, s>>>(
                gate, up, grp_start, n_groups, (int) L.n_ff, limit, hq);
    } else if (sw_v1) {
        swiglu_entries_kernel<<<(unsigned) ((nh + 255) / 256), 256, 0, s>>>(gate, up, h, nh);
        quantize_q8_1_kernel<<<(unsigned) ((nh + 255) / 256), 256, 0, s>>>(h, hq, nh);
    } else if (chain) {
        launch_dependent(swiglu_q8_1_entries_pdl_kernel, dim3((unsigned) ((nh + 255) / 256)), s, (const float*) gate,
                         (const float*) up, grp_start, n_groups, (int) L.n_ff, hq);
    } else {
        swiglu_q8_1_entries_kernel<<<(unsigned) ((nh + 255) / 256), 256, 0, s>>>(gate, up, grp_start, n_groups,
                                                                                (int) L.n_ff, hq);
    }
    check("native_expert_grouped/swiglu");
    }
    if (g_exp_phase == 1) return;
    const int d_rows = down_grid_rows(L);
    const dim3 gd((unsigned) ((L.n_embd + d_rows - 1) / d_rows), (unsigned) gy);
    switch (L.d_type) {
#define DOWN_CASE(T) case T: launch_down<T>(gd, s, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out, chain, cap_groups, cap_entries); break;
        D_FMTS(DOWN_CASE)
#undef DOWN_CASE
        default: basalt::log::error("basalt", "native_expert_grouped: down type %d", L.d_type); std::exit(1);
    }
    check("native_expert_grouped/down");
}

}  // namespace

void native_expert_grouped(const NativeExpertLayout& L, const unsigned long long* grp_ptr, const int32_t* grp_start,
                           const int32_t* n_groups, const int32_t* ent_dst, const int32_t* ent_tok, int64_t cap_groups,
                           int64_t cap_entries, const void* x_q8_1, void* scratch, float* out, void* stream,
                           int64_t grid_groups) {
    if (L.relu2_cap > 0.0f)
        grouped_impl<Act::Relu2>(L, grp_ptr, grp_start, n_groups, ent_dst, ent_tok, cap_groups, cap_entries, x_q8_1,
                                 scratch, out, stream, grid_groups, 0.0f);
    else if (L.gate_softcap > 0.0f)
        grouped_impl<Act::Softcap>(L, grp_ptr, grp_start, n_groups, ent_dst, ent_tok, cap_groups, cap_entries, x_q8_1,
                                   scratch, out, stream, grid_groups, 0.0f);
    else if (L.swiglu_limit > 0.0f)
        grouped_impl<Act::Clamp>(L, grp_ptr, grp_start, n_groups, ent_dst, ent_tok, cap_groups, cap_entries, x_q8_1, scratch,
                                 out, stream, grid_groups, L.swiglu_limit);
    else
        grouped_impl<Act::Plain>(L, grp_ptr, grp_start, n_groups, ent_dst, ent_tok, cap_groups, cap_entries, x_q8_1, scratch,
                                 out, stream, grid_groups, 0.0f);
}

void native_expert_grouped_clamped(const NativeExpertLayout& L, float swiglu_limit, const unsigned long long* grp_ptr,
                                   const int32_t* grp_start, const int32_t* n_groups, const int32_t* ent_dst,
                                   const int32_t* ent_tok, int64_t cap_groups, int64_t cap_entries, const void* x_q8_1,
                                   void* scratch, float* out, void* stream, int64_t grid_groups) {
    grouped_impl<Act::Clamp>(L, grp_ptr, grp_start, n_groups, ent_dst, ent_tok, cap_groups, cap_entries, x_q8_1, scratch,
                             out, stream, grid_groups, swiglu_limit);
}

namespace {
__global__ void gated_mlp_plan_kernel(const void* blob, int n_tok, unsigned long long* ptr, int32_t* start, int32_t* n_groups,
                                      int32_t* dst, int32_t* tok) {
    for (int i = threadIdx.x; i < n_tok; i += blockDim.x) {
        dst[i] = i;
        tok[i] = i;
    }
    if (threadIdx.x == 0) {
        ptr[0] = (unsigned long long) blob;
        start[0] = 0;
        start[1] = n_tok;
        n_groups[0] = 1;
    }
}
size_t plan_offset(int64_t cap_tok, int64_t n_ff) { return (native_expert_scratch_bytes(cap_tok, n_ff) + 255) & ~(size_t) 255; }
}  // namespace

size_t gated_mlp_scratch_bytes(int64_t cap_tok, int64_t n_ff) {
    return plan_offset(cap_tok, n_ff) + 256 + (size_t) cap_tok * 8;
}

void gated_mlp_clamped(const NativeExpertLayout& L, float swiglu_limit, const void* blob, int n_tok, int64_t cap_tok,
                       const void* x_q8_1, void* scratch, float* out, void* stream) {
    if (n_tok <= 0) return;
    hipStream_t s = (hipStream_t) stream;
    uint8_t* plan = (uint8_t*) scratch + plan_offset(cap_tok, L.n_ff);
    auto* ptr = (unsigned long long*) plan;
    auto* start = (int32_t*) (plan + 8);
    auto* ng = start + 2;
    auto* dst = ng + 1;
    auto* tok = dst + cap_tok;
    gated_mlp_plan_kernel<<<1, 128, 0, s>>>(blob, n_tok, ptr, start, ng, dst, tok);
    check("gated_mlp_clamped/plan");
    grouped_impl<Act::Clamp>(L, ptr, start, ng, dst, tok, 1, n_tok, x_q8_1, scratch, out, stream, 0, swiglu_limit);
}

#endif
}  // namespace basalt::kernels
