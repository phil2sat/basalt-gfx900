#pragma once
// Internal IQ device module. Include through iq_kernels.cu to preserve dependencies and order.
namespace basalt::kernels {
namespace {
// ---------------------------------------------------------------- dequant (dequantize.cuh)
template<typename dst_t> __device__ __forceinline__ dst_t cvt(float v);
template<> __device__ __forceinline__ float cvt<float>(float v) { return v; }
template<> __device__ __forceinline__ __half cvt<__half>(float v) {
#if defined(__HIP_PLATFORM_AMD__)
    // Prevent AMDGPU ISel from folding fptrunc(fmul(a, b)) into v_fma_mixlo_f16(a, b, +0.0),
    // which drops the sign of -0.0 and skips the f32 rounding step matching dequant_f32.
    asm("" : "+v"(v));
#endif
    return __float2half(v);
}

template<typename dst_t>
__device__ void dq_iq2_xxs(const void* vx, int64_t ibs, dst_t* yy, int tid) {
    const block_iq2_xxs* x = (const block_iq2_xxs*) vx;
    const int64_t il = tid / 8, ib = tid % 8;
    dst_t* y = yy + 32 * ib + 8 * il;
    const uint16_t* q2 = x[ibs].qs + 4 * ib;
    const uint8_t* aux8 = (const uint8_t*) q2;
    const uint8_t* grid = (const uint8_t*) (iq2xxs_grid + aux8[il]);
    const uint32_t aux32 = q2[2] | (q2[3] << 16);
    const float d = (float) x[ibs].d * (0.5f + (aux32 >> 28)) * 0.25f;
    const uint8_t signs = ksigns_iq2xs[(aux32 >> 7 * il) & 127];
    for (int j = 0; j < 8; ++j) y[j] = cvt<dst_t>(d * grid[j] * (signs & kmask_iq2xs[j] ? -1.f : 1.f));
}
template<typename dst_t>
__device__ void dq_iq2_xs(const void* vx, int64_t ibs, dst_t* yy, int tid) {
    const block_iq2_xs* x = (const block_iq2_xs*) vx;
    const int64_t il = tid / 8, ib = tid % 8;
    dst_t* y = yy + 32 * ib + 8 * il;
    const uint16_t* q2 = x[ibs].qs + 4 * ib;
    const uint8_t* grid = (const uint8_t*) (iq2xs_grid + (q2[il] & 511));
    const float d = (float) x[ibs].d * (0.5f + ((x[ibs].scales[ib] >> 4 * (il / 2)) & 0xf)) * 0.25f;
    const uint8_t signs = ksigns_iq2xs[q2[il] >> 9];
    for (int j = 0; j < 8; ++j) y[j] = cvt<dst_t>(d * grid[j] * (signs & kmask_iq2xs[j] ? -1.f : 1.f));
}
template<typename dst_t>
__device__ void dq_iq2_s(const void* vx, int64_t ibs, dst_t* yy, int tid) {
    const block_iq2_s* x = (const block_iq2_s*) vx;
    const int64_t il = tid / 8, ib = tid % 8;
    dst_t* y = yy + 32 * ib + 8 * il;
    const uint8_t* grid = (const uint8_t*) (iq2s_grid + (x[ibs].qs[4 * ib + il] | ((x[ibs].qh[ib] << (8 - 2 * il)) & 0x300)));
    const float d = (float) x[ibs].d * (0.5f + ((x[ibs].scales[ib] >> 4 * (il / 2)) & 0xf)) * 0.25f;
    const uint8_t signs = x[ibs].qs[QK_K / 8 + 4 * ib + il];
    for (int j = 0; j < 8; ++j) y[j] = cvt<dst_t>(d * grid[j] * (signs & kmask_iq2xs[j] ? -1.f : 1.f));
}
template<typename dst_t>
__device__ void dq_iq3_xxs(const void* vx, int64_t ibs, dst_t* yy, int tid) {
    const block_iq3_xxs* x = (const block_iq3_xxs*) vx;
    const int64_t il = tid / 8, ib = tid % 8;
    dst_t* y = yy + 32 * ib + 8 * il;
    const uint8_t* q3 = x[ibs].qs + 8 * ib;
    const uint16_t* gas = (const uint16_t*) (x[ibs].qs + QK_K / 4) + 2 * ib;
    const uint8_t* grid1 = (const uint8_t*) (iq3xxs_grid + q3[2 * il + 0]);
    const uint8_t* grid2 = (const uint8_t*) (iq3xxs_grid + q3[2 * il + 1]);
    const uint32_t aux32 = gas[0] | (gas[1] << 16);
    const float d = (float) x[ibs].d * (0.5f + (aux32 >> 28)) * 0.5f;
    const uint8_t signs = ksigns_iq2xs[(aux32 >> 7 * il) & 127];
    for (int j = 0; j < 4; ++j) {
        y[j + 0] = cvt<dst_t>(d * grid1[j] * (signs & kmask_iq2xs[j + 0] ? -1.f : 1.f));
        y[j + 4] = cvt<dst_t>(d * grid2[j] * (signs & kmask_iq2xs[j + 4] ? -1.f : 1.f));
    }
}
template<typename dst_t>
__device__ void dq_iq3_s(const void* vx, int64_t ibs, dst_t* yy, int tid) {
    const block_iq3_s* x = (const block_iq3_s*) vx;
    const int64_t il = tid / 8, ib = tid % 8;
    dst_t* y = yy + 32 * ib + 8 * il;
    const uint8_t* qs = x[ibs].qs + 8 * ib;
    const uint8_t* grid1 = (const uint8_t*) (iq3s_grid + (qs[2 * il + 0] | ((x[ibs].qh[ib] << (8 - 2 * il)) & 256)));
    const uint8_t* grid2 = (const uint8_t*) (iq3s_grid + (qs[2 * il + 1] | ((x[ibs].qh[ib] << (7 - 2 * il)) & 256)));
    const float d = (float) x[ibs].d * (1 + 2 * ((x[ibs].scales[ib / 2] >> 4 * (ib % 2)) & 0xf));
    const uint8_t signs = x[ibs].signs[4 * ib + il];
    for (int j = 0; j < 4; ++j) {
        y[j + 0] = cvt<dst_t>(d * grid1[j] * (signs & kmask_iq2xs[j + 0] ? -1.f : 1.f));
        y[j + 4] = cvt<dst_t>(d * grid2[j] * (signs & kmask_iq2xs[j + 4] ? -1.f : 1.f));
    }
}
template<typename dst_t>
__device__ void dq_iq1_m(const void* vx, int64_t ibs, dst_t* yy, int tid) {
    const block_iq1_m* x = (const block_iq1_m*) vx;
    const int64_t il = tid / 8, ib = tid % 8;
    dst_t* y = yy + 32 * ib + 8 * il;
    const uint16_t* sc = (const uint16_t*) x[ibs].scales;
    iq1m_scale_t scale;
    scale.u16 = (sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) | ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000);
    const int64_t ib16 = 2 * ib + il / 2;
    const float d = (float) scale.f16 * (2 * ((sc[ib16 / 4] >> 3 * (ib16 % 4)) & 0x7) + 1);
    const float delta = x[ibs].qh[2 * ib + il / 2] & (0x08 << 4 * (il % 2)) ? -1 - IQ1M_DELTA : -1 + IQ1M_DELTA;
    uint32_t grid32[2];
    grid32[0] = iq1s_grid_gpu[x[ibs].qs[4 * ib + il] | (((x[ibs].qh[2 * ib + il / 2] >> 4 * (il % 2)) & 7) << 8)];
    grid32[1] = (grid32[0] >> 4) & 0x0f0f0f0f;
    grid32[0] &= 0x0f0f0f0f;
    for (int j = 0; j < 8; ++j) y[j] = cvt<dst_t>(d * (packed_s8(grid32[j >> 2], j & 3) + delta));
}
template<typename dst_t>
__device__ void dq_iq1_s(const void* vx, int64_t ibs, dst_t* yy, int tid) {
    const block_iq1_s* x = (const block_iq1_s*) vx;
    const int64_t il = tid / 8, ib = tid % 8;
    dst_t* y = yy + 32 * ib + 8 * il;
    const int qh = x[ibs].qh[ib];
    const float delta = qh & 0x8000 ? -1 - IQ1S_DELTA : -1 + IQ1S_DELTA;
    const float d = (float) x[ibs].d * (2 * ((qh >> 12) & 7) + 1);
    uint32_t grid32[2];
    const int8_t* q = (const int8_t*) grid32;
    grid32[0] = iq1s_grid_gpu[x[ibs].qs[4 * ib + il] | (((qh >> 3 * il) & 7) << 8)];
    grid32[1] = (grid32[0] >> 4) & 0x0f0f0f0f;
    grid32[0] &= 0x0f0f0f0f;
    for (int j = 0; j < 8; ++j) y[j] = cvt<dst_t>(d * (q[j] + delta));
}
template<typename dst_t>
__device__ void dq_iq4_nl(const void* vx, int64_t ibs, dst_t* yy, int tid) {
    const block_iq4_nl* x = (const block_iq4_nl*) vx + ibs * (QK_K / QK4_NL);
    const int64_t il = tid / 8, ib = tid % 8;
    dst_t* y = yy + 32 * ib + 4 * il;
    const uint8_t* q4 = x[ib].qs + 4 * il;
    const float d = (float) x[ib].d;
    for (int j = 0; j < 4; ++j) {
        y[j + 0] = cvt<dst_t>(d * kvalues_iq4nl[q4[j] & 0xf]);
        y[j + 16] = cvt<dst_t>(d * kvalues_iq4nl[q4[j] >> 4]);
    }
}
// MXFP4: superblock ibs is eight 32-value blocks, one E8M0 scale each (llama.cpp's dequantize_mxfp4)
template<typename dst_t>
__device__ void dq_mxfp4(const void* vx, int64_t ibs, dst_t* yy, int tid) {
    const block_mxfp4* x = (const block_mxfp4*) vx + ibs * (QK_K / QK_MXFP4);
    const int64_t il = tid / 8, ib = tid % 8;
    dst_t* y = yy + 32 * ib + 4 * il;
    const uint8_t* q4 = x[ib].qs + 4 * il;
    const float d = mxfp4_scale(x[ib].e);
    for (int j = 0; j < 4; ++j) {
        y[j + 0] = cvt<dst_t>(d * kvalues_mxfp4[q4[j] & 0xf]);
        y[j + 16] = cvt<dst_t>(d * kvalues_mxfp4[q4[j] >> 4]);
    }
}
// Q2_K: llama.cpp's dequantize_q2_K (64 threads folded onto 32)
template<typename dst_t>
__device__ void dq_q2_k(const void* vx, int64_t ibs, dst_t* yy, int tid) {
    const block_q2_K* x = (const block_q2_K*) vx + ibs;
    const float dall = __low2half(x->dm);
    const float dmin = __high2half(x->dm);
    for (int tt = tid; tt < 64; tt += 32) {
        const int n = tt / 32, l = tt - 32 * n, is = 8 * n + l / 16;
        const uint8_t q = x->qs[32 * n + l];
        dst_t* y = yy + 128 * n;
        y[l + 0] = cvt<dst_t>(dall * (x->scales[is + 0] & 0xF) * ((q >> 0) & 3) - dmin * (x->scales[is + 0] >> 4));
        y[l + 32] = cvt<dst_t>(dall * (x->scales[is + 2] & 0xF) * ((q >> 2) & 3) - dmin * (x->scales[is + 2] >> 4));
        y[l + 64] = cvt<dst_t>(dall * (x->scales[is + 4] & 0xF) * ((q >> 4) & 3) - dmin * (x->scales[is + 4] >> 4));
        y[l + 96] = cvt<dst_t>(dall * (x->scales[is + 6] & 0xF) * ((q >> 6) & 3) - dmin * (x->scales[is + 6] >> 4));
    }
}
// Q3_K (the Q2_0 file's token_embd): llama.cpp's dequantize_block_q3_K, its 64 threads folded onto 32
template<typename dst_t>
__device__ void dq_q3_k(const void* vx, int64_t ibs, dst_t* yy, int tid) {
    const block_q3_K* x = (const block_q3_K*) vx + ibs;
    for (int tt = tid; tt < 64; tt += 32) {
        const int r = tt / 4, t2 = r / 2, is0 = r % 2;
        const int l0 = 16 * is0 + 4 * (tt % 4);
        const int n = t2 / 4, j = t2 - 4 * n;
        const uint8_t m = (uint8_t) (1 << (4 * n + j));
        const int is = 8 * n + 2 * j + is0;
        const int shift = 2 * j;
        const int8_t us = is < 4  ? (int8_t) ((x->scales[is - 0] & 0xF) | (((x->scales[is + 8] >> 0) & 3) << 4)) :
                          is < 8  ? (int8_t) ((x->scales[is - 0] & 0xF) | (((x->scales[is + 4] >> 2) & 3) << 4)) :
                          is < 12 ? (int8_t) ((x->scales[is - 8] >> 4) | (((x->scales[is + 0] >> 4) & 3) << 4)) :
                                    (int8_t) ((x->scales[is - 8] >> 4) | (((x->scales[is - 4] >> 6) & 3) << 4));
        const float dl = (float) x->d * (us - 32);
        dst_t* y = yy + 128 * n + 32 * j;
        const uint8_t* q = x->qs + 32 * n;
        const uint8_t* hm = x->hmask;
        for (int l = l0; l < l0 + 4; ++l) y[l] = cvt<dst_t>(dl * ((int8_t) ((q[l] >> shift) & 3) - ((hm[l] & m) ? 0 : 4)));
    }
}
template<typename dst_t>
__device__ void dq_iq4_xs(const void* vx, int64_t ibs, dst_t* yy, int tid) {
    const block_iq4_xs* x = (const block_iq4_xs*) vx + ibs;
    const int il = tid / 8, ib = tid % 8;
    dst_t* y = yy + 32 * ib + 4 * il;
    const uint8_t* q4 = x->qs + 16 * ib + 4 * il;
    const float d = (float) x->d * ((((x->scales_l[ib / 2] >> 4 * (ib % 2)) & 0xf) | (((x->scales_h >> 2 * ib) & 3) << 4)) - 32);
    for (int j = 0; j < 4; ++j) {
        y[j + 0] = cvt<dst_t>(d * kvalues_iq4nl[q4[j] & 0xf]);
        y[j + 16] = cvt<dst_t>(d * kvalues_iq4nl[q4[j] >> 4]);
    }
}
template<typename dst_t>
__device__ void dq_q2_0(const void* vx, int64_t ibs, dst_t* yy, int tid) {
    // one "superblock" = 256 values = 4 blocks of 64; thread tid writes 8 values
    const block_q2_0* x = (const block_q2_0*) vx + ibs * 4;
    const int b = tid / 8, part = tid % 8;          // block 0..3, 8 values each
    const float d = (float) x[b].d;
    for (int j = 0; j < 8; ++j) {
        const int i = part * 8 + j;
        const int code = (x[b].qs[i / 4] >> ((i % 4) * 2)) & 3;
        yy[b * 64 + i] = cvt<dst_t>(d * (float) (code - 1));
    }
}

// llama.cpp's dequantize_q4_K / dequantize_q5_K (dequantize.cuh; q5_K's 64 threads folded onto 32) and the 32-value
// blocks of Q5_1 / Q8_0, 8 of them per 256-value "superblock" (thread tid writes 8 values of block tid % 8).
__device__ __forceinline__ void get_scale_min_k4(int j, const uint8_t* q, uint8_t& d, uint8_t& m) {
    if (j < 4) {
        d = q[j] & 63; m = q[j + 4] & 63;
    } else {
        d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4) | ((q[j - 0] >> 6) << 4);
    }
}
template<typename dst_t>
__device__ void dq_q4_k(const void* vx, int64_t ibs, dst_t* yy, int tid) {
    const block_q4_K* x = (const block_q4_K*) vx;
    const int64_t il = tid / 8, ir = tid % 8, is = 2 * il;
    const int n = 4;
    dst_t* y = yy + 64 * il + n * ir;
    const float dall = __low2half(x[ibs].dm);
    const float dmin = __high2half(x[ibs].dm);
    const uint8_t* q = x[ibs].qs + 32 * il + n * ir;
    uint8_t sc, m;
    get_scale_min_k4((int) is + 0, x[ibs].scales, sc, m);
    const float d1 = dall * sc, m1 = dmin * m;
    get_scale_min_k4((int) is + 1, x[ibs].scales, sc, m);
    const float d2 = dall * sc, m2 = dmin * m;
    for (int l = 0; l < n; ++l) {
        y[l + 0] = cvt<dst_t>(d1 * (q[l] & 0xF) - m1);
        y[l + 32] = cvt<dst_t>(d2 * (q[l] >> 4) - m2);
    }
}
template<typename dst_t>
__device__ void dq_q5_k(const void* vx, int64_t ibs, dst_t* yy, int tid) {
    const block_q5_K* x = (const block_q5_K*) vx;
    for (int tt = tid; tt < 64; tt += 32) {
        const int il = tt / 16, ir = tt % 16, is = 2 * il;
        dst_t* y = yy + 64 * il + 2 * ir;
        const float dall = __low2half(x[ibs].dm);
        const float dmin = __high2half(x[ibs].dm);
        const uint8_t* ql = x[ibs].qs + 32 * il + 2 * ir;
        const uint8_t* qh = x[ibs].qh + 2 * ir;
        uint8_t sc, m;
        get_scale_min_k4(is + 0, x[ibs].scales, sc, m);
        const float d1 = dall * sc, m1 = dmin * m;
        get_scale_min_k4(is + 1, x[ibs].scales, sc, m);
        const float d2 = dall * sc, m2 = dmin * m;
        uint8_t hm = (uint8_t) (1 << (2 * il));
        y[0] = cvt<dst_t>(d1 * ((ql[0] & 0xF) + (qh[0] & hm ? 16 : 0)) - m1);
        y[1] = cvt<dst_t>(d1 * ((ql[1] & 0xF) + (qh[1] & hm ? 16 : 0)) - m1);
        hm <<= 1;
        y[32] = cvt<dst_t>(d2 * ((ql[0] >> 4) + (qh[0] & hm ? 16 : 0)) - m2);
        y[33] = cvt<dst_t>(d2 * ((ql[1] >> 4) + (qh[1] & hm ? 16 : 0)) - m2);
    }
}
// llama.cpp's dequantize_block_q6_K (64 threads folded onto 32): each value is d * scale * (6-bit code - 32).
template<typename dst_t>
__device__ void dq_q6_k(const void* vx, int64_t ibs, dst_t* yy, int tid) {
    const block_q6_K* x = (const block_q6_K*) vx;
    const float d = __half2float(x[ibs].d);
    for (int tt = tid; tt < 64; tt += 32) {
        const int ip = tt / 32, il = tt % 32, is = 8 * ip + il / 16;
        dst_t* y = yy + 128 * ip + il;
        const uint8_t* ql = x[ibs].ql + 64 * ip + il;
        const uint8_t qh = x[ibs].qh[32 * ip + il];
        const int8_t* sc = x[ibs].scales + is;
        y[0] = cvt<dst_t>(d * sc[0] * (float) ((int8_t) ((ql[0] & 0xF) | (((qh >> 0) & 3) << 4)) - 32));
        y[32] = cvt<dst_t>(d * sc[2] * (float) ((int8_t) ((ql[32] & 0xF) | (((qh >> 2) & 3) << 4)) - 32));
        y[64] = cvt<dst_t>(d * sc[4] * (float) ((int8_t) ((ql[0] >> 4) | (((qh >> 4) & 3) << 4)) - 32));
        y[96] = cvt<dst_t>(d * sc[6] * (float) ((int8_t) ((ql[32] >> 4) | (((qh >> 6) & 3) << 4)) - 32));
    }
}
template<typename dst_t>
__device__ void dq_q5_0(const void* vx, int64_t ibs, dst_t* yy, int tid) {
    // symmetric: one delta (no min), the high bit folded in then centered by the format's fixed -16 offset
    const block_q5_0* x = (const block_q5_0*) vx + ibs * (QK_K / QK5_0);
    const int ib = tid % 8, il = tid / 8;
    const float d = __half2float(x[ib].d);
    uint32_t qh;
    memcpy(&qh, x[ib].qh, sizeof(qh));
    dst_t* y = yy + 32 * ib;
    for (int j = 0; j < 4; ++j) {
        const int iqs = 4 * il + j;
        const int xh_0 = ((qh >> (iqs + 0)) << 4) & 0x10;
        const int xh_1 = ((qh >> (iqs + 12))) & 0x10;
        y[iqs] = cvt<dst_t>(((float) ((x[ib].qs[iqs] & 0xf) | xh_0) - 16.0f) * d);
        y[iqs + 16] = cvt<dst_t>(((float) ((x[ib].qs[iqs] >> 4) | xh_1) - 16.0f) * d);
    }
}
template<typename dst_t>
__device__ void dq_q5_1(const void* vx, int64_t ibs, dst_t* yy, int tid) {
    const block_q5_1* x = (const block_q5_1*) vx + ibs * (QK_K / QK5_1);
    const int ib = tid % 8, il = tid / 8;
    const float2 dm = __half22float2(x[ib].dm);
    uint32_t qh;
    memcpy(&qh, x[ib].qh, sizeof(qh));
    dst_t* y = yy + 32 * ib;
    for (int j = 0; j < 4; ++j) {
        const int iqs = 4 * il + j;                   // llama.cpp's dequantize_q5_1 for value pairs iqs, iqs + 16
        const int xh_0 = ((qh >> (iqs + 0)) << 4) & 0x10;
        const int xh_1 = ((qh >> (iqs + 12))) & 0x10;
        y[iqs] = cvt<dst_t>((float) ((x[ib].qs[iqs] & 0xf) | xh_0) * dm.x + dm.y);
        y[iqs + 16] = cvt<dst_t>((float) ((x[ib].qs[iqs] >> 4) | xh_1) * dm.x + dm.y);
    }
}
template<typename dst_t>
__device__ void dq_q8_0(const void* vx, int64_t ibs, dst_t* yy, int tid) {
    const block_q8_0* x = (const block_q8_0*) vx + ibs * (QK_K / QK8_0);
    const int ib = tid % 8, il = tid / 8;
    const float d = __half2float(x[ib].d);
    dst_t* y = yy + 32 * ib + 8 * il;
    for (int j = 0; j < 8; ++j) y[j] = cvt<dst_t>((float) x[ib].qs[8 * il + j] * d);
}

// BF16 (the token embedding as the checkpoint ships it): 8 values per thread.
template<typename dst_t>
__device__ void dq_bf16(const void* vx, int64_t ibs, dst_t* yy, int tid) {
    const uint16_t* x = (const uint16_t*) vx + ibs * 256 + tid * 8;
    for (int j = 0; j < 8; ++j) yy[tid * 8 + j] = cvt<dst_t>(__uint_as_float((uint32_t) x[j] << 16));
}

// NVFP4: superblock ibs is four 64-value blocks; thread tid writes 8 values of block tid/8, sub-block (tid%8)/2, the
// low (even tid) or high nibbles.  `s` is the matrix's FP32 scale (1 leaves ggml's to_float values unchanged).
template<typename dst_t>
__device__ void dq_nvfp4(const void* vx, int64_t ibs, dst_t* yy, int tid, float s) {
    const block_nvfp4* x = (const block_nvfp4*) vx + 4 * ibs + tid / 8;
    const int sb = (tid % 8) / 2, sh = 4 * (tid & 1);
    const float d = nvfp4_scale_dev(x->d[sb]);
    const uint8_t* q = x->qs + 8 * sb;
    dst_t* y = yy + 64 * (tid / 8) + 16 * sb + 2 * sh;
    for (int j = 0; j < 8; ++j) y[j] = cvt<dst_t>((float) kvalues_fp4[(q[j] >> sh) & 0xf] * d * s);
}

// MXFP8: superblock ibs is two 128-value blocks; thread tid writes 8 values of block tid/16, sub-block (tid%16)/4.
template<typename dst_t>
__device__ void dq_mxfp8(const void* vx, int64_t ibs, dst_t* yy, int tid) {
    const block_mxfp8* x = (const block_mxfp8*) vx + 2 * ibs + tid / 16;
    const int sb = (tid % 16) / 4, off = 8 * (tid & 3);
    const float d = ue8m0_scale_dev(x->d[sb]);
    const uint8_t* q = x->qs + 32 * sb + off;
    dst_t* y = yy + 128 * (tid / 16) + 32 * sb + off;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const uint16_t pair = (uint16_t) q[2 * j] | ((uint16_t) q[2 * j + 1] << 8);
        const float2 f = __half22float2(__half2(__hip_cvt_fp8x2_to_halfraw2((__hip_fp8x2_storage_t) pair, __HIP_E4M3)));
        y[2 * j + 0] = cvt<dst_t>(f.x * d);
        y[2 * j + 1] = cvt<dst_t>(f.y * d);
    }
}

// Every type below must also be in is_iq() (BF16 and Q6_K: embed_type_supported): the host entry points refuse the others,
// so the default is unreachable.
template<typename dst_t>
__device__ __forceinline__ void dq_dispatch(int ty, const void* vx, int64_t ibs, dst_t* y, int tid, float s = 1.0f) {
    switch (ty) {
        case 40: dq_nvfp4(vx, ibs, y, tid, s); break;
        case 46: dq_mxfp8(vx, ibs, y, tid); break;
        case 16: dq_iq2_xxs(vx, ibs, y, tid); break;
        case 17: dq_iq2_xs(vx, ibs, y, tid); break;
        case 18: dq_iq3_xxs(vx, ibs, y, tid); break;
        case 20: dq_iq4_nl(vx, ibs, y, tid); break;
        case 39: dq_mxfp4(vx, ibs, y, tid); break;
        case 21: dq_iq3_s(vx, ibs, y, tid); break;
        case 22: dq_iq2_s(vx, ibs, y, tid); break;
        case 29: dq_iq1_m(vx, ibs, y, tid); break;
        case 19: dq_iq1_s(vx, ibs, y, tid); break;
        case 23: dq_iq4_xs(vx, ibs, y, tid); break;
        case 10: dq_q2_k(vx, ibs, y, tid); break;
        case 11: dq_q3_k(vx, ibs, y, tid); break;
        case 42: dq_q2_0(vx, ibs, y, tid); break;
        case 12: dq_q4_k(vx, ibs, y, tid); break;
        case 13: dq_q5_k(vx, ibs, y, tid); break;
        case 14: dq_q6_k(vx, ibs, y, tid); break;
        case 7: dq_q5_1(vx, ibs, y, tid); break;
        case 6: dq_q5_0(vx, ibs, y, tid); break;
        case 8: dq_q8_0(vx, ibs, y, tid); break;
        case 30: dq_bf16(vx, ibs, y, tid); break;
        default: break;
    }
}

// flat: superblock i -> y + 256 i
template<typename dst_t>
__global__ void dequant_flat_kernel(int ty, const void* __restrict__ vx, dst_t* __restrict__ y,
                                    const float* __restrict__ scale = nullptr) {
    const int64_t i = blockIdx.x;
    dq_dispatch<dst_t>(ty, vx, i, y + i * QK_K, threadIdx.x, scale ? *scale : 1.0f);
}
// gate/up: superblock i of a role matrix (n_embd/256 per row) -> interleaved row 2r + parity
__global__ void dequant_gu_kernel(int ty, int ty_u, const void* __restrict__ gate, const void* __restrict__ up,
                                  int64_t per_row, __half* __restrict__ y, const float* __restrict__ scale) {
    const int64_t i = blockIdx.x;
    const int parity = blockIdx.y;
    const int64_t r = i / per_row, c = i % per_row;
    dq_dispatch<__half>(parity ? ty_u : ty, parity ? up : gate, i, y + ((2 * r + parity) * per_row + c) * QK_K, threadIdx.x,
                        scale ? scale[parity] : 1.0f);
}

// the types dq_dispatch dequantizes; every host entry point accepts them for every role, and a down-only format
// (e.g. IQ4_NL, Q5_1) is refused as gate/up by native_expert_supported's gu_qk, not here
bool is_iq(int t) {
    return t == 16 || t == 17 || t == 18 || t == 20 || t == 21 || t == 19 || t == 22 || t == 23 || t == 29 || t == 42 || t == 10 || t == 11 ||
           t == 12 || t == 13 || t == 14 || t == 7 || t == 6 || t == 8 || t == 39 || t == 40 || t == 46;
}
// values per block of the types the grouped expert kernels take (0 = none)
int gu_qk(int t) {
    switch (t) {
#define QK_CASE(T) case T: return Fmt<T>::qk;
        GU_FMTS(QK_CASE)
#undef QK_CASE
        default: return 0;
    }
}
int d_qk(int t) {
    switch (t) {
#define QK_CASE(T) case T: return Fmt<T>::qk;
        D_FMTS(QK_CASE)
#undef QK_CASE
        default: return 0;
    }
}

// The per-column kernels instead of the ones that decode a weight part once for every column (the same bits; tests)
bool g_old_kernels = false;
// native_expert_grouped's launches before the group stride and the fused SwiGLU (native_grouped_set_v1; tests): also
// the warp-a-row down kernel instead of native_down_sub8_kernel (the same bits)
bool g_grouped_v1 = false;
// 64-bit i-quant codebook tables staged into shared memory
constexpr bool g_stage_grid = true;
// five or six columns in one pass of six rather than of eight (the same bits)
constexpr bool g_nc6 = true;
// the grouped gate/up kernel reads the group's activations from global memory (the same bits as staging them)
constexpr bool g_gu_stage = false;
// the grid formats' gate/up rows two a warp (native_gu2_kernel), and the SwiGLU pass inside the down kernel
// (native_down2_kernel); native_grouped_set_gu2 sets it for tests.  The same bits.
int g_gu2 = 2;
// the most block rows a grouped call launches when its caller leaves grid_groups to it (more groups take the stride;
// the same bits)
constexpr int g_dec_gy = 24;
// IQ3_XXS gate/up on int8 tensor cores (1), or only for the calls whose caller asks (2): off (0)
constexpr int g_gu_mma = 0;
thread_local int t_gu_mma_hint = 0;
// Whether native_gu_mma_kernel runs on the current device at L's shapes: int8 MMA with device code for it in this
// build, n_embd in whole chunks (rows 4-byte aligned), the shared memory without opt-in
bool gu_mma_usable(const NativeExpertLayout& L) {
#if defined(__HIP_PLATFORM_AMD__)
    (void) L;
    return false;
#else
    if (L.n_embd <= 0 || L.n_embd % 512 != 0 || L.n_ff % kGmRows != 0 || gu_mma_smem(L.n_embd) > 48 * 1024)
        return false;
    static int ok[64] = {};   // per device: 0 unknown, 1 yes, 2 no
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return false; }
    if (ok[dev] == 0) {
        int major = 0;
        cudaFuncAttributes fa{};
        const bool q1 = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess;
        const bool q2 = q1 && cudaFuncGetAttributes(&fa, native_gu_mma_kernel) == cudaSuccess;
        if (!q1 || !q2) cudaGetLastError();
        ok[dev] = q2 && major >= 8 && fa.ptxVersion >= 80 ? 1 : 2;
    }
    return ok[dev] == 1;
#endif
}
// iq_mmvq's IQ3_S calls of 2..8 columns with n_in % 512 == 0 on mmvq_iq3s_mma_kernel where the device runs it (the
// same bits); iq_set_mmvq_mma turns it on for tests.
bool g_mmvq_mma = false;
// the fewest columns that take it
int g_mmvq_mma_min_t = 4;
std::atomic<long> g_mmvq_mma_launches{0};
// The current device's SM count if it runs mmvq_iq3s_mma_kernel (int8 MMA with device code for it in this build),
// else 0; per device
int mmvq_mma_sms() {
#if defined(__HIP_PLATFORM_AMD__)
    return 0;
#else
    static int known[64] = {};   // 0 unknown, -1 no, else the SM count
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return 0; }
    if (known[dev] == 0) {
        int major = 0, sms = 0;
        cudaFuncAttributes f1{}, f2{};
        const bool q = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                       cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess &&
                       cudaFuncGetAttributes(&f1, mmvq_iq3s_mma_kernel<1>) == cudaSuccess &&
                       cudaFuncGetAttributes(&f2, mmvq_iq3s_mma_kernel<2>) == cudaSuccess;
        if (!q) cudaGetLastError();
        known[dev] = q && major >= 8 && f1.ptxVersion >= 80 && f2.ptxVersion >= 80 && sms > 0
                         ? sms : -1;
    }
    return known[dev] > 0 ? known[dev] : 0;
#endif
}
// The single-matrix mmvq (128-thread blocks, one per 4 rows) does not stage the tables: the 2-8 KB per block cost
// more than it saved there, while the grouped expert kernels gain (bitwise the same either way).
constexpr bool g_stage_grid_mmvq = false;

template<int TY>
void launch_mmvq(const uint8_t* W, size_t rb, const block_q8_1* X, float* y, int n_in, int n_out, int ncols,
                 hipStream_t s) {
    if constexpr (TY == 21) {
        if (g_mmvq_mma && !g_old_kernels && ncols >= std::max(2, g_mmvq_mma_min_t + (n_in > n_out ? 1 : 0)) && ncols <= kGmCols &&
            n_in % 512 == 0) {
            if (const int sms = mmvq_mma_sms()) {   // 32 rows per block while that gives every SM one, else 16
                if ((n_out + 31) / 32 >= sms)
                    launch_pdl(mmvq_iq3s_mma_kernel<2>, dim3((unsigned) ((n_out + 31) / 32)), dim3(256), 0, s, W, rb, X,
                               y, n_in, n_out, ncols);
                else
                    launch_pdl(mmvq_iq3s_mma_kernel<1>, dim3((unsigned) ((n_out + 15) / 16)), dim3(256), 0, s, W, rb, X,
                               y, n_in, n_out, ncols);
                g_mmvq_mma_launches.fetch_add(1, std::memory_order_relaxed);
                return;
            }
        }
    }
    const dim3 grid((unsigned) ((n_out + kIqRowsPerBlock - 1) / kIqRowsPerBlock)), block(kIqWave, kIqRowsPerBlock);
    auto go = [&](auto kernel) { launch_pdl(kernel, grid, block, 0, s, W, rb, X, y, n_in, n_out, ncols); };
    if constexpr (!kSplit<TY>) go(mmvq_kernel<TY>);
    else if (g_old_kernels) go(mmvq_kernel<TY>);
    else if constexpr (kStageIqGrid<TY>) {
        if (!g_stage_grid_mmvq) {
            if (ncols <= 1) go(mmvq_multi_kernel<TY, 1, false>);
            else if (ncols == 2) go(mmvq_multi_kernel<TY, 2, false>);
            else if (ncols <= 4) go(mmvq_multi_kernel<TY, 4, false>);
            else if (ncols <= 6 && g_nc6) go(mmvq_multi_kernel<TY, 6, false>);
            else go(mmvq_multi_kernel<TY, 8, false>);
            return;
        }
        if (ncols <= 1) go(mmvq_multi_kernel<TY, 1>);
        else if (ncols == 2) go(mmvq_multi_kernel<TY, 2>);
        else if (ncols <= 4) go(mmvq_multi_kernel<TY, 4>);
        else if (ncols <= 6 && g_nc6) go(mmvq_multi_kernel<TY, 6>);
        else go(mmvq_multi_kernel<TY, 8>);
    } else {
        if (ncols <= 1) go(mmvq_multi_kernel<TY, 1>);
        else if (ncols == 2) go(mmvq_multi_kernel<TY, 2>);
        else if (ncols <= 4) go(mmvq_multi_kernel<TY, 4>);
        else if (ncols <= 6 && g_nc6) go(mmvq_multi_kernel<TY, 6>);
        else go(mmvq_multi_kernel<TY, 8>);   // 8 at a time past 8
    }
}

#include "../gu2.cuh"

#if defined(__HIP_PLATFORM_AMD__) && (defined(__gfx1200__) || defined(__gfx1201__) || defined(__gfx12__))
__device__ __forceinline__ int nvfp4_decode_nibs_hip(uint32_t uq) {
    const uint32_t idx = uq & 0x07070707u;
    const uint32_t p0 = __builtin_amdgcn_perm(0x0C080604u, 0x03020100u, idx);
    const uint32_t p1 = __builtin_amdgcn_perm(0xF4F8FAFCu, 0xFDFEFF00u, idx);
    const uint32_t m = ((uq >> 3) & 0x01010101u) * 0xffu;
    return static_cast<int>((p0 & ~m) | (p1 & m));
}

template<bool IS_DOWN>
__device__ __forceinline__ void nvfp4_wmma_tile(const uint8_t* __restrict__ wr_base, size_t row_bytes, float sc,
                                                int e0, int e1, int K_in, int N_out, int r_base,
                                                const int32_t* __restrict__ ent_idx, const block_q8_1* __restrict__ x,
                                                float* __restrict__ dst_mat, uint32_t (&s_w)[16][73],
                                                float (&s_part)[8 * 16 * 9]) {
    using i32x2_t = int __attribute__((ext_vector_type(2)));
    using i32x8_t = int __attribute__((ext_vector_type(8)));

    const int tid = (int) threadIdx.x, wp = tid >> 5, lane = tid & 31, l16 = lane & 15, hi = lane >> 4;
    const int nb = K_in >> 6, KC = nb * 4, xb = K_in >> 5;
    const int n_chunks = (nb + 7) >> 3;
    const int ld_r = tid >> 4, ld_c = tid & 15;
    const uint32_t* row_src = reinterpret_cast<const uint32_t*>(wr_base + (size_t) ld_r * row_bytes);

    auto load_chunk_reg = [&](int j, uint32_t (&rw)[5]) {
        const int blk0 = j * 8, n_blk = min(8, nb - blk0);
        const uint32_t* src = row_src + blk0 * 9;
        if (n_blk == 8) {
#pragma unroll
            for (int u = 0; u < 4; ++u) rw[u] = src[u * 16 + ld_c];
            rw[4] = (ld_c < 8) ? src[64 + ld_c] : 0u;
        } else {
            const int n_words = n_blk * 9;
#pragma unroll
            for (int u = 0; u < 5; ++u) {
                const int idx = u * 16 + ld_c;
                rw[u] = (idx < n_words) ? src[idx] : 0u;
            }
        }
    };

    for (int e = e0; e < e1; e += 8) {
        const int n = min(8, e1 - e);
        const int my_x_off = (l16 < n) ? ((IS_DOWN ? (e + l16) : ent_idx[e + l16]) * xb) : 0;
        float acc[4][8] = {};
        uint32_t rw[5];
        load_chunk_reg(0, rw);

        for (int j = 0; j < n_chunks; ++j) {
#pragma unroll
            for (int u = 0; u < 4; ++u) s_w[ld_r][u * 16 + ld_c] = rw[u];
            if (ld_c < 8) s_w[ld_r][64 + ld_c] = rw[4];
            __syncthreads();

            if (j + 1 < n_chunks) load_chunk_reg(j + 1, rw);

#pragma unroll
            for (int m = 0; m < 4; ++m) {
                const int k = j * 32 + m * 8 + wp;
                if (k < KC) {
                    const int local_blk = (m * 8 + wp) >> 2, iqs = (m * 8 + wp) & 3;
                    const uint32_t* bp = &s_w[l16][local_blk * 9];
                    const float dw = nvfp4_scale_dev((uint8_t) ((bp[0] >> (8 * iqs)) & 0xFFu));
                    const uint32_t q0 = bp[1 + 2 * iqs], q1 = bp[2 + 2 * iqs];
                    const i32x2_t b_frag = {
                        nvfp4_decode_nibs_hip(hi ? (q0 >> 4) : q0),
                        nvfp4_decode_nibs_hip(hi ? (q1 >> 4) : q1),
                    };
                    const int kbx = k >> 2, x_blk = kbx * 2 + (iqs >> 1), a0 = 4 * (iqs & 1);
                    i32x2_t a_frag = {0, 0};
                    float my_dx = 0.0f;
                    if (l16 < n) {
                        const block_q8_1* y = x + my_x_off + x_blk;
                        a_frag = {get_int_b4(y->qs, a0 + hi * 2), get_int_b4(y->qs, a0 + hi * 2 + 1)};
                        if (hi == 0) my_dx = __low2float(y->ds);
                    }
                    const i32x8_t zero8 = {0, 0, 0, 0, 0, 0, 0, 0};
                    const i32x8_t si =
                        __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a_frag, true, b_frag, zero8, false);
#pragma unroll
                    for (int c = 0; c < 8; ++c) {
                        const float dx = __shfl_sync(0xFFFFFFFFu, my_dx, c);
                        if (hi == 0 && c < n) acc[m][c] += (dx * dw) * (float) si[c];
                    }
                }
            }
            lds_barrier();
        }

        if (hi == 0) {
#pragma unroll
            for (int c = 0; c < 8; ++c) {
                if (c < n) {
                    s_part[(c * 16 + l16) * 9 + wp] =
                        __fadd_rn(__fadd_rn(acc[0][c], acc[2][c]), __fadd_rn(acc[1][c], acc[3][c]));
                }
            }
        }
        lds_barrier();

        if (tid < 16 * n) {
            const int r_loc = tid & 15, c = tid >> 4;
            const float* p = &s_part[(c * 16 + r_loc) * 9];
            const float c0 = p[0] + p[4], c1 = p[1] + p[5], c2 = p[2] + p[6], c3 = p[3] + p[7];
            const float d0 = c0 + c2, d1 = c1 + c3;
            const float res = (d0 + d1) * sc;
            const int dst_row = IS_DOWN ? ent_idx[e + c] : (e + c);
            dst_mat[(size_t) dst_row * N_out + r_base + r_loc] = res;
        }
        lds_barrier();
    }
}

__global__ void __launch_bounds__(256, 2) native_gu_nvfp4_wmma_kernel(
    const unsigned long long* __restrict__ grp_ptr, const int32_t* __restrict__ grp_start,
    const int32_t* __restrict__ n_groups, const int32_t* __restrict__ ent_tok, const block_q8_1* __restrict__ xq,
    NativeExpertLayout L, float* __restrict__ gate, float* __restrict__ up) {
    union SmemFp4 {
        uint32_t s_w[16][73];
        float s_part[8 * 16 * 9];
    };
    __shared__ __align__(16) SmemFp4 sm;

    const int ng = *n_groups;
    if (blockIdx.y >= ng) return;

    const int r0 = (int) blockIdx.x * 16;
    const bool is_up = r0 >= (int) L.n_ff;
    const int r0_local = is_up ? (r0 - (int) L.n_ff) : r0;
    const int K_in = (int) L.n_embd, N_out = (int) L.n_ff;
    const size_t row_bytes = L.gu_row;
    const size_t base_off = (is_up ? L.up_off : 0) + (size_t) r0_local * row_bytes;
    float* __restrict__ dst_mat = is_up ? up : gate;

    for (int g = (int) blockIdx.y; g < ng; g += (int) gridDim.y) {
        const int e0 = grp_start[g], e1 = grp_start[g + 1];
        if (e1 - e0 < 5) continue;
        const unsigned long long blob = grp_ptr[g];
        const float sc = expert_out_scale<40>(blob, L, is_up ? 1 : 0);
        nvfp4_wmma_tile<false>(as_global_u8(blob, base_off), row_bytes, sc, e0, e1, K_in, N_out, r0_local,
                               ent_tok, xq, dst_mat, sm.s_w, sm.s_part);
    }
}

__global__ void __launch_bounds__(256, 2) native_down_nvfp4_wmma_kernel(
    const unsigned long long* __restrict__ grp_ptr, const int32_t* __restrict__ grp_start,
    const int32_t* __restrict__ n_groups, const int32_t* __restrict__ ent_dst, const block_q8_1* __restrict__ hq,
    NativeExpertLayout L, float* __restrict__ out) {
    union SmemFp4 {
        uint32_t s_w[16][73];
        float s_part[8 * 16 * 9];
    };
    __shared__ __align__(16) SmemFp4 sm;

    const int ng = *n_groups;
    if (blockIdx.y >= ng) return;

    const int r0 = (int) blockIdx.x * 16;
    const int K_in = (int) L.n_ff, N_out = (int) L.n_embd;
    const size_t row_bytes = L.d_row;

    for (int g = (int) blockIdx.y; g < ng; g += (int) gridDim.y) {
        const int e0 = grp_start[g], e1 = grp_start[g + 1];
        if (e1 - e0 < 5) continue;
        const unsigned long long blob = grp_ptr[g];
        const float sc = expert_out_scale<40>(blob, L, 2);
        nvfp4_wmma_tile<true>(as_global_u8(blob, L.down_off + (size_t) r0 * row_bytes), row_bytes, sc, e0, e1,
                              K_in, N_out, r0, ent_dst, hq, out, sm.s_w, sm.s_part);
    }
}
#endif

template<int TG>
void launch_gu(dim3 grid, hipStream_t s, const unsigned long long* grp_ptr, const int32_t* grp_start,
               const int32_t* n_groups, const int32_t* ent_tok, const block_q8_1* X, const NativeExpertLayout& L,
               float* gate, float* up, bool allow_mma, [[maybe_unused]] int64_t cap_groups = 0,
               [[maybe_unused]] int64_t cap_entries = 0) {
#if defined(__HIP_PLATFORM_AMD__) && (defined(__gfx1200__) || defined(__gfx1201__) || defined(__gfx12__))
    if constexpr (TG == 40) {
        if (!g_old_kernels && !g_grouped_v1 && (L.n_embd % 64) == 0 && (L.n_ff % 64) == 0 &&
            (cap_entries >= 5 && cap_entries >= 5 * cap_groups)) {
            if (L.n_embd == 2304)
                native_gu_multi_kernel<40, false, 144, true><<<grid, 256, 0, s>>>(
                    grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up);
            else
                native_gu_multi_kernel<40, false, 0, true><<<grid, 256, 0, s>>>(
                    grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up);
            const dim3 gw((unsigned) ((2 * L.n_ff) / 16), grid.y);
            native_gu_nvfp4_wmma_kernel<<<gw, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up);
            return;
        }
    }
#endif
    if constexpr (TG == 18) {
        if (allow_mma && (g_gu_mma == 1 || (g_gu_mma == 2 && t_gu_mma_hint)) && !g_old_kernels && gu_mma_usable(L)) {
            const dim3 gm((unsigned) (2 * L.n_ff / kGmRows), grid.y);
            native_gu_mma_kernel<<<gm, 256, gu_mma_smem(L.n_embd), s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L,
                                                                         gate, up);
            return;
        }
    }
    if constexpr (kGu2Q2<TG>) {
        if (allow_mma && g_gu2 && !g_old_kernels && (gu2_usable(L) || gu2_usable(L, 160))) {
            const dim3 g2((unsigned) ((2 * L.n_ff + GU2_ROWS - 1) / GU2_ROWS), grid.y);
            if (gu2_usable(L)) native_gu2_kernel<TG><<<g2, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up);
            else native_gu2_kernel<TG, TG, 160><<<g2, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up);
            return;
        }
    }
    if constexpr (TG == 40 || TG == 8 || TG == 46) {   // n_embd 2304 (NVFP4 rows of 144 calls, Q8_0 of 288): the unrolled row
        constexpr int kc = TG == 40 ? 144 : 288;
        if (!g_old_kernels && L.n_embd == 2304) {
#if defined(__HIP_PLATFORM_AMD__)
            if (cap_entries > 0 && cap_entries <= 8) {
                native_gu_multi_kernel<TG, false, kc, false, 1><<<grid, 256, 0, s>>>(
                    grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up);
            } else if (cap_entries > 0 && cap_entries <= 32) {
                native_gu_multi_kernel<TG, false, kc, false, 4><<<grid, 256, 0, s>>>(
                    grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up);
            } else {
                native_gu_multi_kernel<TG, false, kc, false, 8><<<grid, 256, 0, s>>>(
                    grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up);
            }
#else
            native_gu_multi_kernel<TG, false, kc><<<grid, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up);
#endif
            return;
        }
    }
    const size_t sx_bytes = (size_t) kGuStageT * (size_t) (L.n_embd / 32) * sizeof(block_q8_1);
    if constexpr (!kSplit<TG>) native_gu_kernel<TG><<<grid, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up);
    else if (g_old_kernels) native_gu_kernel<TG><<<grid, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up);
    else if (g_gu_stage && sx_bytes <= 40 * 1024) {
        if constexpr (kStageIqGrid<TG>) {
            if (!g_stage_grid) {
                native_gu_multi_sx_kernel<TG, false><<<grid, 256, sx_bytes, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up);
                return;
            }
        }
        native_gu_multi_sx_kernel<TG><<<grid, 256, sx_bytes, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up);
    }
    else if constexpr (kStageIqGrid<TG>) {
        if (!g_stage_grid) {
            native_gu_multi_kernel<TG, false><<<grid, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up);
            return;
        }
        native_gu_multi_kernel<TG><<<grid, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up);
    } else native_gu_multi_kernel<TG><<<grid, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up);
}

// The rows native_down_sub8_kernel takes: kDownSub8Calls calls of a split format that native_down_multi_kernel runs
// through its generic path (not the n_ff 640 paths): n_ff 2304 of 256-value blocks, or NVFP4 at n_ff 1152.
template<int TD>
bool down_sub8(const NativeExpertLayout& L) {
    if constexpr (TD == 40) return L.n_ff == 1152;
    else if constexpr (TD == 8 || TD == 46) return L.n_ff == 1152 && L.n_embd == 2304;   // Q8_0 at 1152 x 2304: 144 calls
    else if constexpr (kDown40<TD> || TD == 42) return false;
    else return L.n_ff % Fmt<TD>::qk == 0 && (L.n_ff / Fmt<TD>::qk) * Fmt<TD>::ipb == kDownSub8Calls;
}

template<int TD>
void launch_down(dim3 grid, hipStream_t s, const unsigned long long* grp_ptr, const int32_t* grp_start,
                 const int32_t* n_groups, const int32_t* ent_dst, const block_q8_1* hq, const NativeExpertLayout& L,
                 float* out, bool dep = false, [[maybe_unused]] int64_t cap_groups = 0,
                 [[maybe_unused]] int64_t cap_entries = 0) {
#if defined(__HIP_PLATFORM_AMD__) && (defined(__gfx1200__) || defined(__gfx1201__) || defined(__gfx12__))
    if constexpr (TD == 40) {
        if (!g_old_kernels && !g_grouped_v1 && down_sub8<40>(L) && (L.n_embd % 64) == 0 && (L.n_ff % 64) == 0 &&
            (cap_entries >= 5 && cap_entries >= 5 * cap_groups)) {
            const dim3 g8((unsigned) ((L.n_embd + kDownSub8Rows - 1) / kDownSub8Rows), grid.y);
            if (dep) launch_dependent(native_down_sub8_kernel<40, true, true>, g8, s, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out);
            else native_down_sub8_kernel<40, false, true><<<g8, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out);
            const dim3 gw((unsigned) (L.n_embd / 16), grid.y);
            native_down_nvfp4_wmma_kernel<<<gw, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out);
            return;
        }
    }
#endif
    if constexpr (!kSplit<TD>) native_down_kernel<TD><<<grid, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out);
    else if (g_old_kernels) native_down_kernel<TD><<<grid, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out);
    else if (!g_grouped_v1 && down_sub8<TD>(L)) {
#if defined(__HIP_PLATFORM_AMD__)
        if constexpr (TD == 40 || TD == 8) {
            const bool use16 = (cap_groups > 0 && cap_groups <= 12);
            const dim3 g16((unsigned) ((L.n_embd + 15) / 16), grid.y);
            const dim3 g32((unsigned) ((L.n_embd + 31) / 32), grid.y);
            if (cap_entries > 0 && cap_entries <= 8) {
                if (use16) native_down_sub8_kernel<TD, false, false, 1, 16, true><<<g16, 128, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out);
                else native_down_sub8_kernel<TD, false, false, 1, 32, true><<<g32, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out);
            } else if constexpr (TD == 8) {
                if (cap_entries > 0 && cap_entries <= 32) {
                    if (use16) native_down_sub8_kernel<8, false, false, 4, 16, true><<<g16, 128, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out);
                    else native_down_sub8_kernel<8, false, false, 4, 32, true><<<g32, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out);
                } else {
                    if (use16) native_down_sub8_kernel<8, false, false, 8, 16, true><<<g16, 128, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out);
                    else native_down_sub8_kernel<8, false, false, 8, 32, true><<<g32, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out);
                }
            } else {
                if (use16) native_down_sub8_kernel<40, false, false, 4, 16, true><<<g16, 128, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out);
                else native_down_sub8_kernel<40, false, false, 4, 32, true><<<g32, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out);
            }
            return;
        }
#endif
        const dim3 g8((unsigned) ((L.n_embd + kDownSub8Rows - 1) / kDownSub8Rows), grid.y);
        if (dep) launch_dependent(native_down_sub8_kernel<TD, true>, g8, s, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out);
        else native_down_sub8_kernel<TD><<<g8, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out);
    }
    else if (dep) launch_dependent(native_down_multi_kernel<TD, true>, grid, s, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out);
    else native_down_multi_kernel<TD><<<grid, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out);
}

}  // namespace
}  // namespace basalt::kernels
