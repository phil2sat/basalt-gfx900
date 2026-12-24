#pragma once

#include "basalt/kernels/dp4a.hpp"
#include "basalt/kernels/packed_byte.hpp"
// Internal IQ device module. Include through iq_kernels.cu to preserve dependencies and order.
namespace basalt::kernels {
namespace {
// ---------------------------------------------------------------- the dot products (vecdotq.cuh)
__device__ __forceinline__ float f8_e4m3_value(uint8_t bits) {
    const uint8_t magnitude = bits & 0x7F;
    if (magnitude == 0x7F) return __int_as_float(0x7fc00000);
    const int exponent = (magnitude >> 3) & 0x0F;
    const int mantissa = magnitude & 0x07;
    float value = exponent == 0
        ? (float) mantissa * (1.0f / 512.0f)
        : ldexpf(1.0f + (float) mantissa * 0.125f, exponent - 7);
    return (bits & 0x80) ? -value : value;
}

__device__ __forceinline__ float vec_dot_f8_e4m3_q8_1(const void* __restrict__ vbq,
                                                      const block_q8_1* __restrict__ bq8_1,
                                                      const int& kbx, const int& iqs) {
    const uint8_t* weights = (const uint8_t*) vbq + 32 * kbx;
    const int8_t* activations = (const int8_t*) bq8_1->qs;
    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < 32; ++i) sum += f8_e4m3_value(weights[i]) * (float) activations[i];
    return __low2float(bq8_1->ds) * sum;
}

// Q1_0 and Q4_0/Q4_1: correctness-first GFX900 row dots. Each call consumes one Q8_1 chunk.
// The packed layouts and scale/minimum terms follow ggml's canonical block definitions.
__device__ __forceinline__ float vec_dot_q1_0_q8_1(const void* __restrict__ vbq,
                                                   const block_q8_1* __restrict__ bq8_1,
                                                   const int& kbx, const int& iqs) {
    const block_q1_0* bq = (const block_q1_0*) vbq + kbx;
    const int8_t* activations = (const int8_t*) bq8_1[iqs].qs;
    int sum = 0;
#pragma unroll
    for (int i = 0; i < 32; ++i) {
        const int bit = (bq->qs[i >> 3] >> (i & 7)) & 1;
        sum += (bit ? 1 : -1) * (int) activations[i];
    }
    return __half2float(bq->d) * __low2float(bq8_1[iqs].ds) * (float) sum;
}

__device__ __forceinline__ float vec_dot_q4_0_q8_1(const void* __restrict__ vbq,
                                                   const block_q8_1* __restrict__ bq8_1,
                                                   const int& kbx, const int& iqs) {
    const block_q4_0* bq = (const block_q4_0*) vbq + kbx;
    const int8_t* activations = (const int8_t*) bq8_1->qs;
    int sum_q = 0;
#pragma unroll
    for (int i = 0; i < 32; ++i) {
        const int packed = bq->qs[i & 15];
        const int q = i < 16 ? (packed & 0x0F) : (packed >> 4);
        sum_q += (q - 8) * (int) activations[i];
    }
    return __half2float(bq->d) * __low2float(bq8_1->ds) * (float) sum_q;
}

__device__ __forceinline__ float vec_dot_q4_1_q8_1(const void* __restrict__ vbq,
                                                   const block_q8_1* __restrict__ bq8_1,
                                                   const int& kbx, const int& iqs) {
    const block_q4_1* bq = (const block_q4_1*) vbq + kbx;
    const int8_t* activations = (const int8_t*) bq8_1->qs;
    const float2 dm = __half22float2(bq->dm);
    const float2 ds = __half22float2(bq8_1->ds);
    int sum_q = 0;
#pragma unroll
    for (int i = 0; i < 32; ++i) {
        const int packed = bq->qs[i & 15];
        const int q = i < 16 ? (packed & 0x0F) : (packed >> 4);
        sum_q += q * (int) activations[i];
    }
    return (float) sum_q * (dm.x * ds.x) + dm.y * ds.y;
}

// TQ1_0 stores 240 values as base-3 digits in qs and the final 16 in qh.
// Keep the canonical dequantization order so this generic MMVQ path is bit-compatible in layout.
__device__ __forceinline__ int tq1_0_value(const block_tq1_0* bq, int index) {
    constexpr uint8_t pow3[5] = {1, 3, 9, 27, 81};
    uint8_t packed;
    int power;
    if (index < 160) {
        power = index / 32;
        packed = (uint8_t) (bq->qs[index % 32] * pow3[power]);
    } else if (index < 240) {
        const int local = index - 160;
        power = local / 16;
        packed = (uint8_t) (bq->qs[32 + (local % 16)] * pow3[power]);
    } else {
        const int local = index - 240;
        power = local / 4;
        packed = (uint8_t) (bq->qh[local % 4] * pow3[power]);
    }
    return (int) (((uint16_t) packed * 3) >> 8) - 1;
}

__device__ __forceinline__ float vec_dot_tq1_0_q8_1(const void* __restrict__ vbq,
                                                    const block_q8_1* __restrict__ bq8_1,
                                                    const int& kbx, const int& iqs) {
    const block_tq1_0* bq = (const block_tq1_0*) vbq + kbx;
    const int8_t* activations = (const int8_t*) bq8_1[iqs].qs;
    int sum = 0;
#pragma unroll
    for (int i = 0; i < 32; ++i) sum += tq1_0_value(bq, iqs * 32 + i) * (int) activations[i];
    return __half2float(bq->d) * __low2float(bq8_1[iqs].ds) * (float) sum;
}

__device__ __forceinline__ float vec_dot_tq2_0_q8_1(const void* __restrict__ vbq,
                                                    const block_q8_1* __restrict__ bq8_1,
                                                    const int& kbx, const int& iqs) {
    const block_tq2_0* bq = (const block_tq2_0*) vbq + kbx;
    const int8_t* activations = (const int8_t*) bq8_1[iqs].qs;
    const int block_offset = (iqs / 4) * 32;
    const int shift = (iqs % 4) * 2;
    int sum = 0;
#pragma unroll
    for (int i = 0; i < 32; ++i) {
        const int q = (bq->qs[block_offset + i] >> shift) & 3;
        sum += (q - 1) * (int) activations[i];
    }
    return __half2float(bq->d) * __low2float(bq8_1[iqs].ds) * (float) sum;
}

__device__ __forceinline__ float vec_dot_q2_0_q8_1(const void* __restrict__ vbq, const block_q8_1* __restrict__ bq8_1,
                                                   const int& kbx, const int& iqs) {
    const block_q2_0* bq2_0 = (const block_q2_0*) vbq + kbx;
    const float d2 = bq2_0->d;
    const int16_t* qs = (const int16_t*) bq2_0->qs + iqs * 4;
    const block_q8_1* bq8_1_chunk = bq8_1 + iqs;
    int sumi = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int q = qs[j];
        const int u = get_int_b4(bq8_1_chunk->qs, j * 2 + 0);
        const int v = get_int_b4(bq8_1_chunk->qs, j * 2 + 1);
        const int qe = packed_byte_permute(0x020100FF, 0x020100FF, q >> 0);
        const int qo = packed_byte_permute(0x020100FF, 0x020100FF, q >> 2);
        const int qx = packed_byte_permute(qe, qo, 0x5140);
        const int qy = packed_byte_permute(qe, qo, 0x7362);
        sumi = DP4A(u, qx, sumi);
        sumi = DP4A(v, qy, sumi);
    }
    const float d8 = __low2float(bq8_1_chunk->ds);
    return d2 * d8 * sumi;
}

__device__ __forceinline__ float vec_dot_iq2_xxs_q8_1(const void* __restrict__ vbq, const block_q8_1* __restrict__ bq8_1,
                                                      const int& kbx, const int& iqs) {
    const block_iq2_xxs* bq2 = (const block_iq2_xxs*) vbq + kbx;
    const int q2 = get_int_b2(bq2->qs, iqs);
    const uint32_t aux32 = get_int_b2(bq2->qs, iqs + 1);
    int sumi = 0;
#pragma unroll
    for (int k0 = 0; k0 < 8; k0 += 2) {
        const uint2 grid_pos = ((const uint2*) iq2xxs_grid)[packed_byte(q2, k0 / 2)];
        const uint32_t signs = unpack_ksigns(aux32 >> (7 * k0 / 2));
        const int signs0 = packed_byte_ne4(signs & 0x08040201, 0);
        const int grid0 = packed_byte_sub4(grid_pos.x ^ signs0, signs0);
        const int u0 = get_int_b4(bq8_1[iqs / 2].qs, k0 + 0);
        sumi = DP4A(grid0, u0, sumi);
        const int signs1 = packed_byte_ne4(signs & 0x80402010, 0);
        const int grid1 = packed_byte_sub4(grid_pos.y ^ signs1, signs1);
        const int u1 = get_int_b4(bq8_1[iqs / 2].qs, k0 + 1);
        sumi = DP4A(grid1, u1, sumi);
    }
    const int ls = aux32 >> 27 | 1;
    sumi = sumi * ls / 8;
    const float d = __half2float(bq2->d) * __low2float(bq8_1[iqs / 2].ds);
    return d * sumi;
}

__device__ __forceinline__ float vec_dot_iq2_xs_q8_1(const void* __restrict__ vbq, const block_q8_1* __restrict__ bq8_1,
                                                     const int& kbx, const int& iqs) {
    const block_iq2_xs* bq2 = (const block_iq2_xs*) vbq + kbx;
    const int2 q2_packed = make_int2(get_int_b2(bq2->qs, iqs + 0), get_int_b2(bq2->qs, iqs + 1));
    const uint16_t* q2 = (const uint16_t*) &q2_packed;
    const int ls0 = bq2->scales[iqs / 2] & 0x0F;
    const int ls1 = bq2->scales[iqs / 2] >> 4;
    int sumi0 = 0, sumi1 = 0;
#pragma unroll
    for (int l0 = 0; l0 < 8; l0 += 2) {
        const uint2 grid_pos = ((const uint2*) iq2xs_grid)[q2[l0 / 2] & 0x1FF];
        const uint32_t signs = unpack_ksigns(q2[l0 / 2] >> 9);
        const int signs0 = packed_byte_ne4(signs & 0x08040201, 0);
        const int grid_l = packed_byte_sub4(grid_pos.x ^ signs0, signs0);
        const int u0 = get_int_b4(bq8_1[iqs / 2].qs, l0 + 0);
        const int signs1 = packed_byte_ne4(signs & 0x80402010, 0);
        const int grid_h = packed_byte_sub4(grid_pos.y ^ signs1, signs1);
        const int u1 = get_int_b4(bq8_1[iqs / 2].qs, l0 + 1);
        if (l0 < 4) {
            sumi0 = DP4A(grid_l, u0, sumi0);
            sumi0 = DP4A(grid_h, u1, sumi0);
        } else {
            sumi1 = DP4A(grid_l, u0, sumi1);
            sumi1 = DP4A(grid_h, u1, sumi1);
        }
    }
    const int sumi = (sumi0 * ls0 + sumi1 * ls1 + (sumi0 + sumi1) / 2) / 4;
    const float d = __half2float(bq2->d) * __low2float(bq8_1[iqs / 2].ds);
    return d * sumi;
}

__device__ __forceinline__ float vec_dot_iq2_s_q8_1(const void* __restrict__ vbq, const block_q8_1* __restrict__ bq8_1,
                                                    const int& kbx, const int& iqs) {
    const block_iq2_s* bq2 = (const block_iq2_s*) vbq + kbx;
    const int qs_packed = get_int_b2(bq2->qs, iqs / 2);
    const int qh = bq2->qh[iqs / 2];
    const int signs_packed_32 = get_int_b2(bq2->qs, QK_K / 32 + iqs / 2);
    const int ls0 = bq2->scales[iqs / 2] & 0x0F;
    const int ls1 = bq2->scales[iqs / 2] >> 4;
    int sumi0 = 0, sumi1 = 0;
#pragma unroll
    for (int l0 = 0; l0 < 8; l0 += 2) {
        const int* grid_pos = (const int*) (iq2s_grid + (packed_byte(qs_packed, l0 / 2) | ((qh << (8 - l0)) & 0x300)));
        const uint32_t sgn = packed_byte(signs_packed_32, l0 / 2);
        const int signs0 = packed_byte_ne4(((sgn & 0x03) << 7) | ((sgn & 0x0C) << 21), 0x00000000);
        const int signs1 = packed_byte_ne4(((sgn & 0x30) << 3) | ((sgn & 0xC0) << 17), 0x00000000);
        const int grid_l = packed_byte_sub4(grid_pos[0] ^ signs0, signs0);
        const int grid_h = packed_byte_sub4(grid_pos[1] ^ signs1, signs1);
        const int u0 = get_int_b4(bq8_1[iqs / 2].qs, l0 + 0);
        const int u1 = get_int_b4(bq8_1[iqs / 2].qs, l0 + 1);
        if (l0 < 4) {
            sumi0 = DP4A(grid_l, u0, sumi0);
            sumi0 = DP4A(grid_h, u1, sumi0);
        } else {
            sumi1 = DP4A(grid_l, u0, sumi1);
            sumi1 = DP4A(grid_h, u1, sumi1);
        }
    }
    const int sumi = (sumi0 * ls0 + sumi1 * ls1 + (sumi0 + sumi1) / 2) / 4;
    const float d = __half2float(bq2->d) * __low2float(bq8_1[iqs / 2].ds);
    return d * sumi;
}

__device__ __forceinline__ float vec_dot_iq3_xxs_q8_1(const void* __restrict__ vbq, const block_q8_1* __restrict__ bq8_1,
                                                      const int& kbx, const int& iqs) {
    const block_iq3_xxs* bq3 = (const block_iq3_xxs*) vbq + kbx;
    const int2 q3_packed = make_int2(get_int_b2(bq3->qs, iqs), get_int_b2(bq3->qs, iqs + 1));
    const uint32_t aux32 = get_int_b2(bq3->qs, QK_K / 16 + iqs / 2);
    int sumi = 0;
#pragma unroll
    for (int l0 = 0; l0 < 8; l0 += 2) {
        const int2 grid_pos = make_int2(iq3xxs_grid[packed_byte(q3_packed, l0 + 0)], iq3xxs_grid[packed_byte(q3_packed, l0 + 1)]);
        const uint32_t signs = unpack_ksigns(aux32 >> (7 * l0 / 2));
        const int signs0 = packed_byte_ne4(signs & 0x08040201, 0);
        const int grid_l = packed_byte_sub4(grid_pos.x ^ signs0, signs0);
        const int u0 = get_int_b4(bq8_1[iqs / 2].qs, l0 + 0);
        const int signs1 = packed_byte_ne4(signs & 0x80402010, 0);
        const int grid_h = packed_byte_sub4(grid_pos.y ^ signs1, signs1);
        const int u1 = get_int_b4(bq8_1[iqs / 2].qs, l0 + 1);
        sumi = DP4A(grid_l, u0, sumi);
        sumi = DP4A(grid_h, u1, sumi);
    }
    const int ls = aux32 >> 28;
    sumi = (ls * sumi + sumi / 2) / 2;
    const float d = __half2float(bq3->d) * __low2float(bq8_1[iqs / 2].ds);
    return d * sumi;
}

__device__ __forceinline__ float vec_dot_iq3_s_q8_1(const void* __restrict__ vbq, const block_q8_1* __restrict__ bq8_1,
                                                    const int& kbx, const int& iqs) {
    const block_iq3_s* bq3 = (const block_iq3_s*) vbq + kbx;
    const int2 qs_packed = make_int2(get_int_b2(bq3->qs, iqs + 0), get_int_b2(bq3->qs, iqs + 1));
    const int qh = bq3->qh[iqs / 2];
    const int signs_packed_32 = get_int_b2(bq3->signs, iqs / 2);
    int sumi = 0;
#pragma unroll
    for (int l0 = 0; l0 < 8; l0 += 2) {
        const int2 grid_pos = make_int2(iq3s_grid[packed_byte(qs_packed, l0 + 0) | ((qh << (8 - l0)) & 0x100)],
                                        iq3s_grid[packed_byte(qs_packed, l0 + 1) | ((qh << (7 - l0)) & 0x100)]);
        const uint32_t sgn = packed_byte(signs_packed_32, l0 / 2);
        const int signs0 = packed_byte_ne4(((sgn & 0x03) << 7) | ((sgn & 0x0C) << 21), 0x00000000);
        const int signs1 = packed_byte_ne4(((sgn & 0x30) << 3) | ((sgn & 0xC0) << 17), 0x00000000);
        const int grid_l = packed_byte_sub4(grid_pos.x ^ signs0, signs0);
        const int grid_h = packed_byte_sub4(grid_pos.y ^ signs1, signs1);
        const int u0 = get_int_b4(bq8_1[iqs / 2].qs, l0 + 0);
        const int u1 = get_int_b4(bq8_1[iqs / 2].qs, l0 + 1);
        sumi = DP4A(grid_l, u0, sumi);
        sumi = DP4A(grid_h, u1, sumi);
    }
    sumi *= 1 + 2 * ((bq3->scales[iqs / 4] >> ((iqs << 1) & 0x04)) & 0x0F);
    const float d = __half2float(bq3->d) * __low2float(bq8_1[iqs / 2].ds);
    return d * sumi;
}

__device__ __forceinline__ float vec_dot_iq1_m_q8_1(const void* __restrict__ vbq, const block_q8_1* __restrict__ bq8_1,
                                                    const int& kbx, const int& iqs) {
    const block_iq1_m* bq1 = (const block_iq1_m*) vbq + kbx;
    const int qs_packed = get_int_b4(bq1->qs, iqs);
    int sumi[2] = {0, 0};
    float sumf[2] = {0.0f, 0.0f};
#pragma unroll
    for (int l0 = 0; l0 < 8; l0 += 2) {
        const int qhl = bq1->qh[2 * iqs + l0 / 4] >> (4 * ((l0 / 2) % 2));
        const int grid = iq1s_grid_gpu[packed_byte(qs_packed, l0 / 2) | ((qhl & 0x07) << 8)];
        const int grid0 = (grid >> 0) & 0x0F0F0F0F;
        const int grid1 = (grid >> 4) & 0x0F0F0F0F;
        const int u0 = get_int_b4(bq8_1[iqs].qs, l0 + 0);
        const int u1 = get_int_b4(bq8_1[iqs].qs, l0 + 1);
        sumi[l0 / 4] = DP4A(grid0, u0, sumi[l0 / 4]);
        sumi[l0 / 4] = DP4A(grid1, u1, sumi[l0 / 4]);
        const float delta = -1.0f + IQ1M_DELTA - (qhl & 0x08) * (2.0f * IQ1M_DELTA / 0x08);
        int sumy = 0;
        sumy = DP4A(u0, 0x01010101, sumy);
        sumy = DP4A(u1, 0x01010101, sumy);
        sumf[l0 / 4] += delta * sumy;
    }
    const uint16_t* sc = (const uint16_t*) bq1->scales;
    iq1m_scale_t scale;
    scale.u16 = (sc[0] >> 12) | ((sc[1] >> 8) & 0x00F0) | ((sc[2] >> 4) & 0x0F00) | (sc[3] & 0xF000);
    const float d = __half2float(scale.f16) * __low2float(bq8_1[iqs].ds);
    const int tmp = sc[iqs / 2] >> (6 * (iqs % 2));
    const int sc0 = 2 * ((tmp >> 0) & 0x07) + 1;
    const int sc1 = 2 * ((tmp >> 3) & 0x07) + 1;
    return d * ((sumi[0] + sumf[0]) * sc0 + (sumi[1] + sumf[1]) * sc1);
}

// IQ1_S: 32 values per call (one q8_1 block), one 3-bit scale and one grid shift per 32.  The shift term uses the
// activation's integer sum (as IQ1_M above), so it is exact.
__device__ __forceinline__ float vec_dot_iq1_s_q8_1(const void* __restrict__ vbq, const block_q8_1* __restrict__ bq8_1,
                                                    const int& kbx, const int& iqs) {
    const block_iq1_s* bq1 = (const block_iq1_s*) vbq + kbx;
    const int qs_packed = get_int_b2(bq1->qs, iqs);
    const uint8_t* qs = (const uint8_t*) &qs_packed;
    const int qh = bq1->qh[iqs];
    int sumi = 0, sumy = 0;
#pragma unroll
    for (int l0 = 0; l0 < 8; l0 += 2) {
        const int grid = iq1s_grid_gpu[qs[l0 / 2] | (((qh >> 3 * (l0 / 2)) & 0x07) << 8)];
        const int grid0 = (grid >> 0) & 0x0F0F0F0F;
        const int grid1 = (grid >> 4) & 0x0F0F0F0F;
        const int u0 = get_int_b4(bq8_1[iqs].qs, l0 + 0);
        const int u1 = get_int_b4(bq8_1[iqs].qs, l0 + 1);
        sumi = DP4A(grid0, u0, sumi);
        sumi = DP4A(grid1, u1, sumi);
        sumy = DP4A(u0, 0x01010101, sumy);
        sumy = DP4A(u1, 0x01010101, sumy);
    }
    const float d1q = __half2float(bq1->d) * (((qh >> 11) & 0x0E) + 1);
    const float delta = -1.0f + IQ1S_DELTA - (qh & 0x8000) * (2.0f * IQ1S_DELTA / 0x8000);
    return d1q * __low2float(bq8_1[iqs].ds) * ((float) sumi + delta * (float) sumy);
}

__device__ __forceinline__ float vec_dot_iq4_nl_q8_1(const void* __restrict__ vbq, const block_q8_1* __restrict__ bq8_1,
                                                     const int& kbx, const int& iqs) {
    const block_iq4_nl* bq4 = (const block_iq4_nl*) vbq + kbx;
    const int* q8 = (const int*) bq8_1->qs + iqs;
    int sumi = 0;
#pragma unroll
    for (int l = 0; l < 2; ++l) {
        const int aux_q4 = get_int_b2(bq4->qs, iqs + l);
        const int2 v = get_int_from_table_16(aux_q4, kvalues_iq4nl);
        sumi = DP4A(v.x, q8[l + 0], sumi);
        sumi = DP4A(v.y, q8[l + 4], sumi);
    }
    const float d = __half2float(bq4->d) * __low2float(bq8_1->ds);
    return d * sumi;
}

// MXFP4: 32 values with one E8M0 scale, one call per block (llama.cpp's vec_dot_mxfp4_q8_1, VDR 2).  Byte j of qs
// holds value j (low nibble) and value j + 16 (high nibble) like IQ4_NL, but the blocks are 17 bytes: the weight
// words go through get_int_b1, the activation words are aligned.
__device__ __forceinline__ float vec_dot_mxfp4_q8_1(const void* __restrict__ vbq, const block_q8_1* __restrict__ bq8_1,
                                                    const int& kbx, const int& iqs) {
    const block_mxfp4* bq4 = (const block_mxfp4*) vbq + kbx;
    const int* q8 = (const int*) bq8_1->qs + iqs;
    int sumi = 0;
#pragma unroll
    for (int l = 0; l < 2; ++l) {
        const int aux_q4 = get_int_b1(bq4->qs, iqs + l);
        const int2 v = get_int_from_table_16(aux_q4, kvalues_mxfp4);
        sumi = DP4A(v.x, q8[l + 0], sumi);
        sumi = DP4A(v.y, q8[l + 4], sumi);
    }
    const float d = mxfp4_scale(bq4->e) * __low2float(bq8_1->ds);
    return d * sumi;
}

// IQ4_XS: 256 values as 8 sub-blocks of 32 (6-bit scale each); one call covers one sub-block (iqs = 4 * sub-block),
// and `bq8_1` is the super-block's first q8_1 block, so the call's activation is bq8_1[iqs / 4].  The GSQ-RCO IQ3_S
// file keeps one layer's routed gate/up experts in this format.
__device__ __forceinline__ float vec_dot_iq4_xs_q8_1(const void* __restrict__ vbq, const block_q8_1* __restrict__ bq8_1,
                                                     const int& kbx, const int& iqs) {
    const block_iq4_xs* bq4 = (const block_iq4_xs*) vbq + kbx;
    int sumi = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int aux_q4 = get_int_b4(bq4->qs, iqs + j);
        const int2 v = get_int_from_table_16(aux_q4, kvalues_iq4nl);
        const int u0 = get_int_b4(bq8_1[iqs / 4].qs, j + 0);
        const int u1 = get_int_b4(bq8_1[iqs / 4].qs, j + 4);
        sumi = DP4A(v.x, u0, sumi);
        sumi = DP4A(v.y, u1, sumi);
    }
    const int ls = ((bq4->scales_l[iqs / 8] >> (iqs & 0x04)) & 0x0F) | (((bq4->scales_h >> (iqs / 2)) & 0x03) << 4);
    sumi *= ls - 32;
    const float d = __half2float(bq4->d) * __low2float(bq8_1[iqs / 4].ds);
    return d * sumi;
}

// ---------------------------------------------------------------- UD-Q4_K_XL experts
// Q4_K / Q5_K gate/up and Q5_1 / Q8_0 down: llama.cpp's vec_dot_*_q8_1 (vecdotq.cuh, VDR 2 each), transcribed; the
// Q5_1 min term is the one departure (below).
constexpr int VDR_Q4_K = 2, VDR_Q5_K = 2, VDR_Q5_1 = 2, VDR_Q5_0 = 2, VDR_Q8_0 = 2;

__device__ __forceinline__ float vec_dot_q4_K_q8_1_impl_vmmq(const int* __restrict__ v, const int* __restrict__ u,
                                                             const uint32_t scm,
                                                             const half2& dm4, const float* __restrict__ d8) {
    float sumf_d = 0.0f;
    float sumf_m = 0.0f;
#pragma unroll
    for (int i = 0; i < QR4_K; ++i) {
        const int v0i = (v[0] >> (4 * i)) & 0x0F0F0F0F;
        const int v1i = (v[1] >> (4 * i)) & 0x0F0F0F0F;
        const int dot1 = DP4A(v1i, u[2 * i + 1], DP4A(v0i, u[2 * i + 0], 0));
        const int dot2 = DP4A(0x01010101, u[2 * i + 1], DP4A(0x01010101, u[2 * i + 0], 0));
        sumf_d += d8[i] * (dot1 * (int) packed_byte(scm, i));
        sumf_m += d8[i] * (dot2 * (int) packed_byte(scm, 2 + i));   // the min times the sum of the QUANTIZED activations
    }
    const float2 dm4f = __half22float2(dm4);
    return dm4f.x * sumf_d - dm4f.y * sumf_m;
}
__device__ __forceinline__ float vec_dot_q5_K_q8_1_impl_vmmq(const int* __restrict__ vl, const int* __restrict__ vh,
                                                             const int* __restrict__ u, const uint32_t scm,
                                                             const half2& dm5,
                                                             const float* __restrict__ d8) {
    float sumf_d = 0.0f;
    float sumf_m = 0.0f;
#pragma unroll
    for (int i = 0; i < QR5_K; ++i) {
        const int vl0i = (vl[0] >> (4 * i)) & 0x0F0F0F0F;
        const int vl1i = (vl[1] >> (4 * i)) & 0x0F0F0F0F;
        const int vh0i = ((vh[0] >> i) << 4) & 0x10101010;
        const int vh1i = ((vh[1] >> i) << 4) & 0x10101010;
        const int v0i = vl0i | vh0i;
        const int v1i = vl1i | vh1i;
        const int dot1 = DP4A(v0i, u[2 * i + 0], DP4A(v1i, u[2 * i + 1], 0));
        const int dot2 = DP4A(0x01010101, u[2 * i + 0], DP4A(0x01010101, u[2 * i + 1], 0));
        sumf_d += d8[i] * (dot1 * (int) packed_byte(scm, i));
        sumf_m += d8[i] * (dot2 * (int) packed_byte(scm, 2 + i));
    }
    const float2 dm5f = __half22float2(dm5);
    return dm5f.x * sumf_d - dm5f.y * sumf_m;
}
// the 6-bit scales and mins of the 32-value group pair bq8_offset / 2, branchless (llama.cpp; shared by Q4_K, Q5_K)
__device__ __forceinline__ void k_scale_min(const uint8_t* scales8, int bq8_offset, uint16_t aux[2]) {
    const uint16_t* scales = (const uint16_t*) scales8;
    const int j = bq8_offset / 2;
    const int jm = j & 1;
    const uint32_t s0 = scales[jm + 0];
    const uint32_t s2 = scales[jm + 2];
    const uint32_t s4 = scales[jm + 4];
    const uint32_t hi = (uint32_t) -(int32_t) (j >= 2);
    aux[0] = (uint16_t) (((s0 & 0x3f3f) & ~hi) | ((((s4 >> 0) & 0x0f0f) | ((s0 & 0xc0c0) >> 2)) & hi));
    aux[1] = (uint16_t) (((s2 & 0x3f3f) & ~hi) | ((((s4 >> 4) & 0x0f0f) | ((s2 & 0xc0c0) >> 2)) & hi));
}
__device__ __forceinline__ float vec_dot_q4_K_q8_1(const void* __restrict__ vbq, const block_q8_1* __restrict__ bq8_1,
                                                   const int& kbx, const int& iqs) {
    const block_q4_K* bq4_K = (const block_q4_K*) vbq + kbx;
    int v[2];
    int u[2 * QR4_K];
    float d8[QR4_K];
    const int bq8_offset = QR4_K * ((iqs / 2) / (QI8_1 / 2));
    const int* q4 = (const int*) (bq4_K->qs + 16 * bq8_offset + 4 * ((iqs / 2) % 4));
    v[0] = q4[0];
    v[1] = q4[4];
    uint16_t aux[2];
    k_scale_min(bq4_K->scales, bq8_offset, aux);
    const uint32_t scm = pack_scale_min(aux);
#pragma unroll
    for (int i = 0; i < QR4_K; ++i) {
        const block_q8_1* bq8i = bq8_1 + bq8_offset + i;
        d8[i] = __low2float(bq8i->ds);
        const int* q8 = (const int*) bq8i->qs + ((iqs / 2) % 4);
        u[2 * i + 0] = q8[0];
        u[2 * i + 1] = q8[4];
    }
    return vec_dot_q4_K_q8_1_impl_vmmq(v, u, scm, bq4_K->dm, d8);
}
__device__ __forceinline__ float vec_dot_q5_K_q8_1(const void* __restrict__ vbq, const block_q8_1* __restrict__ bq8_1,
                                                   const int& kbx, const int& iqs) {
    const block_q5_K* bq5_K = (const block_q5_K*) vbq + kbx;
    int vl[2];
    int vh[2];
    int u[2 * QR5_K];
    float d8[QR5_K];
    const int bq8_offset = QR5_K * ((iqs / 2) / (QI8_1 / 2));
    const int* ql = (const int*) (bq5_K->qs + 16 * bq8_offset + 4 * ((iqs / 2) % 4));
    const int* qh = (const int*) (bq5_K->qh + 4 * ((iqs / 2) % 4));
    vl[0] = ql[0];
    vl[1] = ql[4];
    vh[0] = qh[0] >> bq8_offset;
    vh[1] = qh[4] >> bq8_offset;
    uint16_t aux[2];
    k_scale_min(bq5_K->scales, bq8_offset, aux);
    const uint32_t scm = pack_scale_min(aux);
#pragma unroll
    for (int i = 0; i < QR5_K; ++i) {
        const block_q8_1* bq8i = bq8_1 + bq8_offset + i;
        d8[i] = __low2float(bq8i->ds);
        const int* q8 = (const int*) bq8i->qs + ((iqs / 2) % 4);
        u[2 * i + 0] = q8[0];
        u[2 * i + 1] = q8[4];
    }
    return vec_dot_q5_K_q8_1_impl_vmmq(vl, vh, u, scm, bq5_K->dm, d8);
}
// Q5_1: llama.cpp's integer chain, but the min term multiplies the sum of the QUANTIZED activations (dp4a with
// 0x01010101, times d8) instead of the q8_1 block's `ds.y`, which our quantizer (like llama.cpp's) fills with the sum
// of the ORIGINAL activations.  That is ggml-cpu's convention (its q8_1 `s` is d * sum(q)) and the one the K-quant
// mins above use; the scaled and the min term then see the same activation, which has the lower relative error per
// expert.  Result: sumi * (d5 * d8) + sumu * (m5 * d8).
// Q5_0: llama.cpp's integer chain verbatim (vecdotq.cuh vec_dot_q5_0_q8_1_impl) -- symmetric (one delta, no
// learned min), so unlike Q5_1 there is no min-term rounding choice to make: the constant -16 per-weight offset
// is accounted for via the q8_1 block's `ds.y` (sum of the ORIGINAL activations), exactly as upstream.
__device__ __forceinline__ float vec_dot_q5_0_q8_1(const void* __restrict__ vbq, const block_q8_1* __restrict__ bq8_1,
                                                   const int& kbx, const int& iqs) {
    const block_q5_0* bq5_0 = (const block_q5_0*) vbq + kbx;
    int sumi = 0;
#pragma unroll
    for (int i = 0; i < VDR_Q5_0; ++i) {
        const int vl = get_int_b2(bq5_0->qs, iqs + i);
        const int vh = get_int_b2(bq5_0->qh, 0) >> (4 * (iqs + i));
        const int u0 = get_int_b4(bq8_1->qs, iqs + i), u1 = get_int_b4(bq8_1->qs, iqs + i + QI5_0);
        int vi0 = (vl >> 0) & 0x0F0F0F0F;
        vi0 |= (vh << 4) & 0x00000010;
        vi0 |= (vh << 11) & 0x00001000;
        vi0 |= (vh << 18) & 0x00100000;
        vi0 |= (vh << 25) & 0x10000000;
        sumi = DP4A(vi0, u0, sumi);
        int vi1 = (vl >> 4) & 0x0F0F0F0F;
        vi1 |= (vh >> 12) & 0x00000010;
        vi1 |= (vh >> 5) & 0x00001000;
        vi1 |= (vh << 2) & 0x00100000;
        vi1 |= (vh << 9) & 0x10000000;
        sumi = DP4A(vi1, u1, sumi);
    }
    const float d5 = __half2float(bq5_0->d);
    const float d8 = __low2float(bq8_1->ds);
    const float s8 = __high2float(bq8_1->ds);
    return d5 * (sumi * d8 - (16.0f * VDR_Q5_0 / QI5_0) * s8);
}
__device__ __forceinline__ float vec_dot_q5_1_q8_1(const void* __restrict__ vbq, const block_q8_1* __restrict__ bq8_1,
                                                   const int& kbx, const int& iqs) {
    const block_q5_1* bq5_1 = (const block_q5_1*) vbq + kbx;
    int sumi = 0, sumu = 0;
#pragma unroll
    for (int i = 0; i < VDR_Q5_1; ++i) {
        const int vl = get_int_b4(bq5_1->qs, iqs + i);
        const int vh = get_int_b4(bq5_1->qh, 0) >> (4 * (iqs + i));
        const int u0 = get_int_b4(bq8_1->qs, iqs + i), u1 = get_int_b4(bq8_1->qs, iqs + i + QI5_1);
        int vi0 = (vl >> 0) & 0x0F0F0F0F;
        vi0 |= (vh << 4) & 0x00000010;
        vi0 |= (vh << 11) & 0x00001000;
        vi0 |= (vh << 18) & 0x00100000;
        vi0 |= (vh << 25) & 0x10000000;
        sumi = DP4A(vi0, u0, sumi);
        int vi1 = (vl >> 4) & 0x0F0F0F0F;
        vi1 |= (vh >> 12) & 0x00000010;
        vi1 |= (vh >> 5) & 0x00001000;
        vi1 |= (vh << 2) & 0x00100000;
        vi1 |= (vh << 9) & 0x10000000;
        sumi = DP4A(vi1, u1, sumi);
        sumu = DP4A(0x01010101, u1, DP4A(0x01010101, u0, sumu));
    }
    const float2 dm5 = __half22float2(bq5_1->dm);
    const float d8 = __low2float(bq8_1->ds);
    return fmaf((float) sumi, dm5.x * d8, (float) sumu * (dm5.y * d8));
}
__device__ __forceinline__ float vec_dot_q8_0_q8_1(const void* __restrict__ vbq, const block_q8_1* __restrict__ bq8_1,
                                                   const int& kbx, const int& iqs) {
    const block_q8_0* bq8_0 = (const block_q8_0*) vbq + kbx;
    int sumi = 0;
#pragma unroll
    for (int i = 0; i < VDR_Q8_0; ++i)
        sumi = DP4A(get_int_b2(bq8_0->qs, iqs + i), get_int_b4(bq8_1->qs, iqs + i), sumi);
    const float d8_0 = __half2float(bq8_0->d), d8_1 = __low2float(bq8_1->ds);
    return d8_0 * d8_1 * ((float) sumi);
}

// Q2_K / Q3_K (vecdotq.cuh's vec_dot_q2_K_q8_1 / vec_dot_q3_K_q8_1, VDR 1).  The arithmetic after the weight loads
// is one function each, shared with Split<10> / Split<11>, so both run the same operations.
// Q2_K: sc[i] is the block's 4-bit scale | 4-bit min byte of group i; the min term multiplies the sum of the quantized
// activations, as upstream.
__device__ __forceinline__ float q2_K_dot(const int v, const int* __restrict__ u, const uint8_t (&sc)[QR2_K],
                                          const half2& dm2, const float* __restrict__ d8) {
    float sumf_d = 0.0f;
    float sumf_m = 0.0f;
#pragma unroll
    for (int i = 0; i < QR2_K; ++i) {
        const int vi = (v >> (2 * i)) & 0x03030303;
        sumf_d += d8[i] * (DP4A(vi, u[i], 0) * (sc[i] & 0xF));
        int m = sc[i] >> 4;   // the min, in every byte
        m |= m << 8;
        m |= m << 16;
        sumf_m += d8[i] * DP4A(m, u[i], 0);
    }
    const float2 dm2f = __half22float2(dm2);
    return dm2f.x * sumf_d - dm2f.y * sumf_m;
}
__device__ __forceinline__ void q2_K_scales(const block_q2_K* b, int iqs, uint8_t (&sc)[QR2_K]) {
    const int scale_offset = iqs - iqs % QI8_1 + (iqs % QI8_1) / (QI8_1 / 2);
#pragma unroll
    for (int i = 0; i < QR2_K; ++i) sc[i] = b->scales[scale_offset + 2 * i];
}
// Q3_K: sc[i] is group i's signed 6-bit scale
__device__ __forceinline__ float q3_K_dot(const int vl, const int vh, const int* __restrict__ u, const int (&sc)[QR3_K],
                                          const float d3, const float* __restrict__ d8) {
    float sumf = 0.0f;
#pragma unroll
    for (int i = 0; i < QR3_K; ++i) {
        const int vil = (vl >> (2 * i)) & 0x03030303;
        const int vih = ((vh >> i) << 2) & 0x04040404;
        const int vi = packed_s8_sub_sat4(vil, vih);
        sumf += d8[i] * (DP4A(vi, u[i], 0) * sc[i]);
    }
    return d3 * sumf;
}
__device__ __forceinline__ void q3_K_scales(const block_q3_K* b, int iqs, int (&sc)[QR3_K]) {
    const int scale_offset = iqs - iqs % QI8_1 + (iqs % QI8_1) / (QI8_1 / 2);
#pragma unroll
    for (int i = 0; i < QR3_K; ++i) {
        const int isc = scale_offset + 2 * i;
        const int isc_low = isc % (QK_K / 32);
        const int sc_shift_low = 4 * (isc / (QK_K / 32));
        const int sc_low = (b->scales[isc_low] >> sc_shift_low) & 0xF;
        const int isc_high = isc % (QK_K / 64);
        const int sc_shift_high = 2 * (isc / (QK_K / 64));
        const int sc_high = ((b->scales[(QK_K / 32) + isc_high] >> sc_shift_high) & 3) << 4;
        sc[i] = (sc_low | sc_high) - 32;
    }
}
// the activation words and scales of the four q8_1 blocks a Q2_K / Q3_K call meets
template<int QR>
__device__ __forceinline__ void kq23_act(const block_q8_1* __restrict__ bq8_1, int bq8_offset, int iqs, int (&u)[QR],
                                         float (&d8)[QR]) {
#pragma unroll
    for (int i = 0; i < QR; ++i) {
        u[i] = get_int_b4(bq8_1[bq8_offset + i].qs, iqs % QI8_1);
        d8[i] = __low2float(bq8_1[bq8_offset + i].ds);
    }
}
__device__ __forceinline__ float vec_dot_q2_K_q8_1(const void* __restrict__ vbq, const block_q8_1* __restrict__ bq8_1,
                                                   const int& kbx, const int& iqs) {
    const block_q2_K* bq2_K = (const block_q2_K*) vbq + kbx;
    uint8_t sc[QR2_K];
    q2_K_scales(bq2_K, iqs, sc);
    const int v = get_int_b4(bq2_K->qs, iqs);
    int u[QR2_K];
    float d8[QR2_K];
    kq23_act<QR2_K>(bq8_1, QR2_K * (iqs / QI8_1), iqs, u, d8);
    return q2_K_dot(v, u, sc, bq2_K->dm, d8);
}
__device__ __forceinline__ float vec_dot_q3_K_q8_1(const void* __restrict__ vbq, const block_q8_1* __restrict__ bq8_1,
                                                   const int& kbx, const int& iqs) {
    const block_q3_K* bq3_K = (const block_q3_K*) vbq + kbx;
    const int bq8_offset = QR3_K * (iqs / (QI3_K / 2));
    int sc[QR3_K];
    q3_K_scales(bq3_K, iqs, sc);
    const int vl = get_int_b2(bq3_K->qs, iqs);
    const int vh = ~get_int_b2(bq3_K->hmask, iqs % (QI3_K / 2)) >> bq8_offset;   // a 0/1 bit subtracts 4/0
    int u[QR3_K];
    float d8[QR3_K];
    kq23_act<QR3_K>(bq8_1, bq8_offset, iqs, u, d8);
    return q3_K_dot(vl, vh, u, sc, __half2float(bq3_K->d), d8);
}

// NVFP4's UE4M3 sub-block scale as ggml decodes it (half the value, kvalues_fp4 being doubled; 0 and 0x7F as 0, bit 7
// ignored), built from its bits: exact, and the same float as the CPU tier's nvfp4_scale.
__device__ __forceinline__ float nvfp4_scale_dev(uint32_t x) {
    const uint32_t v = x & 0x7Fu;
    if (v == 0u || v == 0x7Fu) return 0.0f;
    const __hip_fp8_storage_t fp8 = static_cast<__hip_fp8_storage_t>(v);
    const __half value = __half(__hip_cvt_fp8_to_halfraw(fp8, __HIP_E4M3));
    return __half2float(value) * 0.5f;
}
// NVFP4: one call per 16-value sub-block (iqs 0..3).  Sub-block s meets q8_1 block s/2, half s&1; its byte j holds
// value j (low nibble) and value j + 8 (high nibble), so the low nibbles of a word meet activation word w and the
// high ones word w + 2.  Integer sum per sub-block, scaled by d8 * d4 in float (the per-expert FP32 scale is applied
// by the expert kernels).
__device__ __forceinline__ float vec_dot_nvfp4_q8_1(const void* __restrict__ vbq, const block_q8_1* __restrict__ bq8_1,
                                                    const int& kbx, const int& iqs) {
    const block_nvfp4* b = (const block_nvfp4*) vbq + kbx;
    const block_q8_1* y = bq8_1 + (iqs >> 1);
    const int a0 = 4 * (iqs & 1);
    int sumi = 0;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int2 v = get_int_from_table_16(get_int_b4(b->qs, 2 * iqs + i), kvalues_fp4);
        sumi = DP4A(v.x, get_int_b4(y->qs, a0 + i), sumi);
        sumi = DP4A(v.y, get_int_b4(y->qs, a0 + i + 2), sumi);
    }
    return __low2float(y->ds) * nvfp4_scale_dev(b->d[iqs]) * (float) sumi;
}

__device__ __forceinline__ float ue8m0_scale_dev(uint8_t u) {
    if (u == 0xFFu) return 0.0f;
    return u == 0u ? __uint_as_float(0x00400000u) : __uint_as_float((uint32_t) u << 23);
}

// MXFP8: 16 quarters of 8 E4M3 codes per 128-value block (iqs in 0..15: sub-block iqs>>2, quarter iqs&3).
__device__ __forceinline__ float vec_dot_mxfp8_q8_1(const void* __restrict__ vbq, const block_q8_1* __restrict__ bq8_1,
                                                    const int& kbx, const int& iqs) {
    const block_mxfp8* b = (const block_mxfp8*) vbq + kbx;
    const int sb = iqs >> 2, qtr = iqs & 3;
    const block_q8_1* y = bq8_1 + sb;
    const uint8_t* q = b->qs + 8 * iqs;
    float sumf = 0.0f;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const uint32_t q4 = *(const uint32_t*) (q + 4 * i);
        const int a4 = get_int_b4(y->qs, 2 * qtr + i);
        const float2 f0 = __half22float2(__half2(__hip_cvt_fp8x2_to_halfraw2((__hip_fp8x2_storage_t) (q4 & 0xFFFFu), __HIP_E4M3)));
        const float2 f1 = __half22float2(__half2(__hip_cvt_fp8x2_to_halfraw2((__hip_fp8x2_storage_t) (q4 >> 16), __HIP_E4M3)));
        sumf = fmaf(f0.x, (float) (int8_t) (a4), sumf);
        sumf = fmaf(f0.y, (float) (int8_t) (a4 >> 8), sumf);
        sumf = fmaf(f1.x, (float) (int8_t) (a4 >> 16), sumf);
        sumf = fmaf(f1.y, (float) (int8_t) (a4 >> 24), sumf);
    }
    return __low2float(y->ds) * ue8m0_scale_dev(b->d[sb]) * sumf;
}

// Q6_K (vecdotq.cuh's vec_dot_q6_K_q8_1, VDR 1)
__device__ __forceinline__ float vec_dot_q6_K_q8_1(const void* __restrict__ vbq, const block_q8_1* __restrict__ bq8_1,
                                                   const int& kbx, const int& iqs) {
    const block_q6_K* bq6 = (const block_q6_K*) vbq + kbx;
    const int bq8_offset = 2 * QR6_K * (iqs / (QI6_K / 2)) + (iqs % (QI6_K / 2)) / (QI6_K / 4);
    const int scale_offset = (QI6_K / 4) * (iqs / (QI6_K / 2)) + (iqs % (QI6_K / 2)) / (QI6_K / 8);
    const int vh_shift = 2 * ((iqs % (QI6_K / 2)) / (QI6_K / 4));
    const int vl = get_int_b2(bq6->ql, iqs);
    const int vh = get_int_b2(bq6->qh, (QI6_K / 4) * (iqs / (QI6_K / 2)) + iqs % (QI6_K / 4)) >> vh_shift;
    const int8_t* scales = bq6->scales + scale_offset;
    float sumf = 0.0f;
#pragma unroll
    for (int i = 0; i < QR6_K; ++i) {
        const int u = get_int_b4(bq8_1[bq8_offset + 2 * i].qs, iqs % QI8_1);
        const float d8 = __low2float(bq8_1[bq8_offset + 2 * i].ds);
        const int sc = scales[4 * i];
        const int vil = (vl >> (4 * i)) & 0x0F0F0F0F;
        const int vih = ((vh >> (4 * i)) << 4) & 0x30303030;
        const int vi = packed_s8_sub_sat4((vil | vih), 0x20202020);
        sumf += d8 * (DP4A(vi, u, 0) * sc);
    }
    return __half2float(bq6->d) * sumf;
}

// ---------------------------------------------------------------- the formats
// qk = values per block, ipb = dot calls per block (qi / vdr), step = the iqs stride between calls.
__device__ __forceinline__ int ptq1_0_value(const block_ptq1_0* bq, int index) {
    constexpr uint8_t pow3[5] = {1, 3, 9, 27, 81};
    uint8_t packed;
    int power;
    if (index < 80) {
        power = index / 16;
        packed = (uint8_t) (bq->qs[index % 16] * pow3[power]);
    } else if (index < 120) {
        const int local = index - 80;
        power = local / 8;
        packed = (uint8_t) (bq->qs[16 + (local % 8)] * pow3[power]);
    } else {
        const int local = index - 120;
        power = local / 2;
        packed = (uint8_t) (bq->qh[local % 2] * pow3[power]);
    }
    return (int) (((uint16_t) packed * 3) >> 8) - 1;
}

__device__ __forceinline__ float vec_dot_ptq1_0_q8_1(const void* __restrict__ vbq,
                                                     const block_q8_1* __restrict__ bq8_1,
                                                     const int& kbx, const int& iqs) {
    const block_ptq1_0* bq = (const block_ptq1_0*) vbq + kbx;
    const int8_t* activations = (const int8_t*) bq8_1[iqs].qs;
    int sum = 0;
#pragma unroll
    for (int i = 0; i < 32; ++i) sum += ptq1_0_value(bq, iqs * 32 + i) * (int) activations[i];
    return __half2float(bq->d) * __low2float(bq8_1[iqs].ds) * (float) sum;
}

template<int TY> struct Fmt;
template<> struct Fmt<41> { static constexpr int qk = 128, ipb = 4, step = 1;
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return vec_dot_q1_0_q8_1(v, y, kbx, iqs); } };
template<> struct Fmt<2> { static constexpr int qk = 32, ipb = 1, step = 1;
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return vec_dot_q4_0_q8_1(v, y, kbx, iqs); } };
template<> struct Fmt<3> { static constexpr int qk = 32, ipb = 1, step = 1;
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return vec_dot_q4_1_q8_1(v, y, kbx, iqs); } };
template<> struct Fmt<34> { static constexpr int qk = 256, ipb = 8, step = 1;
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return vec_dot_tq1_0_q8_1(v, y, kbx, iqs); } };
template<> struct Fmt<35> { static constexpr int qk = 256, ipb = 8, step = 1;
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return vec_dot_tq2_0_q8_1(v, y, kbx, iqs); } };
template<> struct Fmt<143> { static constexpr int qk = 128, ipb = 4, step = 1;
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return vec_dot_ptq1_0_q8_1(v, y, kbx, iqs); } };
template<> struct Fmt<43> { static constexpr int qk = 32, ipb = 1, step = 1;
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return vec_dot_f8_e4m3_q8_1(v, y, kbx, iqs); } };
template<> struct Fmt<16> { static constexpr int qk = 256, ipb = 8, step = 2;
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return vec_dot_iq2_xxs_q8_1(v, y, kbx, iqs); } };
template<> struct Fmt<17> { static constexpr int qk = 256, ipb = 8, step = 2;
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return vec_dot_iq2_xs_q8_1(v, y, kbx, iqs); } };
template<> struct Fmt<18> { static constexpr int qk = 256, ipb = 8, step = 2;
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return vec_dot_iq3_xxs_q8_1(v, y, kbx, iqs); } };
template<> struct Fmt<20> { static constexpr int qk = 32, ipb = 2, step = 2;
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return vec_dot_iq4_nl_q8_1(v, y, kbx, iqs); } };
template<> struct Fmt<39> { static constexpr int qk = 32, ipb = 2, step = 2;
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return vec_dot_mxfp4_q8_1(v, y, kbx, iqs); } };
template<> struct Fmt<21> { static constexpr int qk = 256, ipb = 8, step = 2;
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return vec_dot_iq3_s_q8_1(v, y, kbx, iqs); } };
template<> struct Fmt<23> { static constexpr int qk = 256, ipb = 8, step = 4;
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return vec_dot_iq4_xs_q8_1(v, y, kbx, iqs); } };
template<> struct Fmt<22> { static constexpr int qk = 256, ipb = 8, step = 2;
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return vec_dot_iq2_s_q8_1(v, y, kbx, iqs); } };
template<> struct Fmt<29> { static constexpr int qk = 256, ipb = 8, step = 1;
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return vec_dot_iq1_m_q8_1(v, y, kbx, iqs); } };
template<> struct Fmt<19> { static constexpr int qk = 256, ipb = 8, step = 1;
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return vec_dot_iq1_s_q8_1(v, y, kbx, iqs); } };
template<> struct Fmt<42> { static constexpr int qk = 64, ipb = 2, step = 1;
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return vec_dot_q2_0_q8_1(v, y, kbx, iqs); } };
template<> struct Fmt<12> { static constexpr int qk = 256, ipb = QI4_K / VDR_Q4_K, step = VDR_Q4_K;
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return vec_dot_q4_K_q8_1(v, y, kbx, iqs); } };
template<> struct Fmt<13> { static constexpr int qk = 256, ipb = QI5_K / VDR_Q5_K, step = VDR_Q5_K;
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return vec_dot_q5_K_q8_1(v, y, kbx, iqs); } };
template<> struct Fmt<10> { static constexpr int qk = 256, ipb = QI2_K, step = 1;
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return vec_dot_q2_K_q8_1(v, y, kbx, iqs); } };
template<> struct Fmt<11> { static constexpr int qk = 256, ipb = QI3_K, step = 1;
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return vec_dot_q3_K_q8_1(v, y, kbx, iqs); } };
template<> struct Fmt<14> { static constexpr int qk = 256, ipb = QI6_K, step = 1;
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return vec_dot_q6_K_q8_1(v, y, kbx, iqs); } };
template<> struct Fmt<7> { static constexpr int qk = 32, ipb = QI5_1 / VDR_Q5_1, step = VDR_Q5_1;
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return vec_dot_q5_1_q8_1(v, y, kbx, iqs); } };
template<> struct Fmt<6> { static constexpr int qk = 32, ipb = QI5_0 / VDR_Q5_0, step = VDR_Q5_0;
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return vec_dot_q5_0_q8_1(v, y, kbx, iqs); } };
template<> struct Fmt<8> { static constexpr int qk = 32, ipb = QI8_0 / VDR_Q8_0, step = VDR_Q8_0;
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return vec_dot_q8_0_q8_1(v, y, kbx, iqs); } };
template<> struct Fmt<40> { static constexpr int qk = 64, ipb = 4, step = 1;
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return vec_dot_nvfp4_q8_1(v, y, kbx, iqs); } };
template<> struct Fmt<46> { static constexpr int qk = 128, ipb = 16, step = 1;
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return vec_dot_mxfp8_q8_1(v, y, kbx, iqs); } };

// NVFP4 experts end in a 16-byte tail {s_gate, s_up, s_down, 0}: the FP32 scale of each matrix, on its output.
constexpr size_t kNvfp4Tail = 16;
__device__ __forceinline__ const float* nvfp4_tail(const void* blob, const NativeExpertLayout& L) {
    return (const float*) ((const uint8_t*) blob + L.bytes - kNvfp4Tail);
}
// The output scale of an expert's matrix m (0 gate, 1 up, 2 down): NVFP4's tail, 1 for the other formats.  The
// decode-once kernels apply it as the per-entry ones do, one multiply of each finished dot, so the bits match.
template<int T>
__device__ __forceinline__ float expert_out_scale(unsigned long long blob, const NativeExpertLayout& L, int m) {
    if constexpr (T == 40) return as_global_f32(blob, L.bytes - kNvfp4Tail)[m];
    else return 1.0f;
}
template<int T, int NC>
__device__ __forceinline__ void tail_scale(float (&s)[NC], float sc) {
    if constexpr (T == 40) {
#pragma unroll
        for (int c = 0; c < NC; ++c) s[c] *= sc;
    }
}

// The formats of each role, one list each so a type cannot be in one switch and missing from another.  Every
// entry is a kernel template for each HIP architecture of the build, hence two lists rather than one.
#define GU_FMTS(X) X(41) X(2) X(3) X(34) X(35) X(143) X(43) X(16) X(17) X(18) X(19) X(20) X(21) X(22) X(23) X(29) X(42) X(10) X(11) X(12) X(13) X(14) X(7) X(6) X(8) X(39) X(40) X(46)
#define D_FMTS(X) X(41) X(2) X(3) X(34) X(35) X(143) X(43) X(10) X(11) X(12) X(13) X(14) X(16) X(17) X(18) X(19) X(20) X(21) X(22) X(23) X(29) X(42) X(7) X(6) X(8) X(39) X(40) X(46)
#define MMVQ_FMTS(X) X(41) X(2) X(3) X(34) X(35) X(143) X(43) X(14) X(16) X(17) X(18) X(19) X(20) X(21) X(22) X(23) X(29) X(42) X(10) X(11) X(12) X(13) X(7) X(6) X(8) X(39) X(40) X(46)

// This repository targets AMD GFX900 only: one native Wave64 is the execution unit.
constexpr int kIqWave = 64;
using iq_mask_t = unsigned long long;
constexpr iq_mask_t kIqMask = 0xffffffffffffffffull;
constexpr int kIqRowsPerBlock = 128 / kIqWave;
constexpr int kIqDownRows = 256 / kIqWave;

__device__ __forceinline__ iq_mask_t iq_subwave_mask(int width) {
    if (width == kIqWave) return kIqMask;
    const int lane = threadIdx.x % kIqWave;
    return ((iq_mask_t(1) << width) - 1) << (lane & ~(width - 1));
}

template<int WIDTH>
__device__ __forceinline__ float iq_wave_sum(float v) {
    const iq_mask_t mask = iq_subwave_mask(WIDTH);
#pragma unroll
    for (int o = WIDTH / 2; o > 0; o >>= 1) v += __shfl_xor_sync(mask, v, o, WIDTH);
    return v;
}

__device__ __forceinline__ float warp_sum(float v) { return iq_wave_sum<kIqWave>(v); }

// One row against one q8_1 activation, the whole warp: call k = (block, part) is lane-strided.
template<int TY>
__device__ __forceinline__ float row_dot(const uint8_t* row, const block_q8_1* x, int nb, int lane) {
    using F = Fmt<TY>;
    float s = 0.0f;
    for (int k = lane; k < nb * F::ipb; k += kIqWave) {
        const int kbx = k / F::ipb, iqs = F::step * (k % F::ipb);
        s += F::dot(row, x + kbx * (F::qk / 32), kbx, iqs);
    }
    return warp_sum(s);
}

template<int TY>
__global__ void __launch_bounds__(128) mmvq_kernel(const uint8_t* __restrict__ w, size_t row_bytes,
                                                   const block_q8_1* __restrict__ x, float* __restrict__ y, int n_in,
                                                   int n_out, int ncols) {
    pdl_wait();
    const int row = blockIdx.x * kIqRowsPerBlock + threadIdx.y;
    if (row >= n_out) return;
    const int lane = threadIdx.x;
    const int nb = n_in / Fmt<TY>::qk;
    const uint8_t* wr = w + (size_t) row * row_bytes;
    for (int c = 0; c < ncols; ++c) {
        const float s = row_dot<TY>(wr, x + (size_t) c * (n_in / 32), nb, lane);
        if (lane == 0) y[(size_t) c * n_out + row] = s;
    }
}

}  // namespace
}  // namespace basalt::kernels
