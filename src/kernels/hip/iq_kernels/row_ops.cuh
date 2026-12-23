#pragma once

#include "basalt/kernels/dp4a.hpp"
#include "basalt/kernels/packed_byte.hpp"
// Internal IQ device module. Include through iq_kernels.cu to preserve dependencies and order.
namespace basalt::kernels {
namespace {
// ---------------------------------------------------------------- decode once, apply to every column
// The kernels above call Fmt<TY>::dot once per (call, column): each column re-reads the weight words and redoes
// the grid lookups and sign unpacking.  Here each dot is split, as native_mmvq.cu's multi-column traits are, into
// `load` (everything that depends only on the weight: the signed grid words, the integer scales, the fp16 block
// scale as a float) and `apply` (the activation loads, the dp4a chain in the same order, the same integer scale
// step and the same float expression).  `apply(load(...))` does the dot's integer and float operations in the same
// order on the same values, so a column of the kernels below is BITWISE equal to the same column of mmvq_kernel /
// native_gu_kernel / native_down_kernel (iq_multi_parity checks it).
template<int TY> struct Split;
// Formats with a Split below take the decode-once kernels; the others the
// per-entry ones, which call Fmt<TY>::dot per column (the launchers test kSplit at compile time, so the multi kernels
// are never instantiated for a type without a Split).
template<int TY> inline constexpr bool kSplit = false;
template<int TY> inline constexpr bool kStageIqGrid = (TY == 16 || TY == 17 || TY == 18 || TY == 19 || TY == 22 || TY == 29);

template<> inline constexpr bool kSplit<16> = true;
template<> struct Split<16> {   // IQ2_XXS
    struct W { int g[8]; int ls; float dw; };
    template<bool STAGE_GRID = false>
    __device__ static W load(const void* __restrict__ vbq, int kbx, int iqs, const uint32_t* __restrict__ s_grid = nullptr) {
        const block_iq2_xxs* bq2 = (const block_iq2_xxs*) vbq + kbx;
        const int q2 = get_int_b2(bq2->qs, iqs);
            const uint32_t aux32 = get_int_b2(bq2->qs, iqs + 1);
        const uint2* grid_lut;
        if constexpr (STAGE_GRID) grid_lut = (const uint2*) s_grid;
        else grid_lut = (const uint2*) iq2xxs_grid;
        W r;
#pragma unroll
        for (int k0 = 0; k0 < 8; k0 += 2) {
            const uint2 grid_pos = grid_lut[packed_byte(q2, k0 / 2)];
            const uint32_t signs = unpack_ksigns(aux32 >> (7 * k0 / 2));
            const int signs0 = packed_byte_ne4(signs & 0x08040201, 0);
            r.g[k0 + 0] = packed_byte_sub4(grid_pos.x ^ signs0, signs0);
            const int signs1 = packed_byte_ne4(signs & 0x80402010, 0);
            r.g[k0 + 1] = packed_byte_sub4(grid_pos.y ^ signs1, signs1);
        }
        r.ls = aux32 >> 27 | 1;
        r.dw = __half2float(bq2->d);
        return r;
    }
    __device__ static float apply(const W& r, const block_q8_1* __restrict__ bq8_1, int iqs) {
        int sumi = 0;
#pragma unroll
        for (int j = 0; j < 8; ++j) sumi = DP4A(r.g[j], get_int_b4(bq8_1[iqs / 2].qs, j), sumi);
        sumi = sumi * r.ls / 8;
        const float d = r.dw * __low2float(bq8_1[iqs / 2].ds);
        return d * sumi;
    }
};
// IQ2_XS and IQ2_S share the apply: two half sums, two 4-bit scales
struct SplitLs2 {
    struct W { int g[8]; int ls0, ls1; float dw; };
    __device__ static float apply(const W& r, const block_q8_1* __restrict__ bq8_1, int iqs) {
        int sumi0 = 0, sumi1 = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) sumi0 = DP4A(r.g[j], get_int_b4(bq8_1[iqs / 2].qs, j), sumi0);
#pragma unroll
        for (int j = 4; j < 8; ++j) sumi1 = DP4A(r.g[j], get_int_b4(bq8_1[iqs / 2].qs, j), sumi1);
        const int sumi = (sumi0 * r.ls0 + sumi1 * r.ls1 + (sumi0 + sumi1) / 2) / 4;
        const float d = r.dw * __low2float(bq8_1[iqs / 2].ds);
        return d * sumi;
    }
};
template<> inline constexpr bool kSplit<17> = true;
template<> struct Split<17> : SplitLs2 {   // IQ2_XS
    template<bool STAGE_GRID = false>
    __device__ static W load(const void* __restrict__ vbq, int kbx, int iqs, const uint32_t* __restrict__ s_grid = nullptr) {
        const block_iq2_xs* bq2 = (const block_iq2_xs*) vbq + kbx;
        const int2 q2_packed = make_int2(get_int_b2(bq2->qs, iqs + 0), get_int_b2(bq2->qs, iqs + 1));
        const uint16_t* q2 = (const uint16_t*) &q2_packed;
        const uint2* grid_lut;
        if constexpr (STAGE_GRID) grid_lut = (const uint2*) s_grid;
        else grid_lut = (const uint2*) iq2xs_grid;
        W r;
        r.ls0 = bq2->scales[iqs / 2] & 0x0F;
        r.ls1 = bq2->scales[iqs / 2] >> 4;
#pragma unroll
        for (int l0 = 0; l0 < 8; l0 += 2) {
            const uint2 grid_pos = grid_lut[q2[l0 / 2] & 0x1FF];
            const uint32_t signs = unpack_ksigns(q2[l0 / 2] >> 9);
            const int signs0 = packed_byte_ne4(signs & 0x08040201, 0);
            r.g[l0 + 0] = packed_byte_sub4(grid_pos.x ^ signs0, signs0);
            const int signs1 = packed_byte_ne4(signs & 0x80402010, 0);
            r.g[l0 + 1] = packed_byte_sub4(grid_pos.y ^ signs1, signs1);
        }
        r.dw = __half2float(bq2->d);
        return r;
    }
};
template<> inline constexpr bool kSplit<22> = true;
template<> struct Split<22> : SplitLs2 {   // IQ2_S
    template<bool STAGE_GRID = false>
    __device__ static W load(const void* __restrict__ vbq, int kbx, int iqs, const uint32_t* __restrict__ s_grid = nullptr) {
        const block_iq2_s* bq2 = (const block_iq2_s*) vbq + kbx;
        const int qs_packed = get_int_b2(bq2->qs, iqs / 2);
        const int qh = bq2->qh[iqs / 2];
        const int signs_packed_32 = get_int_b2(bq2->qs, QK_K / 32 + iqs / 2);
        const uint64_t* grid_lut;
        if constexpr (STAGE_GRID) grid_lut = (const uint64_t*) s_grid;
        else grid_lut = iq2s_grid;
        W r;
        r.ls0 = bq2->scales[iqs / 2] & 0x0F;
        r.ls1 = bq2->scales[iqs / 2] >> 4;
#pragma unroll
        for (int l0 = 0; l0 < 8; l0 += 2) {
            const int* grid_pos = (const int*) (grid_lut + (packed_byte(qs_packed, l0 / 2) | ((qh << (8 - l0)) & 0x300)));
            const uint32_t sgn = packed_byte(signs_packed_32, l0 / 2);
            const int signs0 = packed_byte_ne4(((sgn & 0x03) << 7) | ((sgn & 0x0C) << 21), 0x00000000);
            const int signs1 = packed_byte_ne4(((sgn & 0x30) << 3) | ((sgn & 0xC0) << 17), 0x00000000);
            r.g[l0 + 0] = packed_byte_sub4(grid_pos[0] ^ signs0, signs0);
            r.g[l0 + 1] = packed_byte_sub4(grid_pos[1] ^ signs1, signs1);
        }
        r.dw = __half2float(bq2->d);
        return r;
    }
};
template<> inline constexpr bool kSplit<18> = true;
template<> struct Split<18> {   // IQ3_XXS
    struct W { int g[8]; int ls; float dw; };
    template<bool STAGE_GRID = false>
    __device__ static W load(const void* __restrict__ vbq, int kbx, int iqs, const uint32_t* __restrict__ s_grid = nullptr) {
        const block_iq3_xxs* bq3 = (const block_iq3_xxs*) vbq + kbx;
        const int2 q3_packed = make_int2(get_int_b2(bq3->qs, iqs), get_int_b2(bq3->qs, iqs + 1));
        const uint32_t aux32 = get_int_b2(bq3->qs, QK_K / 16 + iqs / 2);
        const uint32_t* grid_lut;
        if constexpr (STAGE_GRID) grid_lut = s_grid;
        else grid_lut = iq3xxs_grid;
        W r;
#pragma unroll
        for (int l0 = 0; l0 < 8; l0 += 2) {
            const int2 grid_pos = make_int2(grid_lut[packed_byte(q3_packed, l0 + 0)], grid_lut[packed_byte(q3_packed, l0 + 1)]);
            const uint32_t signs = unpack_ksigns(aux32 >> (7 * l0 / 2));
            const int signs0 = packed_byte_ne4(signs & 0x08040201, 0);
            r.g[l0 + 0] = packed_byte_sub4(grid_pos.x ^ signs0, signs0);
            const int signs1 = packed_byte_ne4(signs & 0x80402010, 0);
            r.g[l0 + 1] = packed_byte_sub4(grid_pos.y ^ signs1, signs1);
        }
        r.ls = aux32 >> 28;
        r.dw = __half2float(bq3->d);
        return r;
    }
    __device__ static float apply(const W& r, const block_q8_1* __restrict__ bq8_1, int iqs) {
        int sumi = 0;
#pragma unroll
        for (int j = 0; j < 8; ++j) sumi = DP4A(r.g[j], get_int_b4(bq8_1[iqs / 2].qs, j), sumi);
        sumi = (r.ls * sumi + sumi / 2) / 2;
        const float d = r.dw * __low2float(bq8_1[iqs / 2].ds);
        return d * sumi;
    }
};
template<> inline constexpr bool kSplit<21> = true;
template<> struct Split<21> {   // IQ3_S
    struct W { int g[8]; int ls; float dw; };
    template<bool STAGE_GRID = false>
    __device__ static W load(const void* __restrict__ vbq, int kbx, int iqs, const uint32_t* __restrict__ = nullptr) {
        const block_iq3_s* bq3 = (const block_iq3_s*) vbq + kbx;
        const int2 qs_packed = make_int2(get_int_b2(bq3->qs, iqs + 0), get_int_b2(bq3->qs, iqs + 1));
        const int qh = bq3->qh[iqs / 2];
        const int signs_packed_32 = get_int_b2(bq3->signs, iqs / 2);
        W r;
#pragma unroll
        for (int l0 = 0; l0 < 8; l0 += 2) {
            const int2 grid_pos = make_int2(iq3s_grid[packed_byte(qs_packed, l0 + 0) | ((qh << (8 - l0)) & 0x100)],
                                            iq3s_grid[packed_byte(qs_packed, l0 + 1) | ((qh << (7 - l0)) & 0x100)]);
            const uint32_t sgn = packed_byte(signs_packed_32, l0 / 2);
            const int signs0 = packed_byte_ne4(((sgn & 0x03) << 7) | ((sgn & 0x0C) << 21), 0x00000000);
            const int signs1 = packed_byte_ne4(((sgn & 0x30) << 3) | ((sgn & 0xC0) << 17), 0x00000000);
            r.g[l0 + 0] = packed_byte_sub4(grid_pos.x ^ signs0, signs0);
            r.g[l0 + 1] = packed_byte_sub4(grid_pos.y ^ signs1, signs1);
        }
        r.ls = 1 + 2 * ((bq3->scales[iqs / 4] >> ((iqs << 1) & 0x04)) & 0x0F);
        r.dw = __half2float(bq3->d);
        return r;
    }
    __device__ static float apply(const W& r, const block_q8_1* __restrict__ bq8_1, int iqs) {
        int sumi = 0;
#pragma unroll
        for (int j = 0; j < 8; ++j) sumi = DP4A(r.g[j], get_int_b4(bq8_1[iqs / 2].qs, j), sumi);
        sumi *= r.ls;
        const float d = r.dw * __low2float(bq8_1[iqs / 2].ds);
        return d * sumi;
    }
};
template<> inline constexpr bool kSplit<29> = true;
template<> struct Split<29> {   // IQ1_M
    struct W { int g[8]; float delta[4]; int sc0, sc1; float dw; };
    template<bool STAGE_GRID = false>
    __device__ static W load(const void* __restrict__ vbq, int kbx, int iqs, const uint32_t* __restrict__ s_grid = nullptr) {
        const block_iq1_m* bq1 = (const block_iq1_m*) vbq + kbx;
        const int qs_packed = get_int_b4(bq1->qs, iqs);
        const uint32_t* grid_lut;
        if constexpr (STAGE_GRID) grid_lut = s_grid;
        else grid_lut = iq1s_grid_gpu;
        W r;
#pragma unroll
        for (int l0 = 0; l0 < 8; l0 += 2) {
            const int qhl = bq1->qh[2 * iqs + l0 / 4] >> (4 * ((l0 / 2) % 2));
            const int grid = grid_lut[packed_byte(qs_packed, l0 / 2) | ((qhl & 0x07) << 8)];
            r.g[l0 + 0] = (grid >> 0) & 0x0F0F0F0F;
            r.g[l0 + 1] = (grid >> 4) & 0x0F0F0F0F;
            r.delta[l0 / 2] = -1.0f + IQ1M_DELTA - (qhl & 0x08) * (2.0f * IQ1M_DELTA / 0x08);
        }
        const uint16_t* sc = (const uint16_t*) bq1->scales;
        iq1m_scale_t scale;
        scale.u16 = (sc[0] >> 12) | ((sc[1] >> 8) & 0x00F0) | ((sc[2] >> 4) & 0x0F00) | (sc[3] & 0xF000);
        r.dw = __half2float(scale.f16);
        const int tmp = sc[iqs / 2] >> (6 * (iqs % 2));
        r.sc0 = 2 * ((tmp >> 0) & 0x07) + 1;
        r.sc1 = 2 * ((tmp >> 3) & 0x07) + 1;
        return r;
    }
    __device__ static float apply(const W& r, const block_q8_1* __restrict__ bq8_1, int iqs) {
        int sumi[2] = {0, 0};
        float sumf[2] = {0.0f, 0.0f};
#pragma unroll
        for (int l0 = 0; l0 < 8; l0 += 2) {
            const int u0 = get_int_b4(bq8_1[iqs].qs, l0 + 0);
            const int u1 = get_int_b4(bq8_1[iqs].qs, l0 + 1);
            sumi[l0 / 4] = DP4A(r.g[l0 + 0], u0, sumi[l0 / 4]);
            sumi[l0 / 4] = DP4A(r.g[l0 + 1], u1, sumi[l0 / 4]);
            int sumy = 0;
            sumy = DP4A(u0, 0x01010101, sumy);
            sumy = DP4A(u1, 0x01010101, sumy);
            sumf[l0 / 4] += r.delta[l0 / 2] * sumy;
        }
        const float d = r.dw * __low2float(bq8_1[iqs].ds);
        return d * ((sumi[0] + sumf[0]) * r.sc0 + (sumi[1] + sumf[1]) * r.sc1);
    }
};
template<> inline constexpr bool kSplit<19> = true;
template<> struct Split<19> {   // IQ1_S
    struct W { int g[8]; float delta; int ls; float dw; };
    template<bool STAGE_GRID = false>
    __device__ static W load(const void* __restrict__ vbq, int kbx, int iqs, const uint32_t* __restrict__ s_grid = nullptr) {
        const block_iq1_s* bq1 = (const block_iq1_s*) vbq + kbx;
        const int qs_packed = get_int_b2(bq1->qs, iqs);
        const uint8_t* qs = (const uint8_t*) &qs_packed;
        const int qh = bq1->qh[iqs];
        const uint32_t* grid_lut;
        if constexpr (STAGE_GRID) grid_lut = s_grid;
        else grid_lut = iq1s_grid_gpu;
        W r;
#pragma unroll
        for (int l0 = 0; l0 < 8; l0 += 2) {
            const int grid = grid_lut[qs[l0 / 2] | (((qh >> 3 * (l0 / 2)) & 0x07) << 8)];
            r.g[l0 + 0] = (grid >> 0) & 0x0F0F0F0F;
            r.g[l0 + 1] = (grid >> 4) & 0x0F0F0F0F;
        }
        r.ls = ((qh >> 11) & 0x0E) + 1;
        r.delta = -1.0f + IQ1S_DELTA - (qh & 0x8000) * (2.0f * IQ1S_DELTA / 0x8000);
        r.dw = __half2float(bq1->d);
        return r;
    }
    __device__ static float apply(const W& r, const block_q8_1* __restrict__ bq8_1, int iqs) {
        int sumi = 0, sumy = 0;
#pragma unroll
        for (int l0 = 0; l0 < 8; l0 += 2) {
            const int u0 = get_int_b4(bq8_1[iqs].qs, l0 + 0);
            const int u1 = get_int_b4(bq8_1[iqs].qs, l0 + 1);
            sumi = DP4A(r.g[l0 + 0], u0, sumi);
            sumi = DP4A(r.g[l0 + 1], u1, sumi);
            sumy = DP4A(u0, 0x01010101, sumy);
            sumy = DP4A(u1, 0x01010101, sumy);
        }
        const float d1q = r.dw * r.ls;
        return d1q * __low2float(bq8_1[iqs].ds) * ((float) sumi + r.delta * (float) sumy);
    }
};
template<> inline constexpr bool kSplit<20> = true;
template<> struct Split<20> {   // IQ4_NL
    struct W { int2 v[2]; float dw; };
    template<bool STAGE_GRID = false>
    __device__ static W load(const void* __restrict__ vbq, int kbx, int iqs, const uint32_t* __restrict__ = nullptr) {
        const block_iq4_nl* bq4 = (const block_iq4_nl*) vbq + kbx;
        W r;
#pragma unroll
        for (int l = 0; l < 2; ++l) r.v[l] = get_int_from_table_16(get_int_b2(bq4->qs, iqs + l), kvalues_iq4nl);
        r.dw = __half2float(bq4->d);
        return r;
    }
    __device__ static float apply(const W& r, const block_q8_1* __restrict__ bq8_1, int iqs) {
        const int* q8 = (const int*) bq8_1->qs + iqs;
        int sumi = 0;
#pragma unroll
        for (int l = 0; l < 2; ++l) {
            sumi = DP4A(r.v[l].x, q8[l + 0], sumi);
            sumi = DP4A(r.v[l].y, q8[l + 4], sumi);
        }
        const float d = r.dw * __low2float(bq8_1->ds);
        return d * sumi;
    }
};
template<> inline constexpr bool kSplit<39> = true;
template<> struct Split<39> {   // MXFP4
    struct W { int2 v[2]; float dw; };
    template<bool STAGE_GRID = false>
    __device__ static W load(const void* __restrict__ vbq, int kbx, int iqs, const uint32_t* __restrict__ = nullptr) {
        const block_mxfp4* bq4 = (const block_mxfp4*) vbq + kbx;
        W r;
#pragma unroll
        for (int l = 0; l < 2; ++l) r.v[l] = get_int_from_table_16(get_int_b1(bq4->qs, iqs + l), kvalues_mxfp4);
        r.dw = mxfp4_scale(bq4->e);
        return r;
    }
    __device__ static float apply(const W& r, const block_q8_1* __restrict__ bq8_1, int iqs) {
        const int* q8 = (const int*) bq8_1->qs + iqs;
        int sumi = 0;
#pragma unroll
        for (int l = 0; l < 2; ++l) {
            sumi = DP4A(r.v[l].x, q8[l + 0], sumi);
            sumi = DP4A(r.v[l].y, q8[l + 4], sumi);
        }
        const float d = r.dw * __low2float(bq8_1->ds);
        return d * sumi;
    }
};
template<> inline constexpr bool kSplit<23> = true;
template<> struct Split<23> {   // IQ4_XS
    struct W { int2 v[4]; int ls; float dw; };
    template<bool STAGE_GRID = false>
    __device__ static W load(const void* __restrict__ vbq, int kbx, int iqs, const uint32_t* __restrict__ = nullptr) {
        const block_iq4_xs* bq4 = (const block_iq4_xs*) vbq + kbx;
        W r;
#pragma unroll
        for (int j = 0; j < 4; ++j) r.v[j] = get_int_from_table_16(get_int_b4(bq4->qs, iqs + j), kvalues_iq4nl);
        r.ls = ((bq4->scales_l[iqs / 8] >> (iqs & 0x04)) & 0x0F) | (((bq4->scales_h >> (iqs / 2)) & 0x03) << 4);
        r.dw = __half2float(bq4->d);
        return r;
    }
    __device__ static float apply(const W& r, const block_q8_1* __restrict__ bq8_1, int iqs) {
        int sumi = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int u0 = get_int_b4(bq8_1[iqs / 4].qs, j + 0);
            const int u1 = get_int_b4(bq8_1[iqs / 4].qs, j + 4);
            sumi = DP4A(r.v[j].x, u0, sumi);
            sumi = DP4A(r.v[j].y, u1, sumi);
        }
        sumi *= r.ls - 32;
        const float d = r.dw * __low2float(bq8_1[iqs / 4].ds);
        return d * sumi;
    }
};
template<> inline constexpr bool kSplit<42> = true;
template<> struct Split<42> {   // Q2_0
    struct W { int qx[4], qy[4]; float d2; };
    template<bool STAGE_GRID = false>
    __device__ static W load(const void* __restrict__ vbq, int kbx, int iqs, const uint32_t* __restrict__ = nullptr) {
        const block_q2_0* bq2_0 = (const block_q2_0*) vbq + kbx;
        W r;
        r.d2 = bq2_0->d;
        const int16_t* qs = (const int16_t*) bq2_0->qs + iqs * 4;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int q = qs[j];
            const int qe = packed_byte_permute(0x020100FF, 0x020100FF, q >> 0);
            const int qo = packed_byte_permute(0x020100FF, 0x020100FF, q >> 2);
            r.qx[j] = packed_byte_permute(qe, qo, 0x5140);
            r.qy[j] = packed_byte_permute(qe, qo, 0x7362);
        }
        return r;
    }
    __device__ static float apply(const W& r, const block_q8_1* __restrict__ bq8_1, int iqs) {
        const block_q8_1* bq8_1_chunk = bq8_1 + iqs;
        int sumi = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int u = get_int_b4(bq8_1_chunk->qs, j * 2 + 0);
            const int v = get_int_b4(bq8_1_chunk->qs, j * 2 + 1);
            sumi = DP4A(u, r.qx[j], sumi);
            sumi = DP4A(v, r.qy[j], sumi);
        }
        const float d8 = __low2float(bq8_1_chunk->ds);
        return r.d2 * d8 * sumi;
    }
};

// The UD-Q4_K_XL expert formats.  `load` reads the weight side of vec_dot_*_q8_1 (the quantized words, the unpacked
// scales and mins, the half2 block scales); `apply` takes the activation words and runs the same *_impl_vmmq /
// float expression on them, so each column is bitwise the per-entry dot's.
template<> inline constexpr bool kSplit<12> = true;
template<> struct Split<12> {   // Q4_K
    struct W { int v[2]; uint16_t aux[2]; half2 dm; };
    template<bool STAGE_GRID = false>
    __device__ static W load(const void* __restrict__ vbq, int kbx, int iqs, const uint32_t* __restrict__ = nullptr) {
        const block_q4_K* bq4_K = (const block_q4_K*) vbq + kbx;
        W r;
        const int bq8_offset = QR4_K * ((iqs / 2) / (QI8_1 / 2));
        const int* q4 = (const int*) (bq4_K->qs + 16 * bq8_offset + 4 * ((iqs / 2) % 4));
        r.v[0] = q4[0];
        r.v[1] = q4[4];
        k_scale_min(bq4_K->scales, bq8_offset, r.aux);
        r.dm = bq4_K->dm;
        return r;
    }
    __device__ static float apply(const W& r, const block_q8_1* __restrict__ bq8_1, int iqs) {
        int u[2 * QR4_K];
        float d8[QR4_K];
        const int bq8_offset = QR4_K * ((iqs / 2) / (QI8_1 / 2));
#pragma unroll
        for (int i = 0; i < QR4_K; ++i) {
            const block_q8_1* bq8i = bq8_1 + bq8_offset + i;
            d8[i] = __low2float(bq8i->ds);
            const int* q8 = (const int*) bq8i->qs + ((iqs / 2) % 4);
            u[2 * i + 0] = q8[0];
            u[2 * i + 1] = q8[4];
        }
        return vec_dot_q4_K_q8_1_impl_vmmq(r.v, u, pack_scale_min(r.aux), r.dm, d8);
    }
};
template<> inline constexpr bool kSplit<13> = true;
template<> struct Split<13> {   // Q5_K
    struct W { int vl[2]; int vh[2]; uint16_t aux[2]; half2 dm; };
    template<bool STAGE_GRID = false>
    __device__ static W load(const void* __restrict__ vbq, int kbx, int iqs, const uint32_t* __restrict__ = nullptr) {
        const block_q5_K* bq5_K = (const block_q5_K*) vbq + kbx;
        W r;
        const int bq8_offset = QR5_K * ((iqs / 2) / (QI8_1 / 2));
        const int* ql = (const int*) (bq5_K->qs + 16 * bq8_offset + 4 * ((iqs / 2) % 4));
        const int* qh = (const int*) (bq5_K->qh + 4 * ((iqs / 2) % 4));
        r.vl[0] = ql[0];
        r.vl[1] = ql[4];
        r.vh[0] = qh[0] >> bq8_offset;
        r.vh[1] = qh[4] >> bq8_offset;
        k_scale_min(bq5_K->scales, bq8_offset, r.aux);
        r.dm = bq5_K->dm;
        return r;
    }
    __device__ static float apply(const W& r, const block_q8_1* __restrict__ bq8_1, int iqs) {
        int u[2 * QR5_K];
        float d8[QR5_K];
        const int bq8_offset = QR5_K * ((iqs / 2) / (QI8_1 / 2));
#pragma unroll
        for (int i = 0; i < QR5_K; ++i) {
            const block_q8_1* bq8i = bq8_1 + bq8_offset + i;
            d8[i] = __low2float(bq8i->ds);
            const int* q8 = (const int*) bq8i->qs + ((iqs / 2) % 4);
            u[2 * i + 0] = q8[0];
            u[2 * i + 1] = q8[4];
        }
        return vec_dot_q5_K_q8_1_impl_vmmq(r.vl, r.vh, u, pack_scale_min(r.aux), r.dm, d8);
    }
};
template<> inline constexpr bool kSplit<10> = true;
template<> struct Split<10> {   // Q2_K: q2_K_dot on the weight word and scales loaded apart
    struct W { int v; uint8_t sc[QR2_K]; half2 dm; };
    template<bool STAGE_GRID = false>
    __device__ static W load(const void* __restrict__ vbq, int kbx, int iqs, const uint32_t* __restrict__ = nullptr) {
        const block_q2_K* bq2_K = (const block_q2_K*) vbq + kbx;
        W r;
        q2_K_scales(bq2_K, iqs, r.sc);
        r.v = get_int_b4(bq2_K->qs, iqs);
        r.dm = bq2_K->dm;
        return r;
    }
    __device__ static float apply(const W& r, const block_q8_1* __restrict__ bq8_1, int iqs) {
        int u[QR2_K];
        float d8[QR2_K];
        kq23_act<QR2_K>(bq8_1, QR2_K * (iqs / QI8_1), iqs, u, d8);
        return q2_K_dot(r.v, u, r.sc, r.dm, d8);
    }
};
template<> inline constexpr bool kSplit<11> = true;
template<> struct Split<11> {   // Q3_K: q3_K_dot on the weight words and scales loaded apart
    struct W { int vl, vh; int sc[QR3_K]; float d; };
    template<bool STAGE_GRID = false>
    __device__ static W load(const void* __restrict__ vbq, int kbx, int iqs, const uint32_t* __restrict__ = nullptr) {
        const block_q3_K* bq3_K = (const block_q3_K*) vbq + kbx;
        W r;
        q3_K_scales(bq3_K, iqs, r.sc);
        r.vl = get_int_b2(bq3_K->qs, iqs);
        r.vh = ~get_int_b2(bq3_K->hmask, iqs % (QI3_K / 2)) >> (QR3_K * (iqs / (QI3_K / 2)));
        r.d = __half2float(bq3_K->d);
        return r;
    }
    __device__ static float apply(const W& r, const block_q8_1* __restrict__ bq8_1, int iqs) {
        int u[QR3_K];
        float d8[QR3_K];
        kq23_act<QR3_K>(bq8_1, QR3_K * (iqs / (QI3_K / 2)), iqs, u, d8);
        return q3_K_dot(r.vl, r.vh, u, r.sc, r.d, d8);
    }
};
template<> inline constexpr bool kSplit<14> = true;
template<> struct Split<14> {   // Q6_K: vec_dot_q6_K_q8_1 with the weight side loaded apart from the activation side
    struct W { int vl, vh; int sc[QR6_K]; float d; };
    template<bool STAGE_GRID = false>
    __device__ static W load(const void* __restrict__ vbq, int kbx, int iqs, const uint32_t* __restrict__ = nullptr) {
        const block_q6_K* bq6 = (const block_q6_K*) vbq + kbx;
        W r;
        const int scale_offset = (QI6_K / 4) * (iqs / (QI6_K / 2)) + (iqs % (QI6_K / 2)) / (QI6_K / 8);
        const int vh_shift = 2 * ((iqs % (QI6_K / 2)) / (QI6_K / 4));
        r.vl = get_int_b2(bq6->ql, iqs);
        r.vh = get_int_b2(bq6->qh, (QI6_K / 4) * (iqs / (QI6_K / 2)) + iqs % (QI6_K / 4)) >> vh_shift;
        const int8_t* scales = bq6->scales + scale_offset;
#pragma unroll
        for (int i = 0; i < QR6_K; ++i) r.sc[i] = scales[4 * i];
        r.d = __half2float(bq6->d);
        return r;
    }
    __device__ static float apply(const W& r, const block_q8_1* __restrict__ bq8_1, int iqs) {
        const int bq8_offset = 2 * QR6_K * (iqs / (QI6_K / 2)) + (iqs % (QI6_K / 2)) / (QI6_K / 4);
        float sumf = 0.0f;
#pragma unroll
        for (int i = 0; i < QR6_K; ++i) {
            const int u = get_int_b4(bq8_1[bq8_offset + 2 * i].qs, iqs % QI8_1);
            const float d8 = __low2float(bq8_1[bq8_offset + 2 * i].ds);
            const int vil = (r.vl >> (4 * i)) & 0x0F0F0F0F;
            const int vih = ((r.vh >> (4 * i)) << 4) & 0x30303030;
            const int vi = packed_s8_sub_sat4((vil | vih), 0x20202020);
            sumf += d8 * (DP4A(vi, u, 0) * r.sc[i]);
        }
        return r.d * sumf;
    }
};
template<> inline constexpr bool kSplit<7> = true;
template<> struct Split<7> {   // Q5_1
    struct W { int lo[VDR_Q5_1], hi[VDR_Q5_1]; float2 dm; };
    template<bool STAGE_GRID = false>
    __device__ static W load(const void* __restrict__ vbq, int kbx, int iqs, const uint32_t* __restrict__ = nullptr) {
        const block_q5_1* bq5_1 = (const block_q5_1*) vbq + kbx;
        W r;
#pragma unroll
        for (int i = 0; i < VDR_Q5_1; ++i) {
            const int vl = get_int_b4(bq5_1->qs, iqs + i);
            const int vh = get_int_b4(bq5_1->qh, 0) >> (4 * (iqs + i));
            int vi0 = (vl >> 0) & 0x0F0F0F0F;
            vi0 |= (vh << 4) & 0x00000010;
            vi0 |= (vh << 11) & 0x00001000;
            vi0 |= (vh << 18) & 0x00100000;
            vi0 |= (vh << 25) & 0x10000000;
            int vi1 = (vl >> 4) & 0x0F0F0F0F;
            vi1 |= (vh >> 12) & 0x00000010;
            vi1 |= (vh >> 5) & 0x00001000;
            vi1 |= (vh << 2) & 0x00100000;
            vi1 |= (vh << 9) & 0x10000000;
            r.lo[i] = vi0;
            r.hi[i] = vi1;
        }
        r.dm = __half22float2(bq5_1->dm);
        return r;
    }
    __device__ static float apply(const W& r, const block_q8_1* __restrict__ bq8_1, int iqs) {
        int sumi = 0, sumu = 0;
#pragma unroll
        for (int i = 0; i < VDR_Q5_1; ++i) {
            const int u0 = get_int_b4(bq8_1->qs, iqs + i), u1 = get_int_b4(bq8_1->qs, iqs + i + QI5_1);
            sumi = DP4A(r.lo[i], u0, sumi);
            sumi = DP4A(r.hi[i], u1, sumi);
            sumu = DP4A(0x01010101, u1, DP4A(0x01010101, u0, sumu));
        }
        const float d8 = __low2float(bq8_1->ds);
        return fmaf((float) sumi, r.dm.x * d8, (float) sumu * (r.dm.y * d8));
    }
};
template<> inline constexpr bool kSplit<6> = true;
template<> struct Split<6> {   // Q5_0: vec_dot_q5_0_q8_1 with the 5-bit codes unpacked apart from the activation side
    struct W { int lo[VDR_Q5_0], hi[VDR_Q5_0]; float d; };
    template<bool STAGE_GRID = false>
    __device__ static W load(const void* __restrict__ vbq, int kbx, int iqs, const uint32_t* __restrict__ = nullptr) {
        const block_q5_0* bq5_0 = (const block_q5_0*) vbq + kbx;
        W r;
#pragma unroll
        for (int i = 0; i < VDR_Q5_0; ++i) {
            const int vl = get_int_b2(bq5_0->qs, iqs + i);
            const int vh = get_int_b2(bq5_0->qh, 0) >> (4 * (iqs + i));
            int vi0 = (vl >> 0) & 0x0F0F0F0F;
            vi0 |= (vh << 4) & 0x00000010;
            vi0 |= (vh << 11) & 0x00001000;
            vi0 |= (vh << 18) & 0x00100000;
            vi0 |= (vh << 25) & 0x10000000;
            int vi1 = (vl >> 4) & 0x0F0F0F0F;
            vi1 |= (vh >> 12) & 0x00000010;
            vi1 |= (vh >> 5) & 0x00001000;
            vi1 |= (vh << 2) & 0x00100000;
            vi1 |= (vh << 9) & 0x10000000;
            r.lo[i] = vi0;
            r.hi[i] = vi1;
        }
        r.d = __half2float(bq5_0->d);
        return r;
    }
    __device__ static float apply(const W& r, const block_q8_1* __restrict__ bq8_1, int iqs) {
        int sumi = 0;
#pragma unroll
        for (int i = 0; i < VDR_Q5_0; ++i) {
            const int u0 = get_int_b4(bq8_1->qs, iqs + i), u1 = get_int_b4(bq8_1->qs, iqs + i + QI5_0);
            sumi = DP4A(r.lo[i], u0, sumi);
            sumi = DP4A(r.hi[i], u1, sumi);
        }
        const float d8 = __low2float(bq8_1->ds);
        const float s8 = __high2float(bq8_1->ds);
        return r.d * (sumi * d8 - (16.0f * VDR_Q5_0 / QI5_0) * s8);
    }
};
template<> inline constexpr bool kSplit<8> = true;
template<> struct Split<8> {   // Q8_0
    struct W { int q[VDR_Q8_0]; float d; };
    template<bool STAGE_GRID = false>
    __device__ static W load(const void* __restrict__ vbq, int kbx, int iqs, const uint32_t* __restrict__ = nullptr) {
        const block_q8_0* bq8_0 = (const block_q8_0*) vbq + kbx;
        W r;
        static_assert(VDR_Q8_0 == 2, "expected VDR_Q8_0 == 2");
        uint2 q2;
        __builtin_memcpy(&q2, bq8_0->qs + 4 * iqs, 8);
        r.q[0] = static_cast<int>(q2.x);
        r.q[1] = static_cast<int>(q2.y);
        r.d = __half2float(bq8_0->d);
        return r;
    }
    __device__ static float apply(const W& r, const block_q8_1* __restrict__ bq8_1, int iqs) {
        int sumi = 0;
#pragma unroll
        for (int i = 0; i < VDR_Q8_0; ++i) sumi = DP4A(r.q[i], get_int_b4(bq8_1->qs, iqs + i), sumi);
        const float d8_1 = __low2float(bq8_1->ds);
        return r.d * d8_1 * ((float) sumi);
    }
};

template<> inline constexpr bool kSplit<40> = true;
template<> struct Split<40> {   // NVFP4: vec_dot_nvfp4_q8_1 split; the per-expert FP32 scale is the kernels' (tail_scale)
    struct W { int2 v[2]; float d4; };
    template<bool STAGE_GRID = false>
    __device__ static W load(const void* __restrict__ vbq, int kbx, int iqs, const uint32_t* __restrict__ = nullptr) {
        const block_nvfp4* b = (const block_nvfp4*) vbq + kbx;
        W r;
        uint2 q2;
        __builtin_memcpy(&q2, reinterpret_cast<const uint32_t*>(b->qs) + 2 * iqs, 8);
        const uint32_t d8 = b->d[iqs];
        auto decode_fp4 = [](uint32_t uq) -> int2 {
            const uint32_t lo_idx = uq & 0x07070707u;
            const uint32_t lo_0 = __builtin_amdgcn_perm(0x0C080604u, 0x03020100u, lo_idx);
            const uint32_t lo_1 = __builtin_amdgcn_perm(0xF4F8FAFCu, 0xFDFEFF00u, lo_idx);
            const uint32_t lo_m = __builtin_amdgcn_perm(0u, 0x0000FF00u, (uq >> 3) & 0x01010101u);
            const uint32_t vx = (lo_0 & ~lo_m) | (lo_1 & lo_m);
            const uint32_t uq_hi = uq >> 4;
            const uint32_t hi_idx = uq_hi & 0x07070707u;
            const uint32_t hi_0 = __builtin_amdgcn_perm(0x0C080604u, 0x03020100u, hi_idx);
            const uint32_t hi_1 = __builtin_amdgcn_perm(0xF4F8FAFCu, 0xFDFEFF00u, hi_idx);
            const uint32_t hi_m = __builtin_amdgcn_perm(0u, 0x0000FF00u, (uq_hi >> 3) & 0x01010101u);
            const uint32_t vy = (hi_0 & ~hi_m) | (hi_1 & hi_m);
            return make_int2(static_cast<int>(vx), static_cast<int>(vy));
        };
        r.v[0] = decode_fp4(q2.x);
        r.v[1] = decode_fp4(q2.y);
        r.d4 = nvfp4_scale_dev(d8);
        return r;
    }
    __device__ static float apply(const W& r, const block_q8_1* __restrict__ bq8_1, int iqs) {
        const block_q8_1* y = bq8_1 + (iqs >> 1);
        const int a0 = 4 * (iqs & 1);
        int sumi = 0;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            sumi = DP4A(r.v[i].x, get_int_b4(y->qs, a0 + i), sumi);
            sumi = DP4A(r.v[i].y, get_int_b4(y->qs, a0 + i + 2), sumi);
        }
        return __low2float(y->ds) * r.d4 * (float) sumi;
    }
};

template<> inline constexpr bool kSplit<46> = true;
template<> struct Split<46> {   // MXFP8: decode 8 E4M3 codes to fp32 once; apply matches vec_dot_mxfp8_q8_1 bit-for-bit
    struct W { float2 w[4]; float d; };
    template<bool STAGE_GRID = false>
    __device__ static W load(const void* __restrict__ vbq, int kbx, int iqs, const uint32_t* __restrict__ = nullptr) {
        const block_mxfp8* b = (const block_mxfp8*) vbq + kbx;
        const uint8_t* q = b->qs + 8 * iqs;
        const uint32_t q0 = *(const uint32_t*) (q + 0);
        const uint32_t q1 = *(const uint32_t*) (q + 4);
        W r;
        r.w[0] = __half22float2(__half2(__hip_cvt_fp8x2_to_halfraw2((__hip_fp8x2_storage_t) (q0 & 0xFFFFu), __HIP_E4M3)));
        r.w[1] = __half22float2(__half2(__hip_cvt_fp8x2_to_halfraw2((__hip_fp8x2_storage_t) (q0 >> 16), __HIP_E4M3)));
        r.w[2] = __half22float2(__half2(__hip_cvt_fp8x2_to_halfraw2((__hip_fp8x2_storage_t) (q1 & 0xFFFFu), __HIP_E4M3)));
        r.w[3] = __half22float2(__half2(__hip_cvt_fp8x2_to_halfraw2((__hip_fp8x2_storage_t) (q1 >> 16), __HIP_E4M3)));
        r.d = ue8m0_scale_dev(b->d[iqs >> 2]);
        return r;
    }
    __device__ static float apply(const W& r, const block_q8_1* __restrict__ bq8_1, int iqs) {
        const block_q8_1* y = bq8_1 + (iqs >> 2);
        const int qtr = iqs & 3;
        const int a0 = get_int_b4(y->qs, 2 * qtr + 0);
        const int a1 = get_int_b4(y->qs, 2 * qtr + 1);
        float sumf = 0.0f;
        sumf = fmaf(r.w[0].x, (float) (int8_t) (a0), sumf);
        sumf = fmaf(r.w[0].y, (float) (int8_t) (a0 >> 8), sumf);
        sumf = fmaf(r.w[1].x, (float) (int8_t) (a0 >> 16), sumf);
        sumf = fmaf(r.w[1].y, (float) (int8_t) (a0 >> 24), sumf);
        sumf = fmaf(r.w[2].x, (float) (int8_t) (a1), sumf);
        sumf = fmaf(r.w[2].y, (float) (int8_t) (a1 >> 8), sumf);
        sumf = fmaf(r.w[3].x, (float) (int8_t) (a1 >> 16), sumf);
        sumf = fmaf(r.w[3].y, (float) (int8_t) (a1 >> 24), sumf);
        return __low2float(y->ds) * r.d * sumf;
    }
};

// Down formats whose row is K = 40 calls (n_ff 640): IQ4_NL, Q5_1 and Q5_0 (32-value blocks, two calls) and NVFP4
// (64-value blocks, four): eight lanes a row.  MXFP4 takes the generic down path.
template<int TD> inline constexpr bool kDown40 = TD == 20 || TD == 40 || TD == 7 || TD == 6;
__host__ __device__ constexpr bool kDown40Type(int t) { return t == 20 || t == 40 || t == 7 || t == 6; }

// One row against the n <= NC activations x + off[0..n) (n >= 1, warp-uniform; offsets in q8_1 blocks, 32-bit to
// spare registers), the whole warp.  Per activation this is row_dot: the same calls k, lane-strided the same way,
// summed in the same order, then the same warp_sum.  Only the weight side moves out of the per-activation loop.
// KC > 0: the row is KC calls (nb * ipb == KC), known at compile time, so the loop unrolls and every weight load of the
// lane is issued before its first dot (the same calls in the same order: the same bits).
template<int TY, int NC, bool EXACT_N = false, bool STAGE_GRID = false, int KC = 0, int WAVE = kIqWave>
// WAVE defaults to physical Wave64; decode MoE selects 32 for independent quantized-row subwaves.
__device__ __forceinline__ void row_dot_multi(const uint8_t* row, const block_q8_1* x, const int (&off)[NC], int n,
                                              int nb, int lane, float (&s)[NC], const uint32_t* __restrict__ s_grid = nullptr) {
    using F = Fmt<TY>;
    using S = Split<TY>;
#pragma unroll
    for (int c = 0; c < NC; ++c) s[c] = 0.0f;
    const auto call = [&](int k) {
        const int kbx = k / F::ipb, iqs = F::step * (k % F::ipb);
        const typename S::W w = S::template load<STAGE_GRID>(row, kbx, iqs, s_grid);
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            if constexpr (!EXACT_N) {
                if (c >= n) break;
            }
            s[c] += S::apply(w, x + off[c] + kbx * (F::qk / 32), iqs);
        }
    };
    const auto load_at = [&](int k) {
        const int kbx = k / F::ipb, iqs = F::step * (k % F::ipb);
        return S::template load<STAGE_GRID>(row, kbx, iqs, s_grid);
    };
    const auto apply_at = [&](const typename S::W& w, int k) {
        const int kbx = k / F::ipb, iqs = F::step * (k % F::ipb);
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            if constexpr (!EXACT_N) {
                if (c >= n) break;
            }
            s[c] += S::apply(w, x + off[c] + kbx * (F::qk / 32), iqs);
        }
    };
    if constexpr (KC > 0) {
#pragma clang loop unroll(disable)
        for (int k = lane; k < KC; k += WAVE) call(k);
    } else {
        // four weight loads in flight per lane, applied in the same ascending order (the same bits)
        const int kend = nb * F::ipb;
        int k = lane;
        for (; k + 3 * WAVE < kend; k += 4 * WAVE) {
            const typename S::W w0 = load_at(k), w1 = load_at(k + WAVE), w2 = load_at(k + 2 * WAVE),
                                   w3 = load_at(k + 3 * WAVE);
            apply_at(w0, k); apply_at(w1, k + WAVE); apply_at(w2, k + 2 * WAVE); apply_at(w3, k + 3 * WAVE);
        }
        for (; k < kend; k += WAVE) call(k);
    }
#pragma unroll
    for (int c = 0; c < NC; ++c)
        if (EXACT_N || c < n) s[c] = iq_wave_sum<WAVE>(s[c]);
}

// 8-lane sub-warp row dot for K = nb * ipb == 40 (IQ4_NL or NVFP4 down with n_ff == 640):
// 4 rows per warp (32 rows per 256-thread block), 100% active lanes, bitwise identical addition tree to row_dot_multi.
template<int TY, int NC, bool EXACT_N = false, bool PRE = false>
__device__ __forceinline__ void row_dot_40_sub8(const uint8_t* row, const block_q8_1* x, const int (&off)[NC], int n,
                                                int t, float (&s)[NC], const typename Split<TY>::W* pw = nullptr) {
    using F = Fmt<TY>;
    using S = Split<TY>;
#pragma unroll
    for (int c = 0; c < NC; ++c) s[c] = 0.0f;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int k = t + 32 * i, kbx = k / F::ipb, iqs = F::step * (k % F::ipb);
        const typename S::W w = PRE ? pw[i] : S::load(row, kbx, iqs);
#pragma unroll
        for (int c = 0; c < NC; ++c)
            if (EXACT_N || c < n) s[c] += S::apply(w, x + off[c] + kbx * (F::qk / 32), iqs);
    }
    {
        const int k = t + 16, kbx = k / F::ipb, iqs = F::step * (k % F::ipb);
        const typename S::W w = PRE ? pw[2] : S::load(row, kbx, iqs);
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            if (EXACT_N || c < n) {
                float s16 = 0.0f;
                s16 += S::apply(w, x + off[c] + kbx * (F::qk / 32), iqs);
                s[c] = __fadd_rn(s[c], s16);
            }
        }
    }
    float s8[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) s8[c] = 0.0f;
    {
        const int k = t + 8, kbx = k / F::ipb, iqs = F::step * (k % F::ipb);
        const typename S::W w = PRE ? pw[3] : S::load(row, kbx, iqs);
#pragma unroll
        for (int c = 0; c < NC; ++c)
            if (EXACT_N || c < n) s8[c] += S::apply(w, x + off[c] + kbx * (F::qk / 32), iqs);
    }
    {
        const int k = t + 24, kbx = k / F::ipb, iqs = F::step * (k % F::ipb);
        const typename S::W w = PRE ? pw[4] : S::load(row, kbx, iqs);
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            if (EXACT_N || c < n) {
                float s24 = 0.0f;
                s24 += S::apply(w, x + off[c] + kbx * (F::qk / 32), iqs);
                s[c] = __fadd_rn(s[c], __fadd_rn(s8[c], s24));
            }
        }
    }
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        if (EXACT_N || c < n) {
#pragma unroll
            for (int o = 4; o > 0; o >>= 1) s[c] += __shfl_xor_sync(iq_subwave_mask(8), s[c], o, 8);
        }
    }
}

// 16-lane sub-warp row dot for K = nb * ipb == 20 (TD == 42, Q2_0 with n_ff == 640):
// 2 rows per warp (16 rows per 256-thread block), bitwise identical addition tree to row_dot_multi.
template<int TY, int NC, bool EXACT_N = false>
__device__ __forceinline__ void row_dot_20_sub16(const uint8_t* row, const block_q8_1* x, const int (&off)[NC], int n,
                                                 int t, float (&s)[NC]) {
    using F = Fmt<TY>;
    using S = Split<TY>;
#pragma unroll
    for (int c = 0; c < NC; ++c) s[c] = 0.0f;
    {
        const int k = t, kbx = k / F::ipb, iqs = F::step * (k % F::ipb);
        const typename S::W w = S::load(row, kbx, iqs);
#pragma unroll
        for (int c = 0; c < NC; ++c)
            if (EXACT_N || c < n) s[c] += S::apply(w, x + off[c] + kbx * (F::qk / 32), iqs);
    }
    float s16[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) s16[c] = 0.0f;
    if (t < 4) {
        const int k = t + 16, kbx = k / F::ipb, iqs = F::step * (k % F::ipb);
        const typename S::W w = S::load(row, kbx, iqs);
#pragma unroll
        for (int c = 0; c < NC; ++c)
            if (EXACT_N || c < n) s16[c] += S::apply(w, x + off[c] + kbx * (F::qk / 32), iqs);
    }
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        if (EXACT_N || c < n) {
            s[c] = __fadd_rn(s[c], s16[c]);
#pragma unroll
            for (int o = 8; o > 0; o >>= 1) s[c] += __shfl_xor_sync(iq_subwave_mask(16), s[c], o, 16);
        }
    }
}

template<int TY, bool STAGE_GRID = kStageIqGrid<TY>>
__device__ __forceinline__ const uint32_t* stage_iq_grid(uint32_t* s_buf, int tid, int nthreads) {
    if constexpr (!STAGE_GRID) {
        return nullptr;
    } else if constexpr (TY == 16) {
        uint2* dst = (uint2*) s_buf;
        const uint2* src = (const uint2*) iq2xxs_grid;
        for (int i = tid; i < 256; i += nthreads) dst[i] = src[i];
        lds_barrier();
        return s_buf;
    } else if constexpr (TY == 17) {
        uint2* dst = (uint2*) s_buf;
        const uint2* src = (const uint2*) iq2xs_grid;
        for (int i = tid; i < 512; i += nthreads) dst[i] = src[i];
        lds_barrier();
        return s_buf;
    } else if constexpr (TY == 22) {
        uint2* dst = (uint2*) s_buf;
        const uint2* src = (const uint2*) iq2s_grid;
        for (int i = tid; i < 1024; i += nthreads) dst[i] = src[i];
        lds_barrier();
        return s_buf;
    } else if constexpr (TY == 18) {
        for (int i = tid; i < 256; i += nthreads) s_buf[i] = iq3xxs_grid[i];
        lds_barrier();
        return s_buf;
    } else if constexpr (TY == 29 || TY == 19) {
        uint2* dst = (uint2*) s_buf;
        const uint2* src = (const uint2*) iq1s_grid_gpu;
        for (int i = tid; i < 1024; i += nthreads) dst[i] = src[i];
        lds_barrier();
        return s_buf;
    } else {
        return nullptr;
    }
}

template<int TY, bool STAGE_GRID = kStageIqGrid<TY>>
struct IqGridWords {
    static constexpr int value = !STAGE_GRID ? 4 : (TY == 22 || TY == 29 || TY == 19) ? 2048 : (TY == 17) ? 1024 : (TY == 16) ? 512 :
                                 (TY == 18) ? 256 : 4;
};

// mmvq_kernel with the columns taken NC at a time.  After warp_sum every lane holds the same sum, so lane c stores
// column c.
template<int TY, int NC, bool STAGE_GRID = kStageIqGrid<TY>>
__global__ void __launch_bounds__(128) mmvq_multi_kernel(const uint8_t* __restrict__ w, size_t row_bytes,
                                                         const block_q8_1* __restrict__ x, float* __restrict__ y,
                                                         int n_in, int n_out, int ncols) {
    __shared__ alignas(16) uint32_t s_grid_buf[IqGridWords<TY, STAGE_GRID>::value];
    const uint32_t* s_grid = stage_iq_grid<TY, STAGE_GRID>(s_grid_buf, threadIdx.y * kIqWave + threadIdx.x, 128);
    pdl_wait();   // the grid table above is constant
    const int row = blockIdx.x * kIqRowsPerBlock + threadIdx.y;
    if (row >= n_out) return;
    const int lane = threadIdx.x;
    const int nb = n_in / Fmt<TY>::qk, xb = n_in / 32;
    const uint8_t* wr = w + (size_t) row * row_bytes;
    for (int c0 = 0; c0 < ncols; c0 += NC) {
        const int n = min(NC, ncols - c0);
        int off[NC];
#pragma unroll
        for (int c = 0; c < NC; ++c) off[c] = (c0 + min(c, n - 1)) * xb;
        float s[NC];
        row_dot_multi<TY, NC, false, STAGE_GRID>(wr, x, off, n, nb, lane, s, s_grid);
#pragma unroll
        for (int c = 0; c < NC; ++c)
            if (c < n && lane == c) y[(size_t) (c0 + c) * n_out + row] = s[c];
    }
}

}  // namespace
}  // namespace basalt::kernels
