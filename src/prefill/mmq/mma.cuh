#include "basalt/kernels/wave32.hpp"
#include "basalt/kernels/hip_ops.hpp"
// SPDX-License-Identifier: MIT
// GFX900 HIP tile-layout helpers used by the MMQ kernels, adapted from the MIT-licensed llama.cpp implementation
// 3cf03257f219afbe7334045ff7c6a06ac68c627d (https://github.com/ggml-org/llama.cpp), trimmed to the I-major int32
// tiles.  Copyright (c) 2023-2026 The ggml authors.  MIT licence: see THIRD_PARTY_LICENSES.
//
// A tile is a row-major matrix of I rows and J columns, J counted in physical 32 bit elements, spread over a warp;
// get_i and get_j give the position of the lth element of a thread.  A @ B = C with A row-major M x K, B
// column-major K x N and C column-major M x N.  Pointers for load_shared_tile point to shared memory, 16 byte aligned.
#pragma once

#include "mmq_common.cuh"
#include "basalt/kernels/hip_wmma.cuh"

namespace ggml_hip_mma {

    template <int I_, int J_, typename T>
    struct tile {
        static constexpr int I = I_;
        static constexpr int J = J_;

        static constexpr int ne = I * J / 32;
        T x[ne] = {0};

        static __device__ __forceinline__ int get_i(const int l) {
            if constexpr (I == 8 && J == 4) {
                return threadIdx.x / 4;
            } else if constexpr (I == 8 && J == 8) {
                return threadIdx.x / 4;
            } else if constexpr (I == 16 && J == 8) {
                return ((l / 2) * 8) + (threadIdx.x / 4);
            } else {
                static_assert(I == -1, "unsupported tile");
                return -1;
            }
        }

        static __device__ __forceinline__ int get_j(const int l) {
            if constexpr (I == 8 && J == 4) {
                return threadIdx.x % 4;
            } else if constexpr (I == 8 && J == 8) {
                return (l * 4) + (threadIdx.x % 4);
            } else if constexpr (I == 16 && J == 8) {
                return ((threadIdx.x % 4) * 2) + (l % 2);
            } else {
                static_assert(I == -1, "unsupported tile");
                return -1;
            }
        }
    };

    template <int I, int J, typename T>
    static __device__ __forceinline__ void load_generic(tile<I, J, T> & t, const T * __restrict__ xs0, const int stride) {
#pragma unroll
        for (int l = 0; l < t.ne; ++l) {
            t.x[l] = xs0[t.get_i(l)*stride + t.get_j(l)];
        }
    }

    template <typename T>
    static __device__ __forceinline__ void load_shared_tile(
            tile<8, 8, T> & t, const T * __restrict__ xs0, const int stride) {
        const int lane = static_cast<int>(threadIdx.x) & 31;
        const int g = lane >> 2;
        const int j = lane & 3;
        const int * xs = (const int *) xs0;
        int * xi = (int *) t.x;
        xi[0] = xs[g * stride + j];
        xi[1] = xs[g * stride + 4 + j];
    }

    template <typename T>
    static __device__ __forceinline__ void load_shared_tile(
            tile<16, 4, T> & t, const T * __restrict__ xs0, const int stride) {
        const int lane = static_cast<int>(threadIdx.x) & 31;
        const int g = lane >> 2;
        const int j = lane & 3;
        const int * xs = (const int *) xs0;
        int * xi = (int *) t.x;
        xi[0] = xs[g * stride + j];
        xi[1] = xs[(g + 8) * stride + j];
    }

    template <typename T>
    static __device__ __forceinline__ void load_shared_tile(
            tile<16, 8, T> & t, const T * __restrict__ xs0, const int stride) {
        const int lane = static_cast<int>(threadIdx.x) & 31;
        const int g = lane >> 2;
        const int j = lane & 3;
        const int * xs = (const int *) xs0;
        int * xi = (int *) t.x;
        xi[0] = xs[g * stride + j];
        xi[1] = xs[(g + 8) * stride + j];
        xi[2] = xs[g * stride + 4 + j];
        xi[3] = xs[(g + 8) * stride + 4 + j];
    }

    static __device__ __forceinline__ void mma(
            tile<16, 8, int> & D, const tile<16, 4, int> & A, const tile<8, 4, int> & B) {
        basalt::kernels::hip_wmma::mma_m16n8k16_s8(D.x, A.x[0], A.x[1], B.x[0]);
    }

    static __device__ __forceinline__ void mma(
            tile<16, 8, int> & D, const tile<16, 8, int> & A, const tile<8, 8, int> & B) {
        basalt::kernels::hip_wmma::mma_m16n8k32_s8(D.x, A.x[0], A.x[1], A.x[2], A.x[3], B.x[0], B.x[1]);
    }
}
