// src/prefill/moe_mxfp8_gfx900.cu - GFX900 Wave64 MXFP8 quantization and grouped MoE products.
#include "basalt/prefill/moe_mxfp8.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

namespace basalt::prefill::mxfp8 {
namespace {

constexpr int kBlockTokens = 128;
constexpr int kValuesPerScale = 32;
constexpr int kWeightBlockBytes = 132;
constexpr int kThreads = 512;
constexpr int kOutputTile = 32;
constexpr int kWaveSize = 64;
constexpr int kOutputGroups = kOutputTile / 4;

struct GemmArgs {
    const uint8_t* base;
    size_t stride;
    size_t w_off;
    const uint8_t* act_codes;
    const uint8_t* act_scales;
    const int32_t* bounds;
    const int32_t* blk_off;
    const int32_t* ids;
    const int32_t* dst_ids;
    float* dst;
    uint16_t* dst_f16;
    int64_t act_rows;
    int64_t ld_dst;
    int64_t w_cols;
    int64_t w_rows;
    int n;
    float gate_softcap;
    float up_softcap;
    bool swiglu;
};

void check_hip(hipError_t status, const char* operation) {
    if (status != hipSuccess) {
        throw std::runtime_error(std::string(operation) + ": " + hipGetErrorString(status));
    }
}

size_t aligned_scale_offset(int64_t rows, int64_t cols) {
    if (rows < 0 || cols < 0) {
        throw std::invalid_argument("MXFP8 activation dimensions must be non-negative");
    }
    const size_t r = static_cast<size_t>(rows);
    const size_t c = static_cast<size_t>(cols);
    if (c != 0 && r > std::numeric_limits<size_t>::max() / c) {
        throw std::length_error("MXFP8 activation code size overflows size_t");
    }
    const size_t codes = r * c;
    if (codes > std::numeric_limits<size_t>::max() - 15) {
        throw std::length_error("MXFP8 activation scale offset overflows size_t");
    }
    return (codes + 15) & ~static_cast<size_t>(15);
}

__device__ __forceinline__ float ue8m0_to_float(uint8_t value) {
    if (value == 0xffu) return 0.0f;
    return ldexpf(1.0f, static_cast<int>(value) - 127);
}

// Decode the finite-only E4M3 representation used by GGML block_mxfp8.
__device__ __forceinline__ float e4m3_to_float(uint8_t value) {
    const bool negative = (value & 0x80u) != 0;
    const int exponent = (value >> 3) & 0x0f;
    const int mantissa = value & 0x07;
    if (exponent == 15 && mantissa == 7) return 0.0f;
    const float magnitude = exponent == 0
        ? ldexpf(static_cast<float>(mantissa), -9)
        : ldexpf(1.0f + static_cast<float>(mantissa) * 0.125f, exponent - 7);
    return negative ? -magnitude : magnitude;
}

__device__ __forceinline__ uint8_t ue8m0_from_amax(float amax) {
    if (!(amax > 0.0f)) return 0;
    const float ratio = amax * (1.0f / 448.0f);
    if (!(ratio > 0.0f)) return 0;

    int exponent = 0;
    const float fraction = frexpf(ratio, &exponent);
    int scale_exponent = fraction == 0.5f ? exponent - 1 : exponent;
    scale_exponent = max(-127, min(127, scale_exponent));
    return static_cast<uint8_t>(scale_exponent + 127);
}

// Convert to finite-only E4M3 with round-to-nearest-even and saturation at 448.
__device__ __forceinline__ uint8_t float_to_e4m3(float value) {
    const uint8_t sign = signbit(value) ? 0x80u : 0u;
    if (isnan(value)) return static_cast<uint8_t>(sign | 0x7fu);

    const float magnitude = fminf(fabsf(value), 448.0f);
    if (magnitude == 0.0f) return sign;

    int exponent = 0;
    const float fraction = frexpf(magnitude, &exponent);
    int encoded_exponent = exponent + 6;

    if (encoded_exponent <= 0) {
        const int mantissa = static_cast<int>(nearbyintf(ldexpf(magnitude, 9)));
        if (mantissa <= 0) return sign;
        if (mantissa >= 8) return static_cast<uint8_t>(sign | 0x08u);
        return static_cast<uint8_t>(sign | static_cast<uint8_t>(mantissa));
    }

    int mantissa = static_cast<int>(nearbyintf((fraction * 2.0f - 1.0f) * 8.0f));
    if (mantissa >= 8) {
        mantissa = 0;
        ++encoded_exponent;
    }
    if (encoded_exponent > 15 || (encoded_exponent == 15 && mantissa > 6)) {
        encoded_exponent = 15;
        mantissa = 6;
    }
    return static_cast<uint8_t>(sign | (encoded_exponent << 3) | mantissa);
}

__global__ void plan_blocks_kernel(const int32_t* bounds, int n, int32_t* blk_off) {
    if (threadIdx.x != 0) return;
    int32_t total = 0;
    blk_off[0] = 0;
    for (int expert = 0; expert < n; ++expert) {
        const int32_t rows = bounds[expert + 1] - bounds[expert];
        if (rows < 0) {
            __builtin_trap();
        }
        total += (rows + kBlockTokens - 1) / kBlockTokens;
        blk_off[expert + 1] = total;
    }
}

template <bool F16>
__global__ void quantize_mxfp8_kernel(const void* source, int64_t rows, int64_t cols, int64_t ld,
                                      int blocks_per_row, uint8_t* codes, uint8_t* scales) {
    __shared__ float magnitudes[kBlockTokens];
    __shared__ float inverse_scales[4];
    __shared__ uint8_t encoded_scales[4];

    const int64_t group_index = static_cast<int64_t>(blockIdx.x);
    const int64_t row = group_index / blocks_per_row;
    const int group = static_cast<int>(group_index - row * blocks_per_row);
    if (row >= rows) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int64_t column = static_cast<int64_t>(group) * kBlockTokens + tid;
    float value = 0.0f;
    if constexpr (F16) {
        const uint16_t bits = static_cast<const uint16_t*>(source)[row * ld + column];
        value = __half2float(__ushort_as_half(bits));
    } else {
        value = static_cast<const float*>(source)[row * ld + column];
    }

    magnitudes[tid] = fabsf(value);
    __syncthreads();

    const int subblock = tid / kValuesPerScale;
    const int lane = tid % kValuesPerScale;
    if (lane == 0) {
        float maximum = 0.0f;
#pragma unroll
        for (int i = 0; i < kValuesPerScale; ++i) {
            maximum = fmaxf(maximum, magnitudes[subblock * kValuesPerScale + i]);
        }
        const uint8_t scale = ue8m0_from_amax(maximum);
        encoded_scales[subblock] = scale;
        inverse_scales[subblock] = ldexpf(1.0f, 127 - static_cast<int>(scale));
    }
    __syncthreads();

    codes[row * cols + column] = float_to_e4m3(value * inverse_scales[subblock]);
    if (lane == 0) {
        scales[row * (cols / kValuesPerScale) + group * 4 + subblock] = encoded_scales[subblock];
    }
}

__device__ __forceinline__ float sigmoid_stable(float value) {
    if (value >= 0.0f) return 1.0f / (1.0f + expf(-value));
    const float e = expf(value);
    return e / (1.0f + e);
}

__global__ void grouped_mxfp8_gemm_kernel(GemmArgs a, int64_t row_slots, int output_tiles) {
    __shared__ double partial[kOutputGroups][8][kWaveSize];

    const int64_t flat = static_cast<int64_t>(blockIdx.x);
    const int output_tile = static_cast<int>(flat / row_slots);
    const int64_t row_slot = flat - static_cast<int64_t>(output_tile) * row_slots;
    const int row_block = static_cast<int>(row_slot / kBlockTokens);
    const int row_in_block = static_cast<int>(row_slot % kBlockTokens);
    if (row_block >= a.blk_off[a.n]) return;

    int lo = 0;
    int hi = a.n;
    while (hi - lo > 1) {
        const int mid = (lo + hi) >> 1;
        if (a.blk_off[mid] <= row_block) lo = mid;
        else hi = mid;
    }

    const int expert = lo;
    if (row_block < a.blk_off[expert] || row_block >= a.blk_off[expert + 1]) return;
    const int64_t row = static_cast<int64_t>(a.bounds[expert]) +
                        static_cast<int64_t>(row_block - a.blk_off[expert]) * kBlockTokens + row_in_block;
    if (row >= a.bounds[expert + 1]) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int group = tid / kWaveSize;
    const int lane = tid % kWaveSize;
    const int out_base = output_tile * kOutputTile + group * 4;
    const int64_t act_row = a.ids ? a.ids[row] : row;
    if (act_row < 0 || act_row >= a.act_rows) __builtin_trap();

    const uint8_t* act_codes = a.act_codes + act_row * a.w_cols;
    const uint8_t* act_scales = a.act_scales + act_row * (a.w_cols / kValuesPerScale);
    const uint8_t* expert_weights = a.base + static_cast<size_t>(expert) * a.stride + a.w_off;
    const size_t weight_row_bytes = static_cast<size_t>(a.w_cols / kBlockTokens) * kWeightBlockBytes;

    double accumulators[8] = {};
    const int output_count = a.swiglu ? 8 : 4;
    const int64_t input_columns = a.w_cols;

    for (int64_t column = lane; column < input_columns; column += kWaveSize) {
        const int block = static_cast<int>(column / kBlockTokens);
        const int within = static_cast<int>(column % kBlockTokens);
        const int subblock = within / kValuesPerScale;
        const float activation = e4m3_to_float(act_codes[column]) *
                                 ue8m0_to_float(act_scales[column / kValuesPerScale]);
        const uint8_t* weight_block = expert_weights + static_cast<size_t>(block) * kWeightBlockBytes;

#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int output_row = out_base + j;
            if (output_row >= (a.swiglu ? a.w_rows / 2 : a.w_rows)) continue;

            const uint8_t* gate_row = expert_weights + static_cast<size_t>(output_row) * weight_row_bytes;
            const uint8_t* gate_block = gate_row + static_cast<size_t>(block) * kWeightBlockBytes;
            const float gate_weight = e4m3_to_float(gate_block[4 + within]) *
                                      ue8m0_to_float(gate_block[subblock]);
            accumulators[j] += static_cast<double>(activation) * static_cast<double>(gate_weight);

            if (a.swiglu) {
                const uint8_t* up_row = expert_weights +
                    static_cast<size_t>(a.w_rows / 2 + output_row) * weight_row_bytes;
                const uint8_t* up_block = up_row + static_cast<size_t>(block) * kWeightBlockBytes;
                const float up_weight = e4m3_to_float(up_block[4 + within]) *
                                        ue8m0_to_float(up_block[subblock]);
                accumulators[4 + j] += static_cast<double>(activation) * static_cast<double>(up_weight);
            }
        }
    }

#pragma unroll
    for (int j = 0; j < 8; ++j) {
        if (j < output_count) partial[group][j][lane] = accumulators[j];
    }
    __syncthreads();

    for (int offset = kWaveSize / 2; offset > 0; offset >>= 1) {
        if (lane < offset) {
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                if (j < output_count) partial[group][j][lane] += partial[group][j][lane + offset];
            }
        }
        __syncthreads();
    }

    if (lane == 0) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int output_column = out_base + j;
            const int output_columns = a.swiglu ? static_cast<int>(a.w_rows / 2) : static_cast<int>(a.w_rows);
            if (output_column >= output_columns) continue;

            const int64_t destination_row = a.dst_ids ? a.dst_ids[row] : row;
            const double gate_sum = partial[group][j][0];
            float result = static_cast<float>(gate_sum);
            if (a.swiglu) {
                const double up_sum = partial[group][4 + j][0];
                const float gate = static_cast<float>(gate_sum);
                const float up = static_cast<float>(up_sum);
                const float gate_value = a.gate_softcap > 0.0f
                    ? a.gate_softcap * tanhf(gate / a.gate_softcap) : gate;
                const float up_value = a.up_softcap > 0.0f
                    ? a.up_softcap * tanhf(up / a.up_softcap) : up;
                result = gate_value * sigmoid_stable(gate) * up_value;
            }

            const int64_t destination = destination_row * a.ld_dst + output_column;
            if (a.dst_f16) {
                reinterpret_cast<__half*>(a.dst_f16)[destination] = __float2half_rn(result);
            } else {
                a.dst[destination] = result;
            }
        }
    }
}

void validate_quantize(int64_t rows, int64_t cols, int64_t ld, const void* x, void* act) {
    if (rows < 0 || cols <= 0 || cols % kBlockTokens != 0 || ld < cols) {
        throw std::invalid_argument("MXFP8 quantization requires rows >= 0, cols divisible by 128, and ld >= cols");
    }
    if (rows > 0 && (x == nullptr || act == nullptr)) {
        throw std::invalid_argument("MXFP8 quantization received a null input or output pointer");
    }
}

}  // namespace

size_t act_bytes(int64_t rows, int64_t cols) {
    if (rows < 0 || cols < 0 || (cols > 0 && cols % kBlockTokens != 0)) {
        throw std::invalid_argument("MXFP8 activation dimensions are invalid");
    }
    const size_t scale_offset = aligned_scale_offset(rows, cols);
    const size_t r = static_cast<size_t>(rows);
    const size_t scales_per_row = static_cast<size_t>(cols / kValuesPerScale);
    if (scales_per_row != 0 && r > (std::numeric_limits<size_t>::max() - scale_offset) / scales_per_row) {
        throw std::length_error("MXFP8 activation size overflows size_t");
    }
    return scale_offset + r * scales_per_row;
}

void plan_blocks(const int32_t* bounds, int n, int32_t* blk_off, void* stream) {
    if (n <= 0 || n > 1024 || bounds == nullptr || blk_off == nullptr) {
        throw std::invalid_argument("MXFP8 plan_blocks requires 1..1024 experts and valid pointers");
    }
    hipStream_t hip_stream = reinterpret_cast<hipStream_t>(stream);
    hipLaunchKernelGGL(plan_blocks_kernel, dim3(1), dim3(1), 0, hip_stream, bounds, n, blk_off);
    check_hip(hipGetLastError(), "MXFP8 plan_blocks launch");
}

void quantize_tokens(const float* x, int64_t rows, int64_t cols, int64_t ld, void* act, void* stream) {
    validate_quantize(rows, cols, ld, x, act);
    if (rows == 0) return;

    const int blocks_per_row = static_cast<int>(cols / kBlockTokens);
    const int64_t total_groups = rows * blocks_per_row;
    if (total_groups > std::numeric_limits<unsigned>::max()) {
        throw std::length_error("MXFP8 quantization grid exceeds the HIP grid limit");
    }

    auto* codes = static_cast<uint8_t*>(act);
    auto* scales = codes + aligned_scale_offset(rows, cols);
    hipStream_t hip_stream = reinterpret_cast<hipStream_t>(stream);
    hipLaunchKernelGGL((quantize_mxfp8_kernel<false>), dim3(static_cast<unsigned>(total_groups)),
                       dim3(kBlockTokens), 0, hip_stream, x, rows, cols, ld, blocks_per_row, codes, scales);
    check_hip(hipGetLastError(), "MXFP8 quantize_tokens launch");
}

void quantize_f16(const uint16_t* x, int64_t rows, int64_t cols, int64_t ld, void* act, void* stream) {
    validate_quantize(rows, cols, ld, x, act);
    if (rows == 0) return;

    const int blocks_per_row = static_cast<int>(cols / kBlockTokens);
    const int64_t total_groups = rows * blocks_per_row;
    if (total_groups > std::numeric_limits<unsigned>::max()) {
        throw std::length_error("MXFP8 quantization grid exceeds the HIP grid limit");
    }

    auto* codes = static_cast<uint8_t*>(act);
    auto* scales = codes + aligned_scale_offset(rows, cols);
    hipStream_t hip_stream = reinterpret_cast<hipStream_t>(stream);
    hipLaunchKernelGGL((quantize_mxfp8_kernel<true>), dim3(static_cast<unsigned>(total_groups)),
                       dim3(kBlockTokens), 0, hip_stream, x, rows, cols, ld, blocks_per_row, codes, scales);
    check_hip(hipGetLastError(), "MXFP8 quantize_f16 launch");
}

void run(const Product& p, void* stream) {
    if (p.n <= 0 || p.blocks <= 0) return;
    if (p.base == nullptr || p.act == nullptr || p.bounds == nullptr || p.blk_off == nullptr ||
        p.w_rows <= 0 || p.w_cols <= 0 || p.w_rows % kBlockTokens != 0 ||
        p.w_cols % kBlockTokens != 0 || p.act_rows <= 0 || p.n > 1024 ||
        p.blocks < p.n || p.ld_dst < (p.swiglu ? p.w_rows / 2 : p.w_rows) ||
        (p.dst == nullptr && p.dst_f16 == nullptr)) {
        throw std::invalid_argument("MXFP8 product has invalid pointers, dimensions, or output layout");
    }

    const int64_t row_slots = static_cast<int64_t>(p.blocks - p.n) * kBlockTokens;
    if (row_slots == 0) return;
    const int output_columns = static_cast<int>(p.swiglu ? p.w_rows / 2 : p.w_rows);
    const int output_tiles = (output_columns + kOutputTile - 1) / kOutputTile;
    const uint64_t total_blocks = static_cast<uint64_t>(row_slots) * static_cast<uint64_t>(output_tiles);
    if (total_blocks > std::numeric_limits<unsigned>::max()) {
        throw std::length_error("MXFP8 GEMM grid exceeds the HIP grid limit");
    }

    GemmArgs args{};
    args.base = p.base;
    args.stride = p.stride;
    args.w_off = p.w_off;
    args.act_codes = static_cast<const uint8_t*>(p.act);
    args.act_scales = args.act_codes + aligned_scale_offset(p.act_rows, p.w_cols);
    args.bounds = p.bounds;
    args.blk_off = p.blk_off;
    args.ids = p.ids;
    args.dst_ids = p.dst_ids;
    args.dst = p.dst;
    args.dst_f16 = p.dst_f16;
    args.act_rows = p.act_rows;
    args.ld_dst = p.ld_dst;
    args.w_cols = p.w_cols;
    args.w_rows = p.w_rows;
    args.n = p.n;
    args.gate_softcap = p.gate_softcap;
    args.up_softcap = p.up_softcap;
    args.swiglu = p.swiglu;

    hipStream_t hip_stream = reinterpret_cast<hipStream_t>(stream);
    hipLaunchKernelGGL(grouped_mxfp8_gemm_kernel, dim3(static_cast<unsigned>(total_blocks)),
                       dim3(kThreads), 0, hip_stream, args, row_slots, output_tiles);
    check_hip(hipGetLastError(), "MXFP8 grouped GEMM launch");
}

}  // namespace basalt::prefill::mxfp8
