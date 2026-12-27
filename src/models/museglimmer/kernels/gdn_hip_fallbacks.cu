// Portable HIP implementation of the Qwen4Exp GDN prompt path.
// The decoder uses the generic multi-token GDN kernels in verify_kernels.cu.

#include "basalt/models/museglimmer/shared_compat.hpp"
#include "basalt/kernels/gdn_prompt.hpp"
#include "basalt/kernels/gdn_window.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/models/museglimmer/kernels/verify_kernels.hpp"
#include "basalt/models/museglimmer/shape.hpp"
#include "basalt/log.hpp"

#include <hip/hip_runtime.h>
#include "basalt/kernels/wave32.hpp"
#include "basalt/kernels/hip_ops.hpp"

#include <cmath>
#include <cstdint>
#include <cstdlib>

namespace basalt::models::museglimmer::kernels {
namespace {

constexpr int kState = 128;
constexpr int kKeyHeads = 16;
int gdn_value_heads() { return basalt::models::museglimmer::active_shape().gdn_v; }
int gdn_channels() { return (2 * kKeyHeads + gdn_value_heads()) * kState; }
int gdn_value_dim() { return gdn_value_heads() * kState; }
constexpr float kInvSqrtState = 0.08838834764831845f;

void check_kernel(const char* operation) {
    const hipError_t error = hipGetLastError();
    if (error != hipSuccess) {
        basalt::log::error("basalt", "%s: %s", operation, hipGetErrorString(error));
        std::abort();
    }
}

[[noreturn]] void unsupported_kernel(const char* operation) {
    basalt::log::error("basalt", "HIP does not support optional clustered GDN kernel: %s", operation);
    std::abort();
}

__device__ __forceinline__ uint16_t float_to_bf16(float value) {
    uint32_t bits = __float_as_uint(value);
    if ((bits & 0x7f800000u) == 0x7f800000u && (bits & 0x007fffffu) != 0) {
        return static_cast<uint16_t>((bits >> 16) | 0x0040u);
    }
    bits += 0x7fffu + ((bits >> 16) & 1u);
    return static_cast<uint16_t>(bits >> 16);
}

__device__ __forceinline__ float bf16_to_float(uint16_t value) {
    return __uint_as_float(static_cast<uint32_t>(value) << 16);
}

__device__ __forceinline__ uint16_t float_to_half(float value) {
    const uint32_t bits = __float_as_uint(value);
    const uint32_t sign = (bits >> 16) & 0x8000u;
    const uint32_t exponent = (bits >> 23) & 0xffu;
    uint32_t mantissa = bits & 0x7fffffu;

    if (exponent == 0xffu) {
        return static_cast<uint16_t>(sign | 0x7c00u | (mantissa == 0 ? 0u : ((mantissa >> 13) | 1u)));
    }

    int half_exponent = static_cast<int>(exponent) - 127 + 15;
    if (half_exponent >= 31) return static_cast<uint16_t>(sign | 0x7c00u);

    if (half_exponent <= 0) {
        if (half_exponent < -10) return static_cast<uint16_t>(sign);
        mantissa |= 0x800000u;
        const int shift = 14 - half_exponent;
        uint32_t rounded = mantissa >> shift;
        const uint32_t remainder = mantissa & ((1u << shift) - 1u);
        const uint32_t halfway = 1u << (shift - 1);
        if (remainder > halfway || (remainder == halfway && (rounded & 1u))) ++rounded;
        return static_cast<uint16_t>(sign | rounded);
    }

    uint32_t rounded = mantissa >> 13;
    const uint32_t remainder = mantissa & 0x1fffu;
    if (remainder > 0x1000u || (remainder == 0x1000u && (rounded & 1u))) ++rounded;
    if (rounded == 0x400u) {
        rounded = 0;
        ++half_exponent;
        if (half_exponent >= 31) return static_cast<uint16_t>(sign | 0x7c00u);
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(half_exponent) << 10) | rounded);
}

__device__ __forceinline__ float load_value(const float* pointer) {
    return *pointer;
}

__device__ __forceinline__ float load_value(const uint16_t* pointer) {
    return bf16_to_float(*pointer);
}

__device__ __forceinline__ void store_value(float* pointer, float value) {
    *pointer = value;
}

__device__ __forceinline__ void store_value(uint16_t* pointer, float value) {
    *pointer = float_to_bf16(value);
}

__device__ __forceinline__ void store_bf16_rounded(float* pointer, float value) {
    *pointer = bf16_to_float(float_to_bf16(value));
}

__device__ __forceinline__ void store_bf16_rounded(uint16_t* pointer, float value) {
    *pointer = float_to_bf16(value);
}

template <typename In>
__global__ void gdn_gates_kernel(const float* __restrict__ ab, const float* __restrict__ dt,
                                 const float* __restrict__ ssm_a, float* __restrict__ gate,
                                 float* __restrict__ beta, int64_t tokens, int value_heads) {
    const int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= tokens * value_heads) return;

    const int64_t token = index / value_heads;
    const int head = static_cast<int>(index % value_heads);
    const float alpha = ab[token * (2 * value_heads) + head] + dt[head];
    const float beta_input = ab[token * (2 * value_heads) + value_heads + head];
    gate[index] = (alpha > 20.0f ? alpha : log1pf(expf(alpha))) * ssm_a[head];
    beta[index] = 1.0f / (1.0f + expf(-beta_input));
}

template <typename In>
__global__ void gdn_conv_kernel(float* __restrict__ history, const In* __restrict__ qkv,
                                const float* __restrict__ weights, In* __restrict__ output,
                                int64_t tokens, int channels) {
    const int channel = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (channel >= channels) return;

    float v0 = history[channel * 3];
    float v1 = history[channel * 3 + 1];
    float v2 = history[channel * 3 + 2];
    const float w0 = weights[channel * 4];
    const float w1 = weights[channel * 4 + 1];
    const float w2 = weights[channel * 4 + 2];
    const float w3 = weights[channel * 4 + 3];

    for (int64_t token = 0; token < tokens; ++token) {
        const float input = load_value(qkv + token * channels + channel);
        const float sum = v0 * w0 + v1 * w1 + v2 * w2 + input * w3;
        store_value(output + token * channels + channel, sum / (1.0f + expf(-sum)));
        v0 = v1;
        v1 = v2;
        v2 = input;
    }

    history[channel * 3] = v0;
    history[channel * 3 + 1] = v1;
    history[channel * 3 + 2] = v2;
}

template <typename In>
__global__ void gdn_qk_normalize_kernel(In* __restrict__ h, int64_t tokens, int channels, float eps) {
    const int64_t row = blockIdx.x;
    const int64_t token = row / (2 * kKeyHeads);
    const int head_slot = static_cast<int>(row % (2 * kKeyHeads));
    const int head = head_slot % kKeyHeads;
    const int offset = head_slot < kKeyHeads ? 0 : kKeyHeads * kState;
    In* values = h + token * channels + offset + head * kState;

    __shared__ float partial[kState];
    const int lane = threadIdx.x;
    const float value = load_value(values + lane);
    partial[lane] = value * value;
    __syncthreads();

    for (int stride = kState / 2; stride > 0; stride >>= 1) {
        if (lane < stride) partial[lane] += partial[lane + stride];
        __syncthreads();
    }

    const float inverse_norm = rsqrtf(partial[0] + eps);
    store_bf16_rounded(values + lane, value * inverse_norm);
}

template <typename In>
__global__ void gdn_recurrence_kernel(float* __restrict__ state, const In* __restrict__ h,
                                      const float* __restrict__ gate, const float* __restrict__ beta,
                                      float* __restrict__ output, int64_t tokens, int channels, int value_heads) {
    const int head = blockIdx.x;
    const int column = threadIdx.x;
    const int key_head = head % kKeyHeads;

    for (int64_t token = 0; token < tokens; ++token) {
        const In* row = h + token * channels;
        const In* q = row + key_head * kState;
        const In* k = row + kKeyHeads * kState + key_head * kState;
        const In* v = row + 2 * kKeyHeads * kState + head * kState;
        const float decay = expf(gate[token * value_heads + head]);
        const float learning_rate = beta[token * value_heads + head];

        float key_dot = 0.0f;
        for (int i = 0; i < kState; ++i) {
            const size_t index = (static_cast<size_t>(i) * value_heads + head) * kState + column;
            const float decayed = state[index] * decay;
            state[index] = decayed;
            key_dot = fmaf(decayed, load_value(k + i), key_dot);
        }

        const float delta = (load_value(v + column) - key_dot) * learning_rate;
        float result = 0.0f;
        for (int i = 0; i < kState; ++i) {
            const size_t index = (static_cast<size_t>(i) * value_heads + head) * kState + column;
            const float updated = state[index] + load_value(k + i) * delta;
            state[index] = updated;
            result = fmaf(updated, load_value(q + i), result);
        }

        output[(token * value_heads + head) * kState + column] = result * kInvSqrtState;
    }
}

// The delta-rule recurrence with the state columns in shared memory: `gdn_recurrence_kernel` above walks each
// column's 128 floats in global memory once per token with one block per value head (32 blocks of 128 threads: about
// 45 GFLOP/s on a WX 9100, 47 ms per 512-token layer).  Here a block holds CB columns of one head's state in shared
// memory, read once at the start of the chunk and written once at its end; the per-token arithmetic is the same
// expressions in the same order.
template <typename In, int CB>
__global__ void gdn_recurrence_lds_kernel(float* __restrict__ state, const In* __restrict__ h,
                                          const float* __restrict__ gate, const float* __restrict__ beta,
                                          float* __restrict__ output, int64_t tokens, int channels, int value_heads) {
    const int blocks_per_head = kState / CB;
    const int head = static_cast<int>(blockIdx.x) / blocks_per_head;
    const int cblk = static_cast<int>(blockIdx.x) % blocks_per_head;
    const int lane = static_cast<int>(threadIdx.x);
    const int column = cblk * CB + lane;
    const int key_head = head % kKeyHeads;
    __shared__ float st[CB][kState + 1];
    // the token's q, k (and this block's CB v values) staged twice over: the loads of one token are issued together
    // instead of one latency per unrolled row inside the two dependent loops
    __shared__ float sk[2][kState], sq[2][kState], sv[2][CB];
    float* const col = st[lane];
    for (int i = 0; i < kState; ++i)
        col[i] = state[(static_cast<size_t>(i) * value_heads + head) * kState + column];
    for (int64_t token = 0; token < tokens; ++token) {
        const int slot = static_cast<int>(token & 1);
        const In* row = h + token * channels;
        const In* gq = row + key_head * kState;
        const In* gk = row + kKeyHeads * kState + key_head * kState;
        const In* gv = row + 2 * kKeyHeads * kState + head * kState;
        for (int i = lane; i < kState; i += CB) {
            sk[slot][i] = load_value(gk + i);
            sq[slot][i] = load_value(gq + i);
        }
        if (lane < CB) sv[slot][lane] = load_value(gv + column);
        __syncthreads();
        const float decay = expf(gate[token * value_heads + head]);
        const float learning_rate = beta[token * value_heads + head];
        const float* const tk = sk[slot];
        const float* const tq = sq[slot];
        float key_dot = 0.0f;
#pragma unroll 8
        for (int i = 0; i < kState; ++i) {
            const float decayed = col[i] * decay;
            col[i] = decayed;
            key_dot = fmaf(decayed, tk[i], key_dot);
        }
        const float delta = (sv[slot][lane] - key_dot) * learning_rate;
        float result = 0.0f;
#pragma unroll 8
        for (int i = 0; i < kState; ++i) {
            const float updated = col[i] + tk[i] * delta;
            col[i] = updated;
            result = fmaf(updated, tq[i], result);
        }
        output[(token * value_heads + head) * kState + column] = result * kInvSqrtState;
    }
    for (int i = 0; i < kState; ++i)
        state[(static_cast<size_t>(i) * value_heads + head) * kState + column] = col[i];
}

template <typename In>
__global__ void gdn_output_norm_kernel(const In* __restrict__ z, const float* __restrict__ gamma,
                                       float eps, float* __restrict__ output, uint16_t* __restrict__ output_half,
                                       float* __restrict__ output_float, uint16_t* __restrict__ output_bf16,
                                       GdnGate activation, bool replace_output, int value_heads) {
    const int64_t row = blockIdx.x;
    const int64_t token = row / value_heads;
    const int head = static_cast<int>(row % value_heads);
    const size_t offset = static_cast<size_t>(row) * kState;
    const int column = threadIdx.x;

    __shared__ float partial[kState];
    const float raw = output[offset + column];
    partial[column] = raw * raw;
    __syncthreads();

    for (int stride = kState / 2; stride > 0; stride >>= 1) {
        if (column < stride) partial[column] += partial[column + stride];
        __syncthreads();
    }

    const float inverse_rms = rsqrtf(partial[0] / static_cast<float>(kState) + eps);
    const float z_value = load_value(z + offset + column);
    const float sigmoid = 1.0f / (1.0f + expf(-z_value));
    const float gate_value = activation == GdnGate::Silu ? z_value * sigmoid : sigmoid;
    const float value = raw * inverse_rms * gamma[column] * gate_value;

    if (output_half) output_half[offset + column] = float_to_half(value);
    if (output_float) output_float[offset + column] = value;
    if (output_bf16) output_bf16[offset + column] = float_to_bf16(value);
    if (replace_output) output[offset + column] = value;
    (void)token;
    (void)head;
}

__device__ __forceinline__ uint8_t float_to_e4m3(float value) {
    const uint8_t sign = (static_cast<uint8_t>(__float_as_uint(value) >> 24) & 0x80u);
    const float magnitude = fabsf(value);
    if (isnan(magnitude)) return static_cast<uint8_t>(sign | 0x7fu);
    if (magnitude == 0.0f) return sign;
    if (magnitude >= 448.0f) return static_cast<uint8_t>(sign | 0x7eu);

    if (magnitude < 0.015625f) {
        const int mantissa = static_cast<int>(nearbyintf(magnitude * 512.0f));
        if (mantissa <= 0) return sign;
        if (mantissa >= 8) return static_cast<uint8_t>(sign | 0x08u);
        return static_cast<uint8_t>(sign | static_cast<uint8_t>(mantissa));
    }

    int exponent = static_cast<int>(floorf(log2f(magnitude)));
    int mantissa = static_cast<int>(nearbyintf((magnitude / exp2f(static_cast<float>(exponent)) - 1.0f) * 8.0f));
    if (mantissa >= 8) {
        mantissa = 0;
        ++exponent;
    }

    const int encoded_exponent = exponent + 7;
    if (encoded_exponent > 15 || (encoded_exponent == 15 && mantissa > 6)) {
        return static_cast<uint8_t>(sign | 0x7eu);
    }
    return static_cast<uint8_t>(sign | (static_cast<uint8_t>(encoded_exponent) << 3) |
                               static_cast<uint8_t>(mantissa));
}

__global__ void gdn_quantize_e4m3_kernel(const float* __restrict__ normalized, uint8_t* __restrict__ codes,
                                         float* __restrict__ scales, int64_t tokens, int value_dim) {
    const int64_t token = blockIdx.x;
    __shared__ float maxima[256];
    const int lane = threadIdx.x;
    const size_t offset = static_cast<size_t>(token) * value_dim;

    float maximum = 0.0f;
    for (int index = lane; index < value_dim; index += blockDim.x) {
        maximum = fmaxf(maximum, fabsf(normalized[offset + index]));
    }
    maxima[lane] = maximum;
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (lane < stride) maxima[lane] = fmaxf(maxima[lane], maxima[lane + stride]);
        __syncthreads();
    }

    const float amax = maxima[0];
    const float scale = amax == 0.0f ? 0.0f : amax / 448.0f;
    if (lane == 0 && scales) scales[token] = scale;

    for (int index = lane; index < value_dim; index += blockDim.x) {
        const float value = normalized[offset + index];
        codes[offset + index] = scale == 0.0f ? 0 : float_to_e4m3(value / scale);
    }
    (void)tokens;
}

__global__ void gdn_rowmax_kernel(const float* __restrict__ normalized, float* __restrict__ rowmax,
                                  int64_t tokens, int value_dim) {
    const int64_t token = blockIdx.x;
    __shared__ float maxima[256];
    const int lane = threadIdx.x;
    const size_t offset = static_cast<size_t>(token) * value_dim;

    float maximum = 0.0f;
    for (int index = lane; index < value_dim; index += blockDim.x) {
        maximum = fmaxf(maximum, fabsf(normalized[offset + index]));
    }
    maxima[lane] = maximum;
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (lane < stride) maxima[lane] = fmaxf(maxima[lane], maxima[lane + stride]);
        __syncthreads();
    }

    if (lane == 0) rowmax[token] = maxima[0];
    (void)tokens;
}

template <typename In>
void gdn_recurrence_impl(float* state, const In* h, const float* gate, const float* beta, const In* z,
                         const float* gamma, float eps, float* output, uint16_t* output_half,
                         int64_t tokens, void* stream, GdnGate activation, float* output_float,
                         uint8_t* output_e4m3, float* output_e4m3_scale, uint16_t* output_bf16 = nullptr,
                         float* rowmax = nullptr) {
    if (tokens <= 0) return;
    if (!state || !h || !gate || !beta || !z || !gamma || !output ||
        tokens > static_cast<int64_t>(0x7fffffff / (2 * kKeyHeads))) {
        unsupported_kernel("invalid GDN recurrence arguments");
    }

    const hipStream_t gpu_stream = static_cast<hipStream_t>(stream);
    const int value_heads = gdn_value_heads();
    const int channels = gdn_channels();
    const int value_dim = gdn_value_dim();
    const unsigned qk_rows = static_cast<unsigned>(tokens * (2 * kKeyHeads));
    const unsigned output_rows = static_cast<unsigned>(tokens * value_heads);

    gdn_qk_normalize_kernel<In><<<qk_rows, kState, 0, gpu_stream>>>(const_cast<In*>(h), tokens, channels, eps);
    {
        constexpr int kCB = 64;   // one GCN wavefront; 32 heads x 2 blocks of 33 KiB of shared memory
        gdn_recurrence_lds_kernel<In, kCB><<<value_heads * (kState / kCB), kCB, 0, gpu_stream>>>(
            state, h, gate, beta, output, tokens, channels, value_heads);
    }

    const bool need_norm = output_half || output_float || output_e4m3 || output_bf16 || rowmax;
    if (need_norm) {
        const bool replace_output = output_e4m3 || rowmax;
        gdn_output_norm_kernel<In><<<output_rows, kState, 0, gpu_stream>>>(
            z, gamma, eps, output, output_half, output_float, output_bf16, activation, replace_output, value_heads);
    }
    if (output_e4m3) {
        if (!output_e4m3_scale) unsupported_kernel("E4M3 output requires a scale buffer");
        gdn_quantize_e4m3_kernel<<<static_cast<unsigned>(tokens), 256, 0, gpu_stream>>>(
            output, output_e4m3, output_e4m3_scale, tokens, value_dim);
    }
    if (rowmax) {
        gdn_rowmax_kernel<<<static_cast<unsigned>(tokens), 256, 0, gpu_stream>>>(output, rowmax, tokens, value_dim);
    }
    check_kernel("gdn_recurrence");
}

__global__ void copy_bf16_kernel(const float* __restrict__ source, uint16_t* __restrict__ destination,
                                 int64_t elements) {
    const int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index < elements) destination[index] = float_to_bf16(source[index]);
}

}  // namespace

bool gdn_prompt_supported(int state, int key_heads, int value_heads, int conv_taps) {
    return state == kState && key_heads == kKeyHeads && (value_heads == 32 || value_heads == 48) && conv_taps == 4;
}

void gdn_gates(const float* ab, const float* dt, const float* ssm_a, float* gate, float* beta,
               int64_t tokens, void* stream) {
    if (tokens <= 0) return;
    if (!ab || !dt || !ssm_a || !gate || !beta) unsupported_kernel("invalid GDN gate arguments");
    const int heads = gdn_value_heads();
    const unsigned blocks = static_cast<unsigned>((tokens * heads + 255) / 256);
    gdn_gates_kernel<float><<<blocks, 256, 0, static_cast<hipStream_t>(stream)>>>(
        ab, dt, ssm_a, gate, beta, tokens, heads);
    check_kernel("gdn_gates");
}

void gdn_conv(float* history, const float* qkv, const float* conv_weights, float* h,
              int64_t tokens, void* stream) {
    if (tokens <= 0) return;
    if (!history || !qkv || !conv_weights || !h) unsupported_kernel("invalid FP32 GDN convolution arguments");
    const int channels = gdn_channels();
    gdn_conv_kernel<float><<<(channels + 255) / 256, 256, 0, static_cast<hipStream_t>(stream)>>>(
        history, qkv, conv_weights, h, tokens, channels);
    check_kernel("gdn_conv");
}

void gdn_conv(float* history, const uint16_t* qkv, const float* conv_weights, uint16_t* h,
              int64_t tokens, void* stream) {
    if (tokens <= 0) return;
    if (!history || !qkv || !conv_weights || !h) unsupported_kernel("invalid BF16 GDN convolution arguments");
    const int channels = gdn_channels();
    gdn_conv_kernel<uint16_t><<<(channels + 255) / 256, 256, 0, static_cast<hipStream_t>(stream)>>>(
        history, qkv, conv_weights, h, tokens, channels);
    check_kernel("gdn_conv");
}

uint64_t gdn_work_bytes(int64_t tokens) {
    (void)tokens;
    return 0;
}

void gdn_recurrence(float* state, const float* h, const float* gate, const float* beta, const float* z,
                    const float* gamma, float eps, void* work, float* output, uint16_t* output_half,
                    int64_t tokens, void* stream, GdnGate activation, float* output_float,
                    uint8_t* output_e4m3, float* output_e4m3_scale) {
    (void)work;
    gdn_recurrence_impl<float>(state, h, gate, beta, z, gamma, eps, output, output_half, tokens, stream,
                               activation, output_float, output_e4m3, output_e4m3_scale);
}

void gdn_recurrence_bf16(float* state, const uint16_t* h, const float* gate, const float* beta,
                         const uint16_t* z, const float* gamma, float eps, void* work, float* output,
                         int64_t tokens, void* stream, GdnGate activation, uint8_t* output_e4m3,
                         float* output_e4m3_scale, uint16_t* output_bf16, float* rowmax) {
    (void)work;
    gdn_recurrence_impl<uint16_t>(state, h, gate, beta, z, gamma, eps, output, nullptr, tokens, stream,
                                  activation, nullptr, output_e4m3, output_e4m3_scale, output_bf16, rowmax);
}

// The optimized HIP clustered GDN path is deliberately disabled on GFX900.
// WindowRecorder uses gdn_conv_l2_multi, gdn_ab_multi and gdn_step_norm_multi instead.
bool dec_gdn_rec_supported(int n_embd) {
    (void)n_embd;
    return false;
}

void dec_gdn_rec(const DecRecArgs& args, int tokens, void* stream) {
    if (tokens <= 0) return;
    if (args.nk != 0 || !args.state || !args.qkv || !args.conv_w || !args.x || !args.w_alpha ||
        !args.w_beta || !args.dt || !args.ssm_a || !args.z || !args.gamma || !args.h ||
        !args.gate || !args.beta || args.h_k <= 0 || args.h_v % args.h_k != 0) {
        unsupported_kernel("unsupported GDN head-split recurrence");
    }

    float* output = args.y ? args.y : args.h;
    const float* history = args.state + static_cast<size_t>(kState) * args.h_v * kState;
    gdn_conv_l2_multi(history, args.qkv, args.conv_w, args.h, args.C, 2 * args.h_k, args.eps, tokens, stream);
    gdn_ab_multi(args.x, args.w_alpha, args.w_beta, args.dt, args.ssm_a, args.gate, args.beta,
                 args.n_embd, args.h_v, tokens, stream);
    gdn_step_norm_multi(const_cast<float*>(args.state), args.h, args.C, args.gate, args.beta, args.z,
                        args.gamma, args.eps, output, args.h_k, args.h_v, tokens, nullptr, stream, 0);

    const int64_t output_elements = static_cast<int64_t>(tokens) * args.h_v * kState;
    if (args.y16) {
        copy_bf16_kernel<<<static_cast<unsigned>((output_elements + 255) / 256), 256, 0,
                           static_cast<hipStream_t>(stream)>>>(output, args.y16, output_elements);
    }
    if (args.yq) {
        native_quantize_q8_1(output, args.yq, args.h_v * kState, tokens, stream);
    }
    check_kernel("dec_gdn_rec");
}

void dec_gdn_rec_seg(const DecRecArgs& args, const SegRow* rows, size_t state_off, int n_rows,
                     int max_n, void* stream, const SegDst* dst, size_t off_c, size_t off_hv) {
    (void)args; (void)rows; (void)state_off; (void)n_rows; (void)max_n; (void)stream;
    (void)dst; (void)off_c; (void)off_hv;
    unsupported_kernel("dec_gdn_rec_seg");
}

void dec_gdn_rec_seg_split(const DecRecArgs& args, const SegRow* rows, size_t state_off, int n_rows,
                           int max_n, int n_tok, void* stream, const SegDst* dst, size_t off_c,
                           size_t off_hv, const float* gates) {
    (void)args; (void)rows; (void)state_off; (void)n_rows; (void)max_n; (void)n_tok;
    (void)stream; (void)dst; (void)off_c; (void)off_hv; (void)gates;
    unsupported_kernel("dec_gdn_rec_seg_split");
}

void dec_gdn_gates(const DecRecArgs& args, int tokens, float* gates, void* stream) {
    if (tokens <= 0) return;
    if (!gates) unsupported_kernel("invalid GDN gate output");
    gdn_ab_multi(args.x, args.w_alpha, args.w_beta, args.dt, args.ssm_a,
                 gates, gates + static_cast<size_t>(tokens) * args.h_v,
                 args.n_embd, args.h_v, tokens, stream);
}

void dec_gdn_rec_split(const DecRecArgs& args, int tokens, void* stream) {
    (void)args; (void)tokens; (void)stream;
    unsupported_kernel("dec_gdn_rec_split");
}

void dec_gdn_rec_norm(const DecRecArgs& args, int tokens, void* stream) {
    (void)args; (void)tokens; (void)stream;
    unsupported_kernel("dec_gdn_rec_norm");
}

}  // namespace basalt::models::museglimmer::kernels
