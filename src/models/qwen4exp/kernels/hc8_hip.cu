// src/models/qwen4exp/kernels/hc8_hip.cu - HIP implementation of the HC8 matrix registry and conversions.
#include "basalt/models/qwen4exp/kernels/hc_fused.hpp"
#include "basalt/kernels/bf16_bits.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <mutex>
#include <unordered_map>

#include "basalt/log.hpp"

namespace basalt::kernels {
namespace {

constexpr int kHc8Group = 32;
constexpr size_t kHc8ChunkBytes = (size_t) 32 << 20;
constexpr size_t kHc8Alignment = 256;

struct Hc8Copy {
    int8_t* q = nullptr;
    uint16_t* s = nullptr;
    size_t bytes = 0;
    int rows = 0;
    int cols = 0;
    int srow = 0;
    bool owned = false;
};

struct Hc8Chunk {
    uint8_t* base = nullptr;
    size_t remaining = 0;
};

std::mutex g_hc8_mutex;
std::unordered_map<const void*, Hc8Copy> g_hc8;
std::unordered_map<int, Hc8Chunk> g_hc8_chunks;
size_t g_hc8_total_bytes = 0;

hipError_t hc8_alloc_locked(void** out, size_t bytes) {
    if (out == nullptr || bytes == 0) return hipErrorInvalidValue;
    *out = nullptr;

    int device = -1;
    hipError_t status = hipGetDevice(&device);
    if (status != hipSuccess) return status;

    const size_t aligned = (bytes + kHc8Alignment - 1) & ~(kHc8Alignment - 1);
    Hc8Chunk& chunk = g_hc8_chunks[device];

    if (aligned > chunk.remaining) {
        if (aligned > kHc8ChunkBytes / 2) return hipMalloc(out, aligned);

        void* allocation = nullptr;
        status = hipMalloc(&allocation, kHc8ChunkBytes);
        if (status != hipSuccess) return status;
        chunk.base = static_cast<uint8_t*>(allocation);
        chunk.remaining = kHc8ChunkBytes;
    }

    *out = chunk.base;
    chunk.base += aligned;
    chunk.remaining -= aligned;
    return hipSuccess;
}

__global__ void hc8_quant_kernel(const uint16_t* __restrict__ weights, int64_t groups, int groups_per_row,
                                 int scales_per_row, int8_t* __restrict__ quantized,
                                 uint16_t* __restrict__ scales) {
    const int64_t group = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (group >= groups) return;

    float values[kHc8Group];
    float maximum = 0.0f;
#pragma unroll
    for (int i = 0; i < kHc8Group; ++i) {
        const uint32_t bits = (uint32_t) weights[group * kHc8Group + i] << 16;
        const float value = __uint_as_float(bits);
        values[i] = value;
        maximum = fmaxf(maximum, fabsf(value));
    }

    const __half half_scale = __float2half_rn(maximum / 127.0f);
    const float scale = __half2float(half_scale);
    scales[group / groups_per_row * scales_per_row + group % groups_per_row] = __half_as_ushort(half_scale);

#pragma unroll
    for (int i = 0; i < kHc8Group; ++i) {
        const float rounded = scale > 0.0f
            ? fminf(fmaxf(rintf(values[i] / scale), -127.0f), 127.0f)
            : 0.0f;
        quantized[group * kHc8Group + i] = (int8_t) rounded;
    }
}

__global__ void hc8_dequant_bf16_kernel(const int8_t* __restrict__ quantized,
                                       const uint16_t* __restrict__ scales, int cols, int scales_per_row,
                                       int64_t row0, int64_t elements, uint16_t* __restrict__ output) {
    const int64_t first = ((int64_t) blockIdx.x * blockDim.x + threadIdx.x) * 8;
    if (first >= elements) return;

    const int64_t row = row0 + first / cols;
    const int column = (int) (first % cols);
    const float scale = __half2float(__ushort_as_half(scales[row * scales_per_row + column / kHc8Group]));

#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int value = (int) quantized[row * cols + column + i];
        output[first + i] = bf16_from_f32((float) value * scale);
    }
}

bool hc8_make(const uint16_t* weights, int rows, int cols, Hc8Copy& copy) {
    if (weights == nullptr || rows <= 0 || cols <= 0 || cols % kHc8Group != 0) return false;

    const int64_t elements = (int64_t) rows * cols;
    if (elements <= 0 || (uint64_t) elements > (uint64_t) std::numeric_limits<size_t>::max()) return false;

    const int groups_per_row = cols / kHc8Group;
    const int scales_per_row = (groups_per_row + 7) & ~7;
    const size_t quantized_bytes = (size_t) elements;
    const size_t scale_bytes = (size_t) rows * (size_t) scales_per_row * sizeof(uint16_t);
    if (quantized_bytes > std::numeric_limits<size_t>::max() - scale_bytes) return false;

    copy = {};
    copy.rows = rows;
    copy.cols = cols;
    copy.srow = scales_per_row;
    copy.bytes = quantized_bytes + scale_bytes;

    void* allocation = nullptr;
    hipError_t status = hc8_alloc_locked(&allocation, copy.bytes);
    if (status != hipSuccess) {
        (void) hipGetLastError();
        basalt::log::error("basalt hc8", "cannot allocate an 8-bit copy (%zu bytes): %s",
                           copy.bytes, hipGetErrorString(status));
        return false;
    }

    copy.q = static_cast<int8_t*>(allocation);
    copy.s = reinterpret_cast<uint16_t*>(copy.q + quantized_bytes);

    status = hipMemset(copy.s, 0, scale_bytes);
    if (status != hipSuccess) {
        basalt::log::error("basalt hc8", "cannot clear scale storage: %s", hipGetErrorString(status));
        return false;
    }

    const int64_t groups = elements / kHc8Group;
    const uint64_t blocks = ((uint64_t) groups + 255u) / 256u;
    if (blocks == 0 || blocks > std::numeric_limits<unsigned>::max()) return false;

    hc8_quant_kernel<<<(unsigned) blocks, 256>>>(weights, groups, groups_per_row, scales_per_row, copy.q, copy.s);
    status = hipGetLastError();
    if (status == hipSuccess) status = hipDeviceSynchronize();
    if (status != hipSuccess) {
        basalt::log::error("basalt hc8", "HC8 quantization failed: %s", hipGetErrorString(status));
        return false;
    }
    return true;
}

void hc8_fatal(const char* operation, hipError_t status) {
    basalt::log::error("basalt hc8", "%s failed: %s", operation, hipGetErrorString(status));
    std::exit(1);
}

}  // namespace

bool hc8_enabled() { return true; }

void hc8_prepare(const uint16_t* weights, int rows, int cols) {
    if (weights == nullptr || rows <= 0 || cols <= 0 || cols % kHc8Group != 0) return;

    std::lock_guard<std::mutex> lock(g_hc8_mutex);
    if (g_hc8.find(weights) != g_hc8.end()) return;

    int device = -1;
    hipError_t status = hipGetDevice(&device);
    if (status != hipSuccess) {
        (void) hipGetLastError();
        return;
    }

    hipPointerAttribute_t attributes{};
    status = hipPointerGetAttributes(&attributes, weights);
    if (status != hipSuccess || attributes.type != hipMemoryTypeDevice || attributes.device != device) {
        (void) hipGetLastError();
        return;
    }

    Hc8Copy copy;
    if (!hc8_make(weights, rows, cols, copy)) return;
    g_hc8.emplace(weights, copy);
    g_hc8_total_bytes += copy.bytes;
}

const void* hc8_adopt(const uint16_t* weights, int rows, int cols) {
    if (weights == nullptr || rows <= 0 || cols <= 0 || cols % kHc8Group != 0) return nullptr;

    std::lock_guard<std::mutex> lock(g_hc8_mutex);
    Hc8Copy copy;
    if (!hc8_make(weights, rows, cols, copy)) return nullptr;
    copy.owned = true;

    const void* key = copy.q;
    g_hc8.emplace(key, copy);
    g_hc8_total_bytes += copy.bytes;
    return key;
}

const void* hc8_register(const uint16_t* weights, int rows, int cols, int8_t** quantized, uint16_t** scales) {
    if (quantized != nullptr) *quantized = nullptr;
    if (scales != nullptr) *scales = nullptr;
    if (rows <= 0 || cols <= 0 || cols % kHc8Group != 0) return nullptr;

    std::lock_guard<std::mutex> lock(g_hc8_mutex);
    if (weights != nullptr && g_hc8.find(weights) != g_hc8.end()) return weights;

    const int64_t elements = (int64_t) rows * cols;
    const int groups_per_row = cols / kHc8Group;
    const int scales_per_row = (groups_per_row + 7) & ~7;
    const size_t quantized_bytes = (size_t) elements;
    const size_t scale_bytes = (size_t) rows * (size_t) scales_per_row * sizeof(uint16_t);
    if (elements <= 0 || quantized_bytes > std::numeric_limits<size_t>::max() - scale_bytes) return nullptr;

    Hc8Copy copy;
    copy.rows = rows;
    copy.cols = cols;
    copy.srow = scales_per_row;
    copy.bytes = quantized_bytes + scale_bytes;
    copy.owned = weights == nullptr;

    void* allocation = nullptr;
    const hipError_t status = hc8_alloc_locked(&allocation, copy.bytes);
    if (status != hipSuccess) {
        (void) hipGetLastError();
        basalt::log::error("basalt hc8", "cannot allocate registered copy (%zu bytes): %s",
                           copy.bytes, hipGetErrorString(status));
        return nullptr;
    }

    copy.q = static_cast<int8_t*>(allocation);
    copy.s = reinterpret_cast<uint16_t*>(copy.q + quantized_bytes);
    const void* key = weights != nullptr ? static_cast<const void*>(weights) : static_cast<const void*>(copy.q);
    g_hc8.emplace(key, copy);
    g_hc8_total_bytes += copy.bytes;

    if (quantized != nullptr) *quantized = copy.q;
    if (scales != nullptr) *scales = copy.s;
    return key;
}

bool hc8_lookup(const void* weights, const int8_t** quantized, const uint16_t** scales, size_t* bytes) {
    if (quantized != nullptr) *quantized = nullptr;
    if (scales != nullptr) *scales = nullptr;
    if (bytes != nullptr) *bytes = 0;

    std::lock_guard<std::mutex> lock(g_hc8_mutex);
    const auto it = g_hc8.find(weights);
    if (it == g_hc8.end()) return false;

    if (quantized != nullptr) *quantized = it->second.q;
    if (scales != nullptr) *scales = it->second.s;
    if (bytes != nullptr) *bytes = it->second.bytes;
    return true;
}

size_t hc8_bytes() {
    std::lock_guard<std::mutex> lock(g_hc8_mutex);
    return g_hc8_total_bytes;
}

bool hc8_only() { return true; }

bool hc8_view(const void* weights, Hc8View& view) {
    view = {};
    std::lock_guard<std::mutex> lock(g_hc8_mutex);
    const auto it = g_hc8.find(weights);
    if (it == g_hc8.end()) return false;

    const Hc8Copy& copy = it->second;
    view.q = copy.q;
    view.s = copy.s;
    view.rows = copy.rows;
    view.cols = copy.cols;
    view.srow = copy.srow;
    view.bytes = copy.bytes;
    view.owned = copy.owned;
    return true;
}

void hc8_dequant_bf16(const Hc8View& view, int64_t row0, int64_t rows, uint16_t* output, void* stream) {
    if (rows <= 0) return;
    if (view.q == nullptr || view.s == nullptr || output == nullptr || view.cols <= 0 ||
        view.cols % 8 != 0 || row0 < 0 || rows < 0 || row0 + rows > view.rows) {
        basalt::log::error("basalt hc8", "invalid dequantization range (%lld + %lld rows, shape %d x %d)",
                           (long long) row0, (long long) rows, view.rows, view.cols);
        std::exit(1);
    }

    const int64_t elements = rows * (int64_t) view.cols;
    const int64_t units = elements / 8;
    const uint64_t blocks = ((uint64_t) units + 255u) / 256u;
    if (blocks == 0 || blocks > std::numeric_limits<unsigned>::max()) return;

    hc8_dequant_bf16_kernel<<<(unsigned) blocks, 256, 0, (hipStream_t) stream>>>(
        view.q, view.s, view.cols, view.srow, row0, elements, output);
    const hipError_t status = hipGetLastError();
    if (status != hipSuccess) hc8_fatal("dequantize", status);
}

void hc_fused_init() {}
bool hc_fused_supported() { return false; }
void hc_fused_read(const HcFusedArgs&, void*) {
    basalt::log::error("basalt hc8", "hc_fused_read is not implemented for GFX900");
    std::exit(1);
}
void hc_fused_set_debug(unsigned long long*) {}
void hc_test_hold_sms(int, int*, int*, void*) {}

}  // namespace basalt::kernels
