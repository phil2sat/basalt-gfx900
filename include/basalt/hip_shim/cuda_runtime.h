// include/basalt/hip_shim/cuda_runtime.h - CUDA runtime/device compatibility shim for ROCm/HIP builds.
#pragma once

#if !defined(__HIP_PLATFORM_AMD__)
#define __HIP_PLATFORM_AMD__ 1
#endif

#if defined(BASALT_HIP_GFX900) && !defined(HIP_DISABLE_WARP_SYNC_BUILTINS)
#define HIP_DISABLE_WARP_SYNC_BUILTINS 1
#endif
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

#if defined(BASALT_HIP_GFX900)
#ifdef warpSize
#undef warpSize
#endif
#define warpSize 32
#endif
#ifdef __noinline__
#undef __noinline__
#endif

#include <cstdint>
#include <cstdlib>
#include <type_traits>
#include <utility>

// Types
// Keep CUDA status values in a distinct enum: HIP marks hipError_t itself
// nodiscard, which would leak HIP-only diagnostics into CUDA-compatible code.
enum cudaError_t : int {
    cudaSuccess = static_cast<int>(hipSuccess),
    cudaErrorNotReady = static_cast<int>(hipErrorNotReady),
    cudaErrorInvalidDevice = static_cast<int>(hipErrorInvalidDevice),
    cudaErrorInvalidValue = static_cast<int>(hipErrorInvalidValue),
    cudaErrorMemoryAllocation = static_cast<int>(hipErrorMemoryAllocation),
    cudaErrorPeerAccessAlreadyEnabled = static_cast<int>(hipErrorPeerAccessAlreadyEnabled)
};
using cudaStream_t = hipStream_t;
using cudaEvent_t = hipEvent_t;
using cudaGraph_t = hipGraph_t;
using cudaGraphExec_t = hipGraphExec_t;
using cudaDeviceProp = hipDeviceProp_t;
using cudaFuncAttributes = hipFuncAttributes;
using cudaPointerAttributes = hipPointerAttribute_t;
using cudaMemcpyKind = hipMemcpyKind;
using cudaDeviceAttr = hipDeviceAttribute_t;
using cudaFuncAttribute = hipFuncAttribute;
using cudaStreamCaptureStatus = hipStreamCaptureStatus;
using cudaFunction_t = hipFunction_t;

// Memcpy kinds
#define cudaMemcpyHostToDevice hipMemcpyHostToDevice
#define cudaMemcpyDeviceToHost hipMemcpyDeviceToHost
#define cudaMemcpyDeviceToDevice hipMemcpyDeviceToDevice
#define cudaMemcpyDefault hipMemcpyDefault
#define cudaGraphInstantiateFlagUseNodePriority hipGraphInstantiateFlagUseNodePriority

// Stream / event / allocation / capture / pointer flags
#define cudaStreamNonBlocking hipStreamNonBlocking
#define cudaStreamLegacy hipStreamLegacy
#define cudaStreamDefault hipStreamDefault
#define cudaEventDisableTiming hipEventDisableTiming
#define cudaEventRecordDefault hipEventRecordDefault
#define cudaEventRecordExternal hipEventRecordExternal
#define cudaHostAllocDefault hipHostMallocDefault
#define cudaHostAllocMapped hipHostMallocMapped
#define cudaHostAllocPortable hipHostMallocPortable
#define cudaHostRegisterMapped hipHostRegisterMapped
#define cudaHostRegisterPortable hipHostRegisterPortable
#define cudaMemoryTypeHost hipMemoryTypeHost
#define cudaMemoryTypeDevice hipMemoryTypeDevice
#define cudaStreamCaptureModeThreadLocal hipStreamCaptureModeThreadLocal
#define cudaStreamCaptureModeRelaxed hipStreamCaptureModeRelaxed
#define cudaStreamCaptureStatusNone hipStreamCaptureStatusNone
#define cudaStreamCaptureStatusActive hipStreamCaptureStatusActive
#define cudaDeviceScheduleSpin hipDeviceScheduleSpin
#define cudaDeviceMapHost hipDeviceMapHost
#define cudaFuncAttributeMaxDynamicSharedMemorySize hipFuncAttributeMaxDynamicSharedMemorySize
#define cudaFuncAttributePreferredSharedMemoryCarveout hipFuncAttributePreferredSharedMemoryCarveout

// Device attributes
#define cudaDevAttrComputeCapabilityMajor hipDeviceAttributeComputeCapabilityMajor
#define cudaDevAttrComputeCapabilityMinor hipDeviceAttributeComputeCapabilityMinor
#define cudaDevAttrL2CacheSize hipDeviceAttributeL2CacheSize
#define cudaDevAttrMultiProcessorCount hipDeviceAttributeMultiprocessorCount
#define cudaDevAttrMaxSharedMemoryPerMultiprocessor hipDeviceAttributeMaxSharedMemoryPerMultiprocessor
#define cudaDevAttrMaxSharedMemoryPerBlock hipDeviceAttributeMaxSharedMemoryPerBlock
#define cudaDevAttrGlobalMemoryBusWidth hipDeviceAttributeMemoryBusWidth
#define cudaDevAttrMemoryClockRate hipDeviceAttributeMemoryClockRate
#define cudaDevAttrReservedSharedMemoryPerBlock hipDeviceAttributeReservedSharedMemPerBlock
#define cudaDevAttrMaxSharedMemoryPerBlockOptin hipDeviceAttributeSharedMemPerBlockOptin
#define cudaDevAttrWallClockRate hipDeviceAttributeWallClockRate
#define cudaDevAttrWarpSize hipDeviceAttributeWarpSize
#define cudaDevAttrIntegrated hipDeviceAttributeIntegrated

#ifndef __grid_constant__
#define __grid_constant__
#endif

// Runtime API adapters.
// HIP marks many runtime functions [[nodiscard]], while CUDA's corresponding
// runtime functions are routinely used in best-effort cleanup paths without
// consuming their status. These forwarding functions consume the HIP call's
// annotated result at this compatibility boundary and preserve the original
// CUDA return type and call-site behavior. Errors remain available to callers
// that explicitly check or propagate the returned cudaError_t.
#define BASALT_HIP_RUNTIME_WRAPPER(cuda_name, hip_name)                                                   \
    template <typename... Args>                                                                           \
    inline cudaError_t cuda_name(Args&&... args)                                                          \
        noexcept(noexcept(hip_name(std::forward<Args>(args)...))) {                                       \
        return static_cast<cudaError_t>(hip_name(std::forward<Args>(args)...));                            \
    }

BASALT_HIP_RUNTIME_WRAPPER(cudaMalloc, hipMalloc)
BASALT_HIP_RUNTIME_WRAPPER(cudaFree, hipFree)
BASALT_HIP_RUNTIME_WRAPPER(cudaMallocHost, hipHostMalloc)
BASALT_HIP_RUNTIME_WRAPPER(cudaHostAlloc, hipHostMalloc)
BASALT_HIP_RUNTIME_WRAPPER(cudaFreeHost, hipHostFree)
BASALT_HIP_RUNTIME_WRAPPER(cudaHostRegister, hipHostRegister)
BASALT_HIP_RUNTIME_WRAPPER(cudaHostUnregister, hipHostUnregister)
BASALT_HIP_RUNTIME_WRAPPER(cudaHostGetDevicePointer, hipHostGetDevicePointer)
BASALT_HIP_RUNTIME_WRAPPER(cudaMemGetInfo, hipMemGetInfo)
BASALT_HIP_RUNTIME_WRAPPER(cudaMemcpy, hipMemcpy)
// CUDA accepts integer literal zero as a null stream. HIP's C++ API takes
// hipStream_t directly, so the generic forwarding wrapper cannot preserve
// that null-pointer-constant conversion.
inline cudaError_t cudaMemcpyAsync(void* dst, const void* src, size_t count,
                                   cudaMemcpyKind kind, cudaStream_t stream = nullptr) {
    return static_cast<cudaError_t>(hipMemcpyAsync(dst, src, count, kind, stream));
}
template <typename Stream,
          typename std::enable_if<std::is_integral<typename std::decay<Stream>::type>::value, int>::type = 0>
inline cudaError_t cudaMemcpyAsync(void* dst, const void* src, size_t count,
                                   cudaMemcpyKind kind, Stream stream) {
    if (stream != 0) return cudaErrorInvalidValue;
    return static_cast<cudaError_t>(hipMemcpyAsync(dst, src, count, kind, nullptr));
}
BASALT_HIP_RUNTIME_WRAPPER(cudaMemcpyPeer, hipMemcpyPeer)
BASALT_HIP_RUNTIME_WRAPPER(cudaMemcpyToSymbol, hipMemcpyToSymbol)
BASALT_HIP_RUNTIME_WRAPPER(cudaGetSymbolAddress, hipGetSymbolAddress)
BASALT_HIP_RUNTIME_WRAPPER(cudaMemcpy2DAsync, hipMemcpy2DAsync)
BASALT_HIP_RUNTIME_WRAPPER(cudaMemcpyPeerAsync, hipMemcpyPeerAsync)
BASALT_HIP_RUNTIME_WRAPPER(cudaMemset, hipMemset)
BASALT_HIP_RUNTIME_WRAPPER(cudaMemsetAsync, hipMemsetAsync)
BASALT_HIP_RUNTIME_WRAPPER(cudaGetDevice, hipGetDevice)
BASALT_HIP_RUNTIME_WRAPPER(cudaSetDevice, hipSetDevice)
BASALT_HIP_RUNTIME_WRAPPER(cudaGetDeviceCount, hipGetDeviceCount)
BASALT_HIP_RUNTIME_WRAPPER(cudaGetDeviceProperties, hipGetDeviceProperties)
BASALT_HIP_RUNTIME_WRAPPER(cudaDeviceGetAttribute, hipDeviceGetAttribute)
BASALT_HIP_RUNTIME_WRAPPER(cudaDeviceGetPCIBusId, hipDeviceGetPCIBusId)
BASALT_HIP_RUNTIME_WRAPPER(cudaDeviceCanAccessPeer, hipDeviceCanAccessPeer)
BASALT_HIP_RUNTIME_WRAPPER(cudaDeviceEnablePeerAccess, hipDeviceEnablePeerAccess)
BASALT_HIP_RUNTIME_WRAPPER(cudaDeviceGetStreamPriorityRange, hipDeviceGetStreamPriorityRange)
BASALT_HIP_RUNTIME_WRAPPER(cudaDeviceSynchronize, hipDeviceSynchronize)
BASALT_HIP_RUNTIME_WRAPPER(cudaStreamCreate, hipStreamCreate)
BASALT_HIP_RUNTIME_WRAPPER(cudaStreamCreateWithFlags, hipStreamCreateWithFlags)
BASALT_HIP_RUNTIME_WRAPPER(cudaStreamCreateWithPriority, hipStreamCreateWithPriority)
BASALT_HIP_RUNTIME_WRAPPER(cudaStreamDestroy, hipStreamDestroy)
BASALT_HIP_RUNTIME_WRAPPER(cudaStreamSynchronize, hipStreamSynchronize)
BASALT_HIP_RUNTIME_WRAPPER(cudaStreamQuery, hipStreamQuery)
BASALT_HIP_RUNTIME_WRAPPER(cudaStreamWaitEvent, hipStreamWaitEvent)
BASALT_HIP_RUNTIME_WRAPPER(cudaStreamBeginCapture, hipStreamBeginCapture)
BASALT_HIP_RUNTIME_WRAPPER(cudaStreamEndCapture, hipStreamEndCapture)
BASALT_HIP_RUNTIME_WRAPPER(cudaStreamIsCapturing, hipStreamIsCapturing)
BASALT_HIP_RUNTIME_WRAPPER(cudaEventCreate, hipEventCreate)
BASALT_HIP_RUNTIME_WRAPPER(cudaEventCreateWithFlags, hipEventCreateWithFlags)
BASALT_HIP_RUNTIME_WRAPPER(cudaEventDestroy, hipEventDestroy)
BASALT_HIP_RUNTIME_WRAPPER(cudaEventRecord, hipEventRecord)
BASALT_HIP_RUNTIME_WRAPPER(cudaEventRecordWithFlags, hipEventRecordWithFlags)
BASALT_HIP_RUNTIME_WRAPPER(cudaEventSynchronize, hipEventSynchronize)
BASALT_HIP_RUNTIME_WRAPPER(cudaEventQuery, hipEventQuery)
BASALT_HIP_RUNTIME_WRAPPER(cudaEventElapsedTime, hipEventElapsedTime)
BASALT_HIP_RUNTIME_WRAPPER(cudaGraphDestroy, hipGraphDestroy)
BASALT_HIP_RUNTIME_WRAPPER(cudaGraphExecDestroy, hipGraphExecDestroy)
BASALT_HIP_RUNTIME_WRAPPER(cudaGraphGetNodes, hipGraphGetNodes)
BASALT_HIP_RUNTIME_WRAPPER(cudaGraphInstantiateWithFlags, hipGraphInstantiateWithFlags)
BASALT_HIP_RUNTIME_WRAPPER(cudaGraphLaunch, hipGraphLaunch)
BASALT_HIP_RUNTIME_WRAPPER(cudaGraphUpload, hipGraphUpload)
BASALT_HIP_RUNTIME_WRAPPER(cudaLaunchKernel, hipLaunchKernel)
BASALT_HIP_RUNTIME_WRAPPER(cudaLaunchHostFunc, hipLaunchHostFunc)
BASALT_HIP_RUNTIME_WRAPPER(cudaLaunchCooperativeKernel, hipLaunchCooperativeKernel)
BASALT_HIP_RUNTIME_WRAPPER(cudaPointerGetAttributes, hipPointerGetAttributes)
BASALT_HIP_RUNTIME_WRAPPER(cudaDriverGetVersion, hipDriverGetVersion)
BASALT_HIP_RUNTIME_WRAPPER(cudaRuntimeGetVersion, hipRuntimeGetVersion)
BASALT_HIP_RUNTIME_WRAPPER(cudaGetLastError, hipGetLastError)
BASALT_HIP_RUNTIME_WRAPPER(cudaPeekAtLastError, hipPeekAtLastError)
inline const char* cudaGetErrorString(cudaError_t error) {
    return hipGetErrorString(static_cast<hipError_t>(error));
}

inline cudaError_t cudaGraphInstantiate(cudaGraphExec_t* exec, cudaGraph_t graph, unsigned long long flags = 0) {
    return static_cast<cudaError_t>(hipGraphInstantiateWithFlags(exec, graph, flags));
}
inline cudaError_t cudaGraphInstantiate(cudaGraphExec_t* exec, cudaGraph_t graph, hipGraphNode_t* errNode,
                                        char* logBuffer, size_t bufferSize) {
    return static_cast<cudaError_t>(hipGraphInstantiate(exec, graph, errNode, logBuffer, bufferSize));
}
template <typename F>
inline cudaError_t cudaFuncGetAttributes(cudaFuncAttributes* attr, F func) {
    return static_cast<cudaError_t>(hipFuncGetAttributes(attr, reinterpret_cast<const void*>(func)));
}
template <typename F>
inline cudaError_t cudaFuncSetAttribute(F func, cudaFuncAttribute attr, int value) {
    return static_cast<cudaError_t>(hipFuncSetAttribute(reinterpret_cast<const void*>(func), attr, value));
}
template <typename F>
inline cudaError_t cudaOccupancyMaxActiveBlocksPerMultiprocessor(int* numBlocks, F func, int blockSize,
                                                                 size_t dynamicSMemSize) {
    return static_cast<cudaError_t>(hipOccupancyMaxActiveBlocksPerMultiprocessor(
        numBlocks, reinterpret_cast<const void*>(func), blockSize, dynamicSMemSize));
}

#undef BASALT_HIP_RUNTIME_WRAPPER

inline cudaError_t cudaInitDevice(int device, unsigned int /*deviceFlags*/, unsigned int /*flags*/) {
    int prev = 0;
    const cudaError_t g = cudaGetDevice(&prev);
    const cudaError_t e = cudaSetDevice(device);
    if (e != cudaSuccess) return e;
    void* p = nullptr;
    const cudaError_t f = cudaFree(p);
    if (g == cudaSuccess && prev != device) (void) cudaSetDevice(prev);
    return f;
}

#if defined(__HIPCC__) || defined(__HIP_DEVICE_COMPILE__)
// GFX900 has no native 4-byte dot instruction. Use the GCN5 byte-select multiply sequence
// used by llama.cpp's HIP backend; RDNA4 uses sudot4 instead.
__device__ __forceinline__ int __dp4a(int a, int b, int c) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    return __builtin_amdgcn_sudot4(true, a, true, b, c, false);
#elif defined(__gfx900__)
    int tmp1;
    int tmp2;
    asm volatile(
        "v_mul_i32_i24 %1, sext(%3), sext(%4) dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:BYTE_0 src1_sel:BYTE_0\n"
        "v_mul_i32_i24 %2, sext(%3), sext(%4) dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:BYTE_1 src1_sel:BYTE_1\n"
        "v_add3_u32 %0, %1, %2, %0\n"
        "v_mul_i32_i24 %1, sext(%3), sext(%4) dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:BYTE_2 src1_sel:BYTE_2\n"
        "v_mul_i32_i24 %2, sext(%3), sext(%4) dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:BYTE_3 src1_sel:BYTE_3\n"
        "v_add3_u32 %0, %1, %2, %0\n"
        : "+v"(c), "=&v"(tmp1), "=&v"(tmp2)
        : "v"(a), "v"(b));
    return c;
#else
    int res = c;
    for (int i = 0; i < 4; ++i) {
        const int8_t sa = static_cast<int8_t>((a >> (8 * i)) & 0xff);
        const int8_t sb = static_cast<int8_t>((b >> (8 * i)) & 0xff);
        res += static_cast<int>(sa) * static_cast<int>(sb);
    }
    return res;
#endif
}

// The unsigned CUDA overload accumulates four unsigned byte products. Keep it
// separate from the signed overload so byte magnitudes of 128 remain positive.
__device__ __forceinline__ unsigned int __dp4a(unsigned int a, unsigned int b, unsigned int c) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    return __builtin_amdgcn_sudot4(false, a, false, b, c, false);
#else
    unsigned int result = c;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const unsigned int av = (a >> (8 * i)) & 0xffu;
        const unsigned int bv = (b >> (8 * i)) & 0xffu;
        result += av * bv;
    }
    return result;
#endif
}

// CUDA __vabs4 returns four unsigned byte magnitudes. In particular,
// abs(-128) is 128 (0x80), not the saturated signed value 127.
__device__ __forceinline__ unsigned int basalt_vabs4(unsigned int value) {
    unsigned int result = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        int lane = static_cast<int>((value >> (8 * i)) & 0xffu);
        if ((lane & 0x80) != 0) lane -= 0x100;
        const unsigned int magnitude = static_cast<unsigned int>(lane < 0 ? -lane : lane);
        result |= (magnitude & 0xffu) << (8 * i);
    }
    return result;
}
#define __vabs4 basalt_vabs4

// CUDA __byte_perm uses the low three selector bits as a byte index and bit 3 for sign extension.
// GFX900 maps ordinary byte selection to v_perm_b32; sign-extended selectors use the scalar equivalent.
// Newer ROCm releases (TheRock / ROCm 7.x) already declare a `__device__ static inline __byte_perm` in
// amd_device_functions.h, so a second definition under the same name is a redefinition error. The implementation
// lives under a private name and every later `__byte_perm` call in basalt code is redirected to it by the macro below.
__device__ __forceinline__ uint32_t basalt_byte_perm(uint32_t x, uint32_t y, uint32_t selector) {
#if defined(__HIP_DEVICE_COMPILE__)
    if ((selector & 0x8888u) == 0u) {
        const uint32_t control = (selector & 0x0007u) |
                                 ((selector & 0x0070u) << 4) |
                                 ((selector & 0x0700u) << 8) |
                                 ((selector & 0x7000u) << 12);
        return __builtin_amdgcn_perm(y, x, control);
    }
#endif
    uint32_t result = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const unsigned select = (selector >> (4 * i)) & 0x0fu;
        const unsigned index = select & 7u;
        const uint32_t source = index < 4u ? x : y;
        const uint32_t value = (source >> (8 * (index & 3u))) & 0xffu;
        const uint32_t output = (select & 8u) != 0u ? ((value & 0x80u) != 0u ? 0xffu : 0u) : value;
        result |= output << (8 * i);
    }
    return result;
}
#define __byte_perm basalt_byte_perm

template <typename T, typename std::enable_if<!std::is_same<T, __half>::value && !std::is_same<T, __half2>::value, int>::type = 0>
__device__ __forceinline__ T __ldcg(const T* ptr) {
#if defined(__HIP_DEVICE_COMPILE__)
    if constexpr (sizeof(T) == 4 && alignof(T) >= 4) {
        return __builtin_bit_cast(T, __scoped_atomic_load_n(reinterpret_cast<const uint32_t*>(ptr), __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE));
    } else if constexpr (sizeof(T) == 8 && alignof(T) >= 8) {
        return __builtin_bit_cast(T, __scoped_atomic_load_n(reinterpret_cast<const uint64_t*>(ptr), __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE));
    } else if constexpr (sizeof(T) == 2 && alignof(T) >= 2) {
        return __builtin_bit_cast(T, __scoped_atomic_load_n(reinterpret_cast<const uint16_t*>(ptr), __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE));
    } else if constexpr (sizeof(T) == 1) {
        return __builtin_bit_cast(T, __scoped_atomic_load_n(reinterpret_cast<const uint8_t*>(ptr), __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE));
    }
#endif
    return *ptr;
}

// CUDA's __ldcv requests a cache-bypassing global load. AMD HIP has no equivalent cache
// operator; volatile scalar loads preserve the required re-read behavior.
template <typename T>
__device__ __forceinline__ T __ldcv(const T* ptr) {
    const volatile uint32_t* const words = reinterpret_cast<const volatile uint32_t*>(ptr);
    if constexpr (sizeof(T) == 16 && alignof(T) >= 16) {
        const uint4 bits = make_uint4(words[0], words[1], words[2], words[3]);
        return __builtin_bit_cast(T, bits);
    } else if constexpr (sizeof(T) == 8 && alignof(T) >= 8) {
        const uint64_t bits = *reinterpret_cast<const volatile uint64_t*>(ptr);
        return __builtin_bit_cast(T, bits);
    } else if constexpr (sizeof(T) == 4 && alignof(T) >= 4) {
        const uint32_t bits = *reinterpret_cast<const volatile uint32_t*>(ptr);
        return __builtin_bit_cast(T, bits);
    } else if constexpr (sizeof(T) == 2 && alignof(T) >= 2) {
        const uint16_t bits = *reinterpret_cast<const volatile uint16_t*>(ptr);
        return __builtin_bit_cast(T, bits);
    } else if constexpr (sizeof(T) == 1) {
        const uint8_t bits = *reinterpret_cast<const volatile uint8_t*>(ptr);
        return __builtin_bit_cast(T, bits);
    } else {
        static_assert(sizeof(T) <= 16, "HIP __ldcv supports scalar and 128-bit trivially copyable values");
        return *ptr;
    }
}

template <typename T, typename std::enable_if<!std::is_same<T, __half>::value && !std::is_same<T, __half2>::value, int>::type = 0>
__device__ __forceinline__ T __ldcs(const T* ptr) {
    return *ptr;
}

__device__ __forceinline__ unsigned int __vcmpne4(unsigned int a, unsigned int b) {
    unsigned int res = 0u;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        if (((a >> (8 * i)) & 0xffu) != ((b >> (8 * i)) & 0xffu)) res |= 0xffu << (8 * i);
    }
    return res;
}

__device__ __forceinline__ unsigned int __vadd4(unsigned int a, unsigned int b) {
    const unsigned int lo = ((a & 0x00ff00ffu) + (b & 0x00ff00ffu)) & 0x00ff00ffu;
    const unsigned int hi = ((a & 0xff00ff00u) + (b & 0xff00ff00u)) & 0xff00ff00u;
    return lo | hi;
}

__device__ __forceinline__ unsigned int __vsub4(unsigned int a, unsigned int b) {
    unsigned int res = 0u;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const unsigned int d = (((a >> (8 * i)) & 0xffu) - ((b >> (8 * i)) & 0xffu)) & 0xffu;
        res |= d << (8 * i);
    }
    return res;
}

__device__ __forceinline__ int __vsubss4(int a, int b) {
    unsigned int res = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int va = static_cast<int8_t>((a >> (8 * i)) & 0xff);
        const int vb = static_cast<int8_t>((b >> (8 * i)) & 0xff);
        int d = va - vb;
        d = d > 127 ? 127 : (d < -128 ? -128 : d);
        res |= (static_cast<unsigned int>(d) & 0xffu) << (8 * i);
    }
    return static_cast<int>(res);
}

__device__ __forceinline__ void __nanosleep(unsigned int /*ns*/) {
#if defined(__HIP_DEVICE_COMPILE__)
    __builtin_amdgcn_s_sleep(1);
#endif
}

__device__ __forceinline__ void __trap() {
#if defined(__HIP_DEVICE_COMPILE__)
    __builtin_trap();
#else
    abort();
#endif
}

#if defined(BASALT_HIP_GFX900)
// CUDA-style 32-lane logical warps are mapped onto the two halves of each physical wave64.
#define BASALT_HIP_SHFL_WIDTH(...) BASALT_HIP_SHFL_WIDTH_I(dummy, ##__VA_ARGS__, BASALT_HIP_SHFL_WIDTH_GIVEN, BASALT_HIP_SHFL_WIDTH_DEFAULT)(__VA_ARGS__)
#define BASALT_HIP_SHFL_WIDTH_I(d, a, b, ...) b
#define BASALT_HIP_SHFL_WIDTH_GIVEN(w) (w)
#define BASALT_HIP_SHFL_WIDTH_DEFAULT(...) 32
#define __shfl_sync(mask, var, lane, ...) __shfl(var, lane, BASALT_HIP_SHFL_WIDTH(__VA_ARGS__))
#define __shfl_up_sync(mask, var, delta, ...) __shfl_up(var, delta, BASALT_HIP_SHFL_WIDTH(__VA_ARGS__))
#define __shfl_down_sync(mask, var, delta, ...) __shfl_down(var, delta, BASALT_HIP_SHFL_WIDTH(__VA_ARGS__))
#define __shfl_xor_sync(mask, var, lane_mask, ...) __shfl_xor(var, lane_mask, BASALT_HIP_SHFL_WIDTH(__VA_ARGS__))
__device__ __forceinline__ unsigned int _basalt_wave32_ballot(unsigned long long mask, int predicate) {
    const unsigned long long bits = __ballot(predicate);
    const unsigned int ballot = static_cast<unsigned int>(bits >> (__lane_id() & 32u));
    return ballot & static_cast<unsigned int>(mask);
}
__device__ __forceinline__ int _basalt_wave32_all(unsigned long long mask, int predicate) {
    const unsigned int active = _basalt_wave32_ballot(mask, 1);
    const unsigned int voted = _basalt_wave32_ballot(mask, predicate);
    return voted == active;
}
__device__ __forceinline__ int _basalt_wave32_any(unsigned long long mask, int predicate) {
    return _basalt_wave32_ballot(mask, predicate) != 0;
}
template <typename T>
__device__ __forceinline__ unsigned long long _basalt_wave32_match_any(unsigned long long mask, T value) {
    const unsigned int active = static_cast<unsigned int>(mask);
    const unsigned int lane = __lane_id() & 31u;
    if ((active & (1u << lane)) == 0) return 0;
    unsigned int peers = 0;
#pragma unroll
    for (int i = 0; i < 32; ++i) {
        const T other = __shfl(value, i, 32);
        if (other == value && (active & (1u << i))) peers |= 1u << i;
    }
    return peers;
}
#define __ballot_sync(mask, predicate) _basalt_wave32_ballot(static_cast<unsigned long long>(mask), predicate)
#define __all_sync(mask, predicate) _basalt_wave32_all(static_cast<unsigned long long>(mask), predicate)
#define __any_sync(mask, predicate) _basalt_wave32_any(static_cast<unsigned long long>(mask), predicate)
#define __match_any_sync(mask, value) _basalt_wave32_match_any(static_cast<unsigned long long>(mask), value)
#define __activemask() _basalt_wave32_ballot(~0ull, 1)
__device__ __forceinline__ void _basalt_wave_sync() {
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront");
    __builtin_amdgcn_wave_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront");
}
#define __syncwarp(...) _basalt_wave_sync()
#else
template <typename MaskT, typename T>
__device__ __forceinline__ T _basalt_shfl_sync(MaskT mask, T var, int srcLane, int width = warpSize) {
    return ::__shfl_sync(static_cast<unsigned long long>(mask), var, srcLane, width);
}
template <typename MaskT, typename T>
__device__ __forceinline__ T _basalt_shfl_up_sync(MaskT mask, T var, unsigned int delta, int width = warpSize) {
    return ::__shfl_up_sync(static_cast<unsigned long long>(mask), var, delta, width);
}
template <typename MaskT, typename T>
__device__ __forceinline__ T _basalt_shfl_down_sync(MaskT mask, T var, unsigned int delta, int width = warpSize) {
    return ::__shfl_down_sync(static_cast<unsigned long long>(mask), var, delta, width);
}
template <typename MaskT, typename T>
__device__ __forceinline__ T _basalt_shfl_xor_sync(MaskT mask, T var, int laneMask, int width = warpSize) {
    return ::__shfl_xor_sync(static_cast<unsigned long long>(mask), var, laneMask, width);
}
template <typename MaskT>
__device__ __forceinline__ unsigned long long _basalt_ballot_sync(MaskT mask, int predicate) {
    return ::__ballot_sync(static_cast<unsigned long long>(mask), predicate);
}
template <typename MaskT>
__device__ __forceinline__ int _basalt_all_sync(MaskT mask, int predicate) {
    return ::__all_sync(static_cast<unsigned long long>(mask), predicate);
}
template <typename MaskT>
__device__ __forceinline__ int _basalt_any_sync(MaskT mask, int predicate) {
    return ::__any_sync(static_cast<unsigned long long>(mask), predicate);
}
template <typename MaskT, typename T>
__device__ __forceinline__ unsigned long long _basalt_match_any_sync(MaskT mask, T value) {
    return ::__match_any_sync(static_cast<unsigned long long>(mask), value);
}
#define __shfl_sync _basalt_shfl_sync
#define __shfl_up_sync _basalt_shfl_up_sync
#define __shfl_down_sync _basalt_shfl_down_sync
#define __shfl_xor_sync _basalt_shfl_xor_sync
#define __ballot_sync _basalt_ballot_sync
#define __all_sync _basalt_all_sync
#define __any_sync _basalt_any_sync
#define __match_any_sync _basalt_match_any_sync
#endif
#endif
