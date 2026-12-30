#if !defined(__HIPCC__) && !defined(__HIP_DEVICE_COMPILE__)
// Host translation units (the parity tests) read reference halves with HIP's names.
#include <hip/hip_fp16.h>
#include <cstring>
// `__builtin_bit_cast` and not `std::memcpy`: HIP's `__half` has a protected member, so a memcpy trips
// `-Wclass-memaccess` ("copying an object of type 'struct __half' ... from an array of 'uint16_t'").
inline __half __ushort_as_half(uint16_t bits) { return __builtin_bit_cast(__half, bits); }
inline uint16_t __half_as_ushort(__half h) { return __builtin_bit_cast(uint16_t, h); }
#endif

// include/basalt/kernels/hip_ops.hpp - device operations HIP's own headers do not declare for gfx900.
//
// Packed-byte arithmetic, the cache-scoped loads the kernels ask for by intent, and the two device
// control primitives.  Each one is expressed in HIP/AMDGPU terms here; no HIP compatibility layer
// stands behind it.
#pragma once

#include <cstdint>
#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>


// HIP's `__grid_constant__` parameter attribute has no AMD counterpart: the parameter is passed as it is.
#ifndef __grid_constant__
#define __grid_constant__
#endif

#if defined(__HIPCC__) || defined(__HIP_DEVICE_COMPILE__)


// HIP's __floats2bfloat162_rn (two floats -> packed bf16x2, round to nearest even), as main's hip_shim defines it.
__device__ __forceinline__ __hip_bfloat162 __floats2bfloat162_rn(float lo, float hi) {
    return __float22bfloat162_rn(make_float2(lo, hi));
}

namespace basalt::kernels {

// Four unsigned bytes, compared lane by lane: 0xff in every lane that differs, 0 elsewhere.
__device__ __forceinline__ uint32_t cmp_ne_u8x4(uint32_t a, uint32_t b) {
    uint32_t res = 0u;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        if (((a >> (8 * i)) & 0xffu) != ((b >> (8 * i)) & 0xffu)) res |= 0xffu << (8 * i);
    }
    return res;
}

// Four unsigned bytes, subtracted lane by lane (no borrow between lanes).
__device__ __forceinline__ uint32_t sub_u8x4(uint32_t a, uint32_t b) {
    uint32_t res = 0u;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t d = (((a >> (8 * i)) & 0xffu) - ((b >> (8 * i)) & 0xffu)) & 0xffu;
        res |= d << (8 * i);
    }
    return res;
}

// Select four bytes from two 32-bit words. Selector nibbles 0..7 address a then b; 8..15 produce zero.
__device__ __forceinline__ uint32_t hip_byte_perm(uint32_t a, uint32_t b, uint32_t selector) {
    const uint64_t source = (static_cast<uint64_t>(b) << 32) | a;
    uint32_t result = 0;
#pragma unroll
    for (int byte = 0; byte < 4; ++byte) {
        const uint32_t index = (selector >> (4 * byte)) & 0x0fu;
        const uint32_t value = index < 8 ? static_cast<uint32_t>((source >> (8 * index)) & 0xffu) : 0u;
        result |= value << (8 * byte);
    }
    return result;
}

// Four signed bytes, subtracted lane by lane and saturated to [-128, 127].
__device__ __forceinline__ int sub_s8x4_sat(int a, int b) {
    uint32_t res = 0u;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int va = static_cast<int8_t>((a >> (8 * i)) & 0xff);
        const int vb = static_cast<int8_t>((b >> (8 * i)) & 0xff);
        int d = va - vb;
        d = d > 127 ? 127 : (d < -128 ? -128 : d);
        res |= (static_cast<uint32_t>(d) & 0xffu) << (8 * i);
    }
    return static_cast<int>(res);
}


// Four unsigned bytes, each the magnitude of the signed byte (main's hip_shim basalt_vabs4): abs(-128) is 128.
__device__ __forceinline__ uint32_t abs_s8x4(uint32_t value) {
    uint32_t result = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        int lane = static_cast<int>((value >> (8 * i)) & 0xffu);
        if ((lane & 0x80) != 0) lane -= 0x100;
        result |= (static_cast<uint32_t>(lane < 0 ? -lane : lane) & 0xffu) << (8 * i);
    }
    return result;
}

// L2-coherent load: the value is read where every lane of the device sees it, not out of an L1 copy.
template <typename T>
__device__ __forceinline__ T load_cg(const T* ptr) {
#if defined(__HIP_DEVICE_COMPILE__)
    if constexpr (sizeof(T) == 4 && alignof(T) >= 4) {
        return __builtin_bit_cast(T, __scoped_atomic_load_n(reinterpret_cast<const uint32_t*>(ptr), __ATOMIC_RELAXED,
                                                            __MEMORY_SCOPE_DEVICE));
    } else if constexpr (sizeof(T) == 8 && alignof(T) >= 8) {
        return __builtin_bit_cast(T, __scoped_atomic_load_n(reinterpret_cast<const uint64_t*>(ptr), __ATOMIC_RELAXED,
                                                            __MEMORY_SCOPE_DEVICE));
    } else if constexpr (sizeof(T) == 2 && alignof(T) >= 2) {
        return __builtin_bit_cast(T, __scoped_atomic_load_n(reinterpret_cast<const uint16_t*>(ptr), __ATOMIC_RELAXED,
                                                            __MEMORY_SCOPE_DEVICE));
    } else if constexpr (sizeof(T) == 1) {
        return __builtin_bit_cast(T, __scoped_atomic_load_n(reinterpret_cast<const uint8_t*>(ptr), __ATOMIC_RELAXED,
                                                            __MEMORY_SCOPE_DEVICE));
    }
#endif
    return *ptr;
}

// Streaming load: on this architecture a plain read (there is no separate streaming cache operator).
template <typename T>
__device__ __forceinline__ T load_cs(const T* ptr) {
    return *ptr;
}

// Re-read bypassing the cache: volatile scalar loads keep the access from being hoisted or elided.
template <typename T>
__device__ __forceinline__ T load_cv(const T* ptr) {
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
        static_assert(sizeof(T) <= 16, "load_cv supports scalar and 128-bit trivially copyable values");
        return *ptr;
    }
}

// Two lanes of fp16, the larger of each.
__device__ __forceinline__ __half2 max_f16x2(const __half2 a, const __half2 b) {
    const __half al = __low2half(a), ah = __high2half(a);
    const __half bl = __low2half(b), bh = __high2half(b);
    return __halves2half2(__hgt(al, bl) ? al : bl, __hgt(ah, bh) ? ah : bh);
}

// Let the scheduler hand the wave slots of this workgroup to others for a moment.
__device__ __forceinline__ void sleep_short(unsigned int /*ns*/) {
#if defined(__HIP_DEVICE_COMPILE__)
    __builtin_amdgcn_s_sleep(1);
#endif
}

// End the wave here: a state the kernels must not read on must never fall through.
__device__ __forceinline__ void trap_device() {
#if defined(__HIP_DEVICE_COMPILE__)
    __builtin_trap();
#else
    abort();
#endif
}

}  // namespace basalt::kernels

#endif  // device-only file

#include "basalt/kernels/hip_check.hpp"
