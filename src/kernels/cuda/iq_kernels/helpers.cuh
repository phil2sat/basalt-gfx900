#pragma once
// Internal IQ device module. Include through iq_kernels.cu to preserve dependencies and order.
namespace basalt::kernels {
namespace {

void check(const char* what) {
    const hipError_t e = hipGetLastError();
    if (e != hipSuccess) { basalt::log::error("basalt", "%s: %s", what, hipGetErrorString(e)); std::exit(1); }
}

// ---------------------------------------------------------------- llama.cpp helpers (vecdotq.cuh)
__device__ __forceinline__ int get_int_b2(const void* x, const int& i32) {
    const uint16_t* x16 = (const uint16_t*) x;
    int x32 = x16[2 * i32 + 0] << 0;
    x32 |= x16[2 * i32 + 1] << 16;
    return x32;
}
__device__ __forceinline__ int get_int_b4(const void* x, const int& i32) { return ((const int*) x)[i32]; }
// A word from bytes: MXFP4's blocks are 17 bytes, so its qs is not word-aligned
__device__ __forceinline__ int get_int_b1(const void* x, const int& i32) {
    const uint8_t* x8 = (const uint8_t*) x;
    int x32 = x8[4 * i32 + 0] << 0;
    x32 |= x8[4 * i32 + 1] << 8;
    x32 |= x8[4 * i32 + 2] << 16;
    x32 |= x8[4 * i32 + 3] << 24;
    return x32;
}
__device__ __forceinline__ void lds_barrier() {
#if defined(__gfx1200__) || defined(__gfx1201__)
    // GFX12 uses the asynchronous LDS barrier protocol.
    asm volatile("s_wait_dscnt 0x0\ns_barrier_signal -1\ns_barrier_wait 0xffff" ::: "memory");
#else
    // GFX900 and older architectures use the standard workgroup barrier.
    __syncthreads();
#endif
}
#if defined(__HIP_PLATFORM_AMD__)
__device__ __forceinline__ const uint8_t* as_global_u8(unsigned long long addr, size_t byte_off = 0) {
    const auto p = reinterpret_cast<const uint8_t __attribute__((address_space(1)))*>(
        static_cast<uintptr_t>(addr) + byte_off);
    return (const uint8_t*) p;
}
__device__ __forceinline__ const float* as_global_f32(unsigned long long addr, size_t byte_off = 0) {
    const auto p = reinterpret_cast<const float __attribute__((address_space(1)))*>(
        static_cast<uintptr_t>(addr) + byte_off);
    return (const float*) p;
}
#else
__device__ __forceinline__ void lds_barrier() { __syncthreads(); }
__device__ __forceinline__ const uint8_t* as_global_u8(unsigned long long addr, size_t byte_off = 0) {
    return reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(addr) + byte_off);
}
__device__ __forceinline__ const float* as_global_f32(unsigned long long addr, size_t byte_off = 0) {
    return reinterpret_cast<const float*>(static_cast<uintptr_t>(addr) + byte_off);
}
#endif
__device__ __forceinline__ uint32_t unpack_ksigns(const uint8_t v) {
    const uint32_t p = __popc(v) & 1;
    const uint32_t s = v ^ p << 7;
    return s * 0x01010101;
}
__device__ __forceinline__ int2 get_int_from_table_16(const int& q4, const int8_t* table) {
#if defined(__HIP_PLATFORM_AMD__)
    const uint32_t* t32 = reinterpret_cast<const uint32_t*>(table);
    const uint32_t uq = static_cast<uint32_t>(q4);
    const uint32_t lo_idx = uq & 0x07070707u;
    const uint32_t lo_0 = __builtin_amdgcn_perm(t32[1], t32[0], lo_idx);
    const uint32_t lo_1 = __builtin_amdgcn_perm(t32[3], t32[2], lo_idx);
    const uint32_t lo_m = ((uq >> 3) & 0x01010101u) * 0xffu;
    const uint32_t vx = (lo_0 & ~lo_m) | (lo_1 & lo_m);
    const uint32_t uq_hi = uq >> 4;
    const uint32_t hi_idx = uq_hi & 0x07070707u;
    const uint32_t hi_0 = __builtin_amdgcn_perm(t32[1], t32[0], hi_idx);
    const uint32_t hi_1 = __builtin_amdgcn_perm(t32[3], t32[2], hi_idx);
    const uint32_t hi_m = ((uq_hi >> 3) & 0x01010101u) * 0xffu;
    const uint32_t vy = (hi_0 & ~hi_m) | (hi_1 & hi_m);
    return make_int2(static_cast<int>(vx), static_cast<int>(vy));
#else
    const uint32_t* table32 = (const uint32_t*) table;
    uint32_t tmp[2];
    const uint32_t low_high_selection_indices = (0x32103210 | ((q4 & 0x88888888) >> 1));
#pragma unroll
    for (uint32_t i = 0; i < 2; ++i) {
        const uint32_t shift = 16 * i;
        const uint32_t low = __byte_perm(table32[0], table32[1], q4 >> shift);
        const uint32_t high = __byte_perm(table32[2], table32[3], q4 >> shift);
        tmp[i] = __byte_perm(low, high, low_high_selection_indices >> shift);
    }
    return make_int2(__byte_perm(tmp[0], tmp[1], 0x6420), __byte_perm(tmp[0], tmp[1], 0x7531));
#endif
}
#define ggml_cuda_dp4a(a, b, c) DP4A((a), (b), (c))

}  // namespace
}  // namespace basalt::kernels
