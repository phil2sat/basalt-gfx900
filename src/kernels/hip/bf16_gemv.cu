// src/kernels/hip/bf16_gemv.cu - the BF16 GEMV.  See the header for why it is not `s_gemv`.
#include "basalt/kernels/bf16_gemv.hpp"

#include "basalt/kernels/bf16_bits.hpp"

#include <hip/hip_runtime.h>

#include <cstdio>
#include <cstdlib>
#include "basalt/log.hpp"

namespace basalt::kernels {
namespace {

constexpr int THREADS = 256;
constexpr int kGemvWave = 64;
constexpr unsigned long long kGemvMask = 0xffffffffffffffffull;

/// One thread per output row, walking it contiguously.  Kept as the naive reference the split version is
/// checked against, and used directly for the shapes where the output width is already large.
__global__ void bf16_gemv_naive_kernel(const uint16_t* __restrict__ x, const uint16_t* __restrict__ w,
                                       float* __restrict__ y, long long n_in, long long n_out) {
    const long long o = (long long) blockIdx.x * blockDim.x + threadIdx.x;
    if (o >= n_out) return;
    const uint16_t* row = w + o * n_in;
    float acc = 0.0f;
    for (long long i = 0; i < n_in; ++i)
        acc += f32_from_bf16(x[i]) * f32_from_bf16(row[i]);
    y[o] = acc;
}

/// One native wave64 per output row, with lanes striding the reduction axis.
__global__ void bf16_gemv_wave_kernel(const uint16_t* __restrict__ x, const uint16_t* __restrict__ w,
                                      float* __restrict__ y, long long n_in, long long n_out) {
    const int waves_per_block = (int) (blockDim.x / kGemvWave);
    const int wave = (int) (threadIdx.x / kGemvWave);
    const int lane = (int) (threadIdx.x % kGemvWave);
    const long long o = (long long) blockIdx.x * waves_per_block + wave;
    if (o >= n_out) return;
    const uint16_t* row = w + o * n_in;
    // 8 bf16 a lane a step (16 bytes, one load): the scalar loop moved 2 bytes a lane, eight loads for the same
    // 128 bytes, and measured 63 GB/s at 2048 x 2048 against the card's ~300.  Four accumulators so the fma
    // chain does not bind; the summation order changes, the tolerance (1e-5 against fp64) holds.
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    const long long nvec = n_in & ~7ll;                    // whole 8-value groups
    const uint4* xv = (const uint4*) x;
    const uint4* rv = (const uint4*) row;
    const int groups = (int) (nvec / 8);
    for (int g = lane; g < groups; g += kGemvWave) {
        const uint4 xq = xv[g], wq = rv[g];
        const uint32_t xw[4] = {xq.x, xq.y, xq.z, xq.w}, ww[4] = {wq.x, wq.y, wq.z, wq.w};
        a0 += f32_from_bf16((uint16_t) (xw[0] & 0xffffu)) * f32_from_bf16((uint16_t) (ww[0] & 0xffffu));
        a1 += f32_from_bf16((uint16_t) (xw[0] >> 16)) * f32_from_bf16((uint16_t) (ww[0] >> 16));
        a2 += f32_from_bf16((uint16_t) (xw[1] & 0xffffu)) * f32_from_bf16((uint16_t) (ww[1] & 0xffffu));
        a3 += f32_from_bf16((uint16_t) (xw[1] >> 16)) * f32_from_bf16((uint16_t) (ww[1] >> 16));
        a0 += f32_from_bf16((uint16_t) (xw[2] & 0xffffu)) * f32_from_bf16((uint16_t) (ww[2] & 0xffffu));
        a1 += f32_from_bf16((uint16_t) (xw[2] >> 16)) * f32_from_bf16((uint16_t) (ww[2] >> 16));
        a2 += f32_from_bf16((uint16_t) (xw[3] & 0xffffu)) * f32_from_bf16((uint16_t) (ww[3] & 0xffffu));
        a3 += f32_from_bf16((uint16_t) (xw[3] >> 16)) * f32_from_bf16((uint16_t) (ww[3] >> 16));
    }
    float acc = (a0 + a1) + (a2 + a3);
    for (long long i = nvec + lane; i < n_in; i += kGemvWave)
        acc += f32_from_bf16(x[i]) * f32_from_bf16(row[i]);
    for (int off = kGemvWave / 2; off > 0; off >>= 1)
        acc += __shfl_down_sync(kGemvMask, acc, off, kGemvWave);
    if (lane == 0) y[o] = acc;
}

/// TPR lanes cooperate on ONE row's reduction: `threads_per_row` threads each take a strided slice and the
/// block reduces through shared memory.  Used when the output width is too small to fill the machine.
__global__ void bf16_gemv_split_kernel(const uint16_t* __restrict__ x, const uint16_t* __restrict__ w,
                                       float* __restrict__ y, long long n_in, long long n_out, int tpr) {
    extern __shared__ float scratch[];
    const long long o = blockIdx.x;
    if (o >= n_out) return;
    const int t = threadIdx.x;                 // 0 .. tpr-1
    const uint16_t* row = w + o * n_in;
    float acc = 0.0f;
    for (long long i = t; i < n_in; i += tpr)
        acc += f32_from_bf16(x[i]) * f32_from_bf16(row[i]);
    // block reduction; `tpr` is at most a few hundred, so a tree in shared is enough
    scratch[t] = acc;
    __syncthreads();
    for (int off = tpr >> 1; off > 0; off >>= 1) {
        if (t < off) scratch[t] += scratch[t + off];
        __syncthreads();
    }
    if (t == 0) y[o] = scratch[0];
}

inline void finish(void* stream, const char* what) {
    const hipError_t e = hipGetLastError();
    if (e != hipSuccess) {
        basalt::log::error("basalt", "%s launch: %s", what, hipGetErrorString(e));
        std::exit(1);
    }
    if (stream != nullptr) return;
    const hipError_t s = hipDeviceSynchronize();
    if (s != hipSuccess) {
        basalt::log::error("basalt", "%s: %s", what, hipGetErrorString(s));
        std::exit(1);
    }
}

}  // namespace

void bf16_gemv(const uint16_t* x, const uint16_t* w, float* y, int64_t n_in, int64_t n_out, void* stream) {
    if (n_in <= 0 || n_out <= 0) return;
    // **THE NAIVE KERNEL IS UNCOALESCED, SO IT IS NOT THE DEFAULT.**
    //
    // `bf16_gemv_naive_kernel` gives one THREAD per output row and walks the row contiguously, so at a fixed
    // `i` the 64 lanes of a wave64 read `w[(o+k)*n_in + i]` - addresses `n_in * 2` bytes apart.  Every load in
    // the kernel's inner loop costs 32 transactions instead of 1, far below the memory floor.
    //
    // `bf16_gemv_wave_kernel` is checked against it by `bf16_gemv_parity` and is coalesced -
    // consecutive lanes touch consecutive addresses - which is the property `gr_read`'s comment records.  The threshold below is where wave64-per-row has enough rows to
    // fill the machine: 4 native waves per block, so 64 rows is 8 blocks and 128 is 16, against 48 SMs.
    if (n_out >= 64 && (n_in & 7) == 0) {
        // The same 512-block cliff the Q8_0 mmvq showed (54 us against 18 us at 2048 rows): where the four-wave
        // block would land in it, two waves a block instead.
        const int waves = THREADS / kGemvWave;
        unsigned grid = (unsigned) ((n_out + waves - 1) / waves);
        int threads = THREADS;
        if (grid >= 480u && grid <= 540u) {
            threads = 2 * kGemvWave;
            grid = (unsigned) ((n_out + 1) / 2);
        }
        bf16_gemv_wave_kernel<<<grid, threads, 0, reinterpret_cast<hipStream_t>(stream)>>>(x, w, y, n_in, n_out);
        finish(stream, "bf16_gemv(warp)");
        return;
    }
    // Below the threshold the wave64 kernel would leave most of the machine idle, and the naive one is at least
    // not wasting warps.  It is still uncoalesced, so this is the branch to revisit if a small-output caller
    // ever shows up hot in the profile.
    const unsigned grid = (unsigned) ((n_out + THREADS - 1) / THREADS);
    bf16_gemv_naive_kernel<<<grid, THREADS, 0, reinterpret_cast<hipStream_t>(stream)>>>(x, w, y, n_in, n_out);
    finish(stream, "bf16_gemv");
}

void bf16_gemv_split(const uint16_t* x, const uint16_t* w, float* y, int64_t n_in, int64_t n_out,
                     int threads_per_row, void* stream) {
    if (n_in <= 0 || n_out <= 0) return;
    // WAVE64-PER-ROW when the caller asks for 32 (legacy alias) or 64, because that path needs no shared memory and no barrier - and
    // with 48 output rows it is the configuration that fills the machine.  A `tpr` that is not 32 and not a
    // power of two is refused rather than quietly rounded, because the tree reduction below needs one.
    if (threads_per_row == 32 || threads_per_row == kGemvWave) {
        const int waves = THREADS / kGemvWave;
        const unsigned grid = (unsigned) ((n_out + waves - 1) / waves);
        bf16_gemv_wave_kernel<<<grid, THREADS, 0, reinterpret_cast<hipStream_t>(stream)>>>(x, w, y, n_in, n_out);
        finish(stream, "bf16_gemv_split(warp)");
        return;
    }
    if (threads_per_row <= 0 || (threads_per_row & (threads_per_row - 1)) != 0) {
        basalt::log::error("basalt", "bf16_gemv_split: threads_per_row %d must be a power of two (32 (legacy alias) or 64 selects the "
                             "Wave64-per-row path)", threads_per_row);
        std::exit(1);
    }
    const unsigned grid = (unsigned) n_out;
    bf16_gemv_split_kernel<<<grid, threads_per_row, (size_t) threads_per_row * sizeof(float),
                             reinterpret_cast<hipStream_t>(stream)>>>(x, w, y, n_in, n_out, threads_per_row);
    finish(stream, "bf16_gemv_split");
}

}  // namespace basalt::kernels
