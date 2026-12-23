// include/basalt/kernels/silu.cuh - SiLU's quotient g / (1 + exp(-g)) for a kernel epilogue that computes many of them.
// Device code only (no kernel): include from a .cu.
#pragma once

#include <hip/hip_runtime.h>

#include <cmath>

namespace basalt::kernels {

/// g / (1 + exp(-g)), bitwise the plain expression `g / (1.0f + __expf(-g))` for every float.
///
/// The plain expression compiles to the exponential as 2^(-g log2 e) (squared from half the exponent below 2^-126), then
/// an IEEE divide: a reciprocal refined once, the quotient corrected once by its remainder, a range check, and a called
/// slow path when the check fails.  The check and the call put a branch after every divide, so a row of them runs one
/// after another.  This is the same arithmetic with the three cases the check exists for selected instead (an infinite
/// divisor, a zero or an infinite dividend): no branch, and the compiler runs the rows' chains side by side.
/// tests/kernels/silu_parity.cu compares the two on all 2^32 inputs.
__device__ __forceinline__ float silu_quotient(float g) {
    return (g == 0.0f || g == INFINITY) ? g : g / (1.0f + expf(-g));
}

}  // namespace basalt::kernels
