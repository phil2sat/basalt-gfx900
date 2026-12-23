#include <hip/hip_runtime.h>
// include/basalt/kernels/expert_rows.hpp - activation row layout shared by the HIP tensor-core expert kernels.
#pragma once

#if defined(__HIPCC__)
#define BASALT_XH_HD __host__ __device__
#else
#define BASALT_XH_HD
#endif

namespace basalt::kernels::xt {

/// Where value i of an activation row sits.
BASALT_XH_HD constexpr int xh_pos(int i) {
    return (i & ~15) | ((i & 7) << 1) | ((i >> 3) & 1);
}

}  // namespace basalt::kernels::xt
