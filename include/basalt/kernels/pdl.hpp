// include/basalt/kernels/pdl.hpp - GFX900 HIP launch ordering helpers.
#pragma once

namespace basalt::kernels {

inline constexpr bool pdl_requested() { return false; }
inline constexpr bool pdl2_requested() { return false; }

struct PdlState {
    bool on = false;
    int plain = 0;
};

inline PdlState& pdl_state() {
    thread_local PdlState state;
    return state;
}

inline long& pdl_count() {
    thread_local long count = 0;
    return count;
}

class PdlScope {
public:
    explicit PdlScope(bool, bool = false) : previous_(pdl_state()) {
        pdl_state().on = false;
        pdl_state().plain = 0;
    }
    ~PdlScope() { pdl_state() = previous_; }
    PdlScope(const PdlScope&) = delete;
    PdlScope& operator=(const PdlScope&) = delete;

private:
    PdlState previous_;
};

}  // namespace basalt::kernels

#if defined(__HIPCC__)
#include <chrono>
#include <hip/hip_runtime.h>

namespace basalt::kernels {

using pdl_stream_t = hipStream_t;

__device__ __forceinline__ void pdl_wait() {}
__device__ __forceinline__ void pdl_launch_dependents() {}

inline bool pdl_launch_wanted() { return false; }

template <typename... KArgs, typename... Args>
inline void launch_pdl(void (*kernel)(KArgs...), dim3 grid, dim3 block, size_t smem, pdl_stream_t stream,
                       Args... args) {
    kernel<<<grid, block, smem, stream>>>(args...);
}

}  // namespace basalt::kernels
#endif
