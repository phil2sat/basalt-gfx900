// include/basalt/core/hip_arch.hpp - the AMD GPU architecture targeted by this HIP build.
#pragma once

#include <string>
#include <string_view>

namespace basalt::core {

#if defined(BASALT_HIP_GFX900)
inline constexpr std::string_view kHipTargetArch = "gfx900";
#else
inline constexpr std::string_view kHipTargetArch = "gfx1201";
#endif

// HIP may append feature flags such as ":sramecc+:xnack-" to the architecture name.
inline std::string hip_arch_base(std::string_view runtime_arch) {
    const std::size_t suffix = runtime_arch.find(':');
    return std::string(runtime_arch.substr(0, suffix));
}

inline bool hip_arch_is_ours(std::string_view runtime_arch) noexcept {
    const std::size_t suffix = runtime_arch.find(':');
    return runtime_arch.substr(0, suffix) == kHipTargetArch;
}

inline std::string hip_arch_name() {
    return std::string(kHipTargetArch);
}

}  // namespace basalt::core
