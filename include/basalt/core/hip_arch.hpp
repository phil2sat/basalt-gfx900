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

/// The same test for the (major, minor) pair a runtime reports: gfx900 is 9.0, gfx1201 is 12.1.
inline bool hip_arch_is_ours(int major, int minor) noexcept {
    const std::string_view a = kHipTargetArch;   // "gfx<digits>"
    const std::string digits(a.substr(3));
    if (digits.size() >= 4) return major == (digits[0] - '0') * 10 + (digits[1] - '0') && minor == (digits[2] - '0') * 10 + (digits[3] - '0');
    if (digits.size() == 3) return major == (digits[0] - '0') && minor == (digits[1] - '0') * 10 + (digits[2] - '0');
    return false;
}

inline std::string hip_arch_name() {
    return std::string(kHipTargetArch);
}

}  // namespace basalt::core
