// include/basalt/models/mistral5/vision_math.hpp - Pixtral's 2D RoPE and gated GELU math.
#pragma once

#include <cmath>

#if defined(__HIPCC__)
#define BASALT_VISION_HD __host__ __device__
#else
#define BASALT_VISION_HD
#endif

namespace basalt::models::mistral5 {

/// The GGUF's interleaved Q/K rows hold Pixtral's rotate-half pairs next to each other.
/// The first quarter of pairs use row positions and even inverse frequencies; the rest use columns and odd ones.
BASALT_VISION_HD inline float pixtral_rope_angle(int pair, int head_dim, int grid_y, int grid_x, float theta) {
    const int quarter = head_dim / 4;
    if (pair < quarter) {
        const float frequency = ::powf(theta, -4.0f * static_cast<float>(pair) / static_cast<float>(head_dim));
        return static_cast<float>(grid_y) * frequency;
    }
    const int column_pair = pair - quarter;
    const float frequency = ::powf(theta, -2.0f * static_cast<float>(2 * column_pair + 1) /
                                             static_cast<float>(head_dim));
    return static_cast<float>(grid_x) * frequency;
}

/// Pixtral's default gated activation is exact GELU, not SiLU or tanh-approximate GELU.
BASALT_VISION_HD inline float pixtral_gelu(float value) {
    constexpr float kInvSqrtTwo = 0.70710678118654752440f;
    return 0.5f * value * (1.0f + ::erff(value * kInvSqrtTwo));
}

}  // namespace basalt::models::mistral5

#undef BASALT_VISION_HD
