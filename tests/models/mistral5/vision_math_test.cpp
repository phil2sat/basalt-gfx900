// tests/models/mistral5/vision_math_test.cpp - Pixtral's interleaved 2D RoPE and gated GELU math.
#include "basalt/models/mistral5/vision_math.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>

namespace {
int failures = 0;

void check(bool condition, const char* message) {
    std::printf("%s %s\n", condition ? "ok" : "FAIL", message);
    if (!condition) ++failures;
}

bool close(float a, float b, float tolerance = 1e-6f) {
    return std::fabs(a - b) <= tolerance * std::max(1.0f, std::max(std::fabs(a), std::fabs(b)));
}
}  // namespace

int main() {
    constexpr int head_dim = 128;
    constexpr int quarter = head_dim / 4;
    constexpr int grid_y = 5;
    constexpr int grid_x = 11;
    constexpr float theta = 10000.0f;

    float inverse[head_dim / 2] = {};
    for (int i = 0; i < head_dim / 2; ++i)
        inverse[i] = std::pow(theta, -2.0f * static_cast<float>(i) / static_cast<float>(head_dim));

    bool row_pairs_ok = true;
    bool column_pairs_ok = true;
    for (int pair = 0; pair < head_dim / 2; ++pair) {
        const float expected = pair < quarter
            ? static_cast<float>(grid_y) * inverse[2 * pair]
            : static_cast<float>(grid_x) * inverse[2 * (pair - quarter) + 1];
        const float actual = basalt::models::mistral5::pixtral_rope_angle(
            pair, head_dim, grid_y, grid_x, theta);
        if (!close(actual, expected)) {
            if (pair < quarter) row_pairs_ok = false;
            else column_pairs_ok = false;
        }
    }
    check(row_pairs_ok, "the first quarter of interleaved pairs use row coordinates and even frequencies");
    check(column_pairs_ok, "the second quarter of interleaved pairs use column coordinates and odd frequencies");

    const float gelu_pos = basalt::models::mistral5::pixtral_gelu(1.0f);
    const float gelu_neg = basalt::models::mistral5::pixtral_gelu(-1.0f);
    const auto gelu = [](float x) { return 0.5f * x * (1.0f + std::erf(x / std::sqrt(2.0f))); };
    check(close(gelu_pos, gelu(1.0f)), "positive gated values use exact GELU");
    check(close(gelu_neg, gelu(-1.0f)), "negative gated values use exact GELU");
    check(std::fabs(gelu_neg - (-1.0f / (1.0f + std::exp(1.0f))) ) > 0.05f,
          "the GELU default is not silently replaced by SiLU");

    return failures == 0 ? 0 : 1;
}
