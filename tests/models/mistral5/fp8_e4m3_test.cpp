#include "basalt/models/mistral5/kernels/fp8_e4m3.hpp"

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>

namespace fp8 = basalt::models::mistral5::fp8;

namespace {

bool expect_code(float value, uint8_t expected, const char* name) {
    const uint8_t actual = fp8::from_float(value);
    if (actual == expected) return true;
    std::fprintf(stderr, "%s: expected 0x%02x, got 0x%02x\n", name, expected, actual);
    return false;
}

bool expect_value(uint8_t code, float expected, const char* name) {
    const float actual = fp8::to_float(code);
    if (actual == expected) return true;
    std::fprintf(stderr, "%s: expected %.9g, got %.9g\n", name, expected, actual);
    return false;
}

}  // namespace

int main() {
    bool ok = true;

    ok &= expect_code(0.0f, 0x00u, "positive zero");
    ok &= expect_code(-0.0f, 0x80u, "negative zero");
    ok &= expect_code(std::ldexp(1.0f, -9), 0x01u, "smallest subnormal");
    ok &= expect_code(std::ldexp(1.0f, -10), 0x00u, "subnormal halfway to zero");
    ok &= expect_code(3.0f * std::ldexp(1.0f, -10), 0x02u, "subnormal tie to even");
    ok &= expect_code(std::ldexp(1.0f, -6), 0x08u, "smallest normal");
    ok &= expect_code(1.0f, 0x38u, "one");
    ok &= expect_code(1.0625f, 0x38u, "normal tie to even, lower");
    ok &= expect_code(1.1875f, 0x3au, "normal tie to even, upper");
    ok &= expect_code(448.0f, 0x7eu, "largest finite");
    ok &= expect_code(500.0f, 0x7eu, "finite saturation");
    ok &= expect_code(std::numeric_limits<float>::infinity(), 0x7eu, "positive infinity saturation");
    ok &= expect_code(-std::numeric_limits<float>::infinity(), 0xfeu, "negative infinity saturation");

    const float nan = std::numeric_limits<float>::quiet_NaN();
    ok &= expect_code(nan, 0x7fu, "positive NaN");
    ok &= expect_value(0x01u, std::ldexp(1.0f, -9), "decode smallest subnormal");
    ok &= expect_value(0x07u, 7.0f * std::ldexp(1.0f, -9), "decode largest subnormal");
    ok &= expect_value(0x08u, std::ldexp(1.0f, -6), "decode smallest normal");
    ok &= expect_value(0x38u, 1.0f, "decode one");
    ok &= expect_value(0x7eu, 448.0f, "decode largest finite");

    // Every finite byte value must survive an exact decode/encode round trip.
    for (unsigned code = 0; code < 256; ++code) {
        const uint8_t encoded = static_cast<uint8_t>(code);
        const float decoded = fp8::to_float(encoded);
        const uint8_t round_trip = fp8::from_float(decoded);
        const bool is_nan = (encoded & 0x7fu) == 0x7fu;
        if ((!is_nan && round_trip != encoded) || (is_nan && (round_trip & 0x7fu) != 0x7fu)) {
            std::fprintf(stderr, "round trip: code 0x%02x became 0x%02x\n", code, round_trip);
            ok = false;
            break;
        }
    }

    return ok ? 0 : 1;
}
