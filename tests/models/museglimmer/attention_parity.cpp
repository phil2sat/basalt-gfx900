// GFX900 Wave64 Muse Glimmer GQA and NeoX RoPE parity against scalar references.
#include "basalt/models/museglimmer/kernels.hpp"
#include "basalt/kernels/f16_bits.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

using namespace basalt::models::museglimmer::kernels;

namespace {
bool ok(hipError_t status, const char* operation) {
    if (status == hipSuccess) return true;
    std::printf("FAIL: %s: %s\n", operation, hipGetErrorString(status));
    return false;
}

float max_error(const std::vector<float>& a, const std::vector<float>& b) {
    float error = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) error = std::max(error, std::abs(a[i] - b[i]));
    return error;
}

void reference_gqa(const std::vector<float>& q, const std::vector<uint16_t>& k,
                   const std::vector<uint16_t>& v, std::vector<float>& out,
                   int heads, int kv_heads, int head_dim, int begin, int end, float scale) {
    const int grouping = heads / kv_heads;
    std::vector<double> scores(static_cast<size_t>(end - begin));
    for (int head = 0; head < heads; ++head) {
        const int kv_head = head / grouping;
        const size_t query_row = static_cast<size_t>(head) * head_dim;
        double maximum = -INFINITY;
        for (int position = begin; position < end; ++position) {
            const size_t key_row = (static_cast<size_t>(position) * kv_heads + kv_head) * head_dim;
            double dot = 0.0;
            for (int d = 0; d < head_dim; ++d) {
                dot += static_cast<double>(q[query_row + d]) *
                       basalt::kernels::f32_from_f16(k[key_row + d]);
            }
            scores[static_cast<size_t>(position - begin)] = dot * scale;
            maximum = std::max(maximum, scores[static_cast<size_t>(position - begin)]);
        }
        double denominator = 0.0;
        for (double& score : scores) {
            score = std::exp(score - maximum);
            denominator += score;
        }
        for (int d = 0; d < head_dim; ++d) {
            double sum = 0.0;
            for (int position = begin; position < end; ++position) {
                const size_t value_row = (static_cast<size_t>(position) * kv_heads + kv_head) * head_dim;
                sum += scores[static_cast<size_t>(position - begin)] *
                       basalt::kernels::f32_from_f16(v[value_row + d]);
            }
            out[query_row + d] = static_cast<float>(sum / denominator);
        }
    }
}

bool test_gqa(hipStream_t stream) {
    constexpr int heads = 32, kv_heads = 2, head_dim = 128, capacity = 24, begin = 5, end = 24;
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    std::mt19937 rng(12345);
    std::uniform_real_distribution<float> distribution(-0.75f, 0.75f);
    std::vector<float> q(heads * head_dim);
    std::vector<uint16_t> k(capacity * kv_heads * head_dim), v(k.size());
    std::vector<float> expected(q.size()), actual(q.size());
    for (float& value : q) value = distribution(rng);
    for (uint16_t& value : k) value = basalt::kernels::f16_from_f32(distribution(rng));
    for (uint16_t& value : v) value = basalt::kernels::f16_from_f32(distribution(rng));
    reference_gqa(q, k, v, expected, heads, kv_heads, head_dim, begin, end, scale);

    float* device_q = nullptr;
    uint16_t* device_k = nullptr;
    uint16_t* device_v = nullptr;
    float* device_output = nullptr;
    const bool allocated =
        ok(hipMalloc(reinterpret_cast<void**>(&device_q), q.size() * sizeof(float)), "allocate query") &&
        ok(hipMalloc(reinterpret_cast<void**>(&device_k), k.size() * sizeof(uint16_t)), "allocate F16 key cache") &&
        ok(hipMalloc(reinterpret_cast<void**>(&device_v), v.size() * sizeof(uint16_t)), "allocate F16 value cache") &&
        ok(hipMalloc(reinterpret_cast<void**>(&device_output), actual.size() * sizeof(float)), "allocate output");
    bool passed = allocated;
    if (passed) {
        passed = ok(hipMemcpyAsync(device_q, q.data(), q.size() * sizeof(float), hipMemcpyHostToDevice, stream), "copy query") &&
                 ok(hipMemcpyAsync(device_k, k.data(), k.size() * sizeof(uint16_t), hipMemcpyHostToDevice, stream), "copy F16 keys") &&
                 ok(hipMemcpyAsync(device_v, v.data(), v.size() * sizeof(uint16_t), hipMemcpyHostToDevice, stream), "copy F16 values");
    }
    if (passed) {
        gqa_decode(device_q, device_k, device_v, device_output, heads, kv_heads, head_dim,
                   capacity, begin, end, scale, stream);
        passed = ok(hipMemcpyAsync(actual.data(), device_output, actual.size() * sizeof(float),
                                   hipMemcpyDeviceToHost, stream), "read GQA") &&
                 ok(hipStreamSynchronize(stream), "synchronize GQA");
    }
    if (passed) {
        const float error = max_error(expected, actual);
        passed = error < 5e-5f;
        std::printf("%s   F16-cache GQA 16:1 parity (max error %.8g)\n", passed ? "ok" : "FAIL", error);
    }
    if (device_q) hipFree(device_q);
    if (device_k) hipFree(device_k);
    if (device_v) hipFree(device_v);
    if (device_output) hipFree(device_output);
    return passed;
}

bool test_rope(hipStream_t stream) {
    constexpr int heads = 2, kv_heads = 2, head_dim = 128, position = 137;
    constexpr float theta = 500000.0f;
    std::mt19937 rng(7);
    std::uniform_real_distribution<float> distribution(-1.0f, 1.0f);
    std::vector<float> q(heads * head_dim), k(kv_heads * head_dim), expected_q, expected_k;
    for (float& value : q) value = distribution(rng);
    for (float& value : k) value = distribution(rng);
    expected_q = q;
    expected_k = k;
    auto reference = [&](std::vector<float>& values, int count) {
        for (int head = 0; head < count; ++head) {
            for (int pair = 0; pair < head_dim / 2; ++pair) {
                const float inverse = std::pow(theta, -2.0f * pair / head_dim);
                const float angle = position * inverse;
                const float cosine = std::cos(angle);
                const float sine = std::sin(angle);
                const size_t base = static_cast<size_t>(head * head_dim);
                const size_t first = base + static_cast<size_t>(pair);
                const size_t second = base + static_cast<size_t>(head_dim / 2 + pair);
                const float a = values[first], b = values[second];
                values[first] = a * cosine - b * sine;
                values[second] = a * sine + b * cosine;
            }
        }
    };
    reference(expected_q, heads);
    reference(expected_k, kv_heads);

    float* device_q = nullptr;
    float* device_k = nullptr;
    const bool allocated =
        ok(hipMalloc(reinterpret_cast<void**>(&device_q), q.size() * sizeof(float)), "allocate RoPE query") &&
        ok(hipMalloc(reinterpret_cast<void**>(&device_k), k.size() * sizeof(float)), "allocate RoPE key");
    bool passed = allocated;
    if (passed) {
        passed = ok(hipMemcpyAsync(device_q, q.data(), q.size() * sizeof(float), hipMemcpyHostToDevice, stream), "copy RoPE query") &&
                 ok(hipMemcpyAsync(device_k, k.data(), k.size() * sizeof(float), hipMemcpyHostToDevice, stream), "copy RoPE key");
    }
    if (passed) {
        rope_qk(device_q, device_k, heads, kv_heads, head_dim, position, theta, stream);
        passed = ok(hipMemcpyAsync(q.data(), device_q, q.size() * sizeof(float), hipMemcpyDeviceToHost, stream), "read RoPE query") &&
                 ok(hipMemcpyAsync(k.data(), device_k, k.size() * sizeof(float), hipMemcpyDeviceToHost, stream), "read RoPE key") &&
                 ok(hipStreamSynchronize(stream), "synchronize RoPE");
    }
    if (passed) {
        const float error = std::max(max_error(expected_q, q), max_error(expected_k, k));
        passed = error < 2e-5f;
        std::printf("%s   NeoX half-rotation parity (max error %.8g)\n", passed ? "ok" : "FAIL", error);
    }
    if (device_q) hipFree(device_q);
    if (device_k) hipFree(device_k);
    return passed;
}


bool test_qk_layout(hipStream_t stream) {
    constexpr int heads = 3, head_dim = 128;
    std::vector<float> source(heads * head_dim), expected(source.size()), actual(source.size());
    for (size_t i = 0; i < source.size(); ++i) source[i] = static_cast<float>(i) * 0.125f - 9.0f;
    for (int h = 0; h < heads; ++h) {
        const size_t base = static_cast<size_t>(h * head_dim);
        for (int d = 0; d < head_dim / 2; ++d) {
            expected[base + d] = source[base + 2 * d];
            expected[base + head_dim / 2 + d] = source[base + 2 * d + 1];
        }
    }
    float* device_source = nullptr;
    float* device_destination = nullptr;
    bool passed = ok(hipMalloc(reinterpret_cast<void**>(&device_source), source.size() * sizeof(float)), "allocate interleaved Q/K") &&
                  ok(hipMalloc(reinterpret_cast<void**>(&device_destination), source.size() * sizeof(float)), "allocate NeoX Q/K");
    if (passed) {
        passed = ok(hipMemcpyAsync(device_source, source.data(), source.size() * sizeof(float), hipMemcpyHostToDevice, stream),
                    "copy interleaved Q/K");
    }
    if (passed) {
        interleaved_to_neox(device_source, device_destination, heads, head_dim, stream);
        passed = ok(hipMemcpyAsync(actual.data(), device_destination, actual.size() * sizeof(float),
                                   hipMemcpyDeviceToHost, stream), "read NeoX Q/K") &&
                 ok(hipStreamSynchronize(stream), "synchronize Q/K layout conversion");
    }
    if (passed) {
        const float error = max_error(expected, actual);
        passed = error == 0.0f;
        std::printf("%s   GGUF interleaved-to-NeoX layout parity (max error %.8g)\n", passed ? "ok" : "FAIL", error);
    }
    if (device_source) hipFree(device_source);
    if (device_destination) hipFree(device_destination);
    return passed;
}

bool test_post_ops(hipStream_t stream) {
    constexpr int n = 4096;
    constexpr float multiplier = 0.19611613513818404f;
    constexpr float softcap = 20.0f;
    std::vector<float> values(n), gate(n), expected(n), actual(n);
    std::mt19937 rng(91);
    std::uniform_real_distribution<float> distribution(-3.0f, 3.0f);
    for (int i = 0; i < n; ++i) {
        values[i] = distribution(rng);
        gate[i] = distribution(rng);
        expected[i] = values[i] / (1.0f + std::exp(-gate[i]));
    }

    float* device_values = nullptr;
    float* device_gate = nullptr;
    bool passed = ok(hipMalloc(reinterpret_cast<void**>(&device_values), n * sizeof(float)), "allocate sigmoid input") &&
                  ok(hipMalloc(reinterpret_cast<void**>(&device_gate), n * sizeof(float)), "allocate sigmoid gate");
    if (passed) {
        passed = ok(hipMemcpyAsync(device_values, values.data(), n * sizeof(float), hipMemcpyHostToDevice, stream), "copy sigmoid input") &&
                 ok(hipMemcpyAsync(device_gate, gate.data(), n * sizeof(float), hipMemcpyHostToDevice, stream), "copy sigmoid gate");
    }
    if (passed) {
        sigmoid_mul(device_values, device_gate, n, stream);
        passed = ok(hipMemcpyAsync(actual.data(), device_values, n * sizeof(float), hipMemcpyDeviceToHost, stream), "read sigmoid output") &&
                 ok(hipStreamSynchronize(stream), "synchronize sigmoid");
    }
    if (passed) {
        const float error = max_error(expected, actual);
        passed = error < 2e-6f;
        std::printf("%s   attention sigmoid gate parity (max error %.8g)\n", passed ? "ok" : "FAIL", error);
    }

    for (int i = 0; i < n; ++i) expected[i] = softcap * std::tanh(values[i] * multiplier / softcap);
    if (passed) {
        passed = ok(hipMemcpyAsync(device_values, values.data(), n * sizeof(float), hipMemcpyHostToDevice, stream),
                    "restore logits before transform");
    }
    if (passed) {
        transform_logits(device_values, n, multiplier, softcap, stream);
        passed = ok(hipMemcpyAsync(actual.data(), device_values, n * sizeof(float), hipMemcpyDeviceToHost, stream), "read transformed logits") &&
                 ok(hipStreamSynchronize(stream), "synchronize logit transform");
    }
    if (passed) {
        const float error = max_error(expected, actual);
        passed = error < 2e-6f;
        std::printf("%s   logit scale/softcap parity (max error %.8g)\n", passed ? "ok" : "FAIL", error);
    }
    if (device_values) hipFree(device_values);
    if (device_gate) hipFree(device_gate);
    return passed;
}
}  // namespace

int main() {
    int devices = 0;
    if (hipGetDeviceCount(&devices) != hipSuccess || devices == 0) {
        (void) hipGetLastError();
        std::puts("SKIP: no HIP device");
        return 77;
    }
    hipStream_t stream = nullptr;
    if (!ok(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking), "create stream")) return 1;
    const bool passed = test_gqa(stream) && test_rope(stream) && test_qk_layout(stream) && test_post_ops(stream);
    hipStreamDestroy(stream);
    return passed ? 0 : 1;
}
