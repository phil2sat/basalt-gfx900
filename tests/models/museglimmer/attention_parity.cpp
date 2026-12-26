// GFX900 Wave64 Muse Glimmer GQA and RoPE parity against scalar references.
#include "basalt/models/museglimmer/kernels.hpp"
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
    float e = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) e = std::max(e, std::abs(a[i] - b[i]));
    return e;
}
void reference_gqa(const std::vector<float>& q, const std::vector<float>& k,
                   const std::vector<float>& v, std::vector<float>& out,
                   int heads, int kv_heads, int hd, int begin, int end, float scale) {
    const int group = heads / kv_heads;
    std::vector<double> scores(static_cast<size_t>(end - begin));
    for (int h = 0; h < heads; ++h) {
        const int kh = h / group;
        const size_t qr = static_cast<size_t>(h) * hd;
        double max_score = -INFINITY;
        for (int p = begin; p < end; ++p) {
            const size_t kr = (static_cast<size_t>(p) * kv_heads + kh) * hd;
            double dot = 0.0;
            for (int d = 0; d < hd; ++d) dot += static_cast<double>(q[qr + d]) * k[kr + d];
            scores[static_cast<size_t>(p - begin)] = dot * scale;
            max_score = std::max(max_score, scores[static_cast<size_t>(p - begin)]);
        }
        double sum = 0.0;
        for (double& s : scores) {
            s = std::exp(s - max_score);
            sum += s;
        }
        for (int d = 0; d < hd; ++d) {
            double value = 0.0;
            for (int p = begin; p < end; ++p) {
                const size_t vr = (static_cast<size_t>(p) * kv_heads + kh) * hd;
                value += scores[static_cast<size_t>(p - begin)] * v[vr + d];
            }
            out[qr + d] = static_cast<float>(value / sum);
        }
    }
}

bool test_gqa(hipStream_t stream) {
    constexpr int heads = 32, kv_heads = 2, hd = 128, capacity = 24, begin = 5, end = 24;
    const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
    std::mt19937 rng(12345);
    std::uniform_real_distribution<float> dist(-0.75f, 0.75f);
    std::vector<float> q(heads * hd), k(capacity * kv_heads * hd), v(k.size());
    std::vector<float> expected(q.size()), actual(q.size());
    for (float& x : q) x = dist(rng);
    for (float& x : k) x = dist(rng);
    for (float& x : v) x = dist(rng);
    reference_gqa(q, k, v, expected, heads, kv_heads, hd, begin, end, scale);

    float *dq = nullptr, *dk = nullptr, *dv = nullptr, *dout = nullptr;
    bool allocated = ok(hipMalloc(reinterpret_cast<void**>(&dq), q.size() * sizeof(float)), "allocate query") &&
        ok(hipMalloc(reinterpret_cast<void**>(&dk), k.size() * sizeof(float)), "allocate key cache") &&
        ok(hipMalloc(reinterpret_cast<void**>(&dv), v.size() * sizeof(float)), "allocate value cache") &&
        ok(hipMalloc(reinterpret_cast<void**>(&dout), actual.size() * sizeof(float)), "allocate output");
    bool passed = allocated;
    if (passed) {
        passed = ok(hipMemcpyAsync(dq, q.data(), q.size() * sizeof(float), hipMemcpyHostToDevice, stream), "copy query") &&
                 ok(hipMemcpyAsync(dk, k.data(), k.size() * sizeof(float), hipMemcpyHostToDevice, stream), "copy keys") &&
                 ok(hipMemcpyAsync(dv, v.data(), v.size() * sizeof(float), hipMemcpyHostToDevice, stream), "copy values");
    }
    if (passed) {
        gqa_decode(dq, dk, dv, dout, heads, kv_heads, hd, capacity, begin, end, scale, stream);
        passed = ok(hipMemcpyAsync(actual.data(), dout, actual.size() * sizeof(float), hipMemcpyDeviceToHost, stream), "read GQA") &&
                 ok(hipStreamSynchronize(stream), "synchronize GQA");
    }
    if (passed) {
        const float error = max_error(expected, actual);
        passed = error < 5e-5f;
        std::printf("%s   GQA 16:1 parity (max error %.8g)\n", passed ? "ok" : "FAIL", error);
    }
    if (dq) hipFree(dq);
    if (dk) hipFree(dk);
    if (dv) hipFree(dv);
    if (dout) hipFree(dout);
    return passed;
}

bool test_rope(hipStream_t stream) {
    constexpr int heads = 2, kv_heads = 2, hd = 128, position = 137;
    constexpr float theta = 500000.0f;
    std::mt19937 rng(7);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<float> q(heads * hd), k(kv_heads * hd), eq, ek;
    for (float& x : q) x = dist(rng);
    for (float& x : k) x = dist(rng);
    eq = q; ek = k;
    auto reference = [&](std::vector<float>& x, int n) {
        for (int h = 0; h < n; ++h) for (int p = 0; p < hd / 2; ++p) {
            const float inv = std::pow(theta, -2.0f * p / hd);
            const float angle = position * inv;
            const float c = std::cos(angle), s = std::sin(angle);
            const size_t base = static_cast<size_t>(h * hd);
            const size_t i = base + static_cast<size_t>(p);
            const size_t j = base + static_cast<size_t>(hd / 2 + p);
            const float a = x[i], b = x[j];
            x[i] = a * c - b * s;
            x[j] = a * s + b * c;
        }
    };
    reference(eq, heads); reference(ek, kv_heads);

    float *dq = nullptr, *dk = nullptr;
    bool allocated = ok(hipMalloc(reinterpret_cast<void**>(&dq), q.size() * sizeof(float)), "allocate RoPE query") &&
                     ok(hipMalloc(reinterpret_cast<void**>(&dk), k.size() * sizeof(float)), "allocate RoPE key");
    bool passed = allocated;
    if (passed) {
        passed = ok(hipMemcpyAsync(dq, q.data(), q.size() * sizeof(float), hipMemcpyHostToDevice, stream), "copy RoPE query") &&
                 ok(hipMemcpyAsync(dk, k.data(), k.size() * sizeof(float), hipMemcpyHostToDevice, stream), "copy RoPE key");
    }
    if (passed) {
        rope_qk(dq, dk, heads, kv_heads, hd, position, theta, stream);
        passed = ok(hipMemcpyAsync(q.data(), dq, q.size() * sizeof(float), hipMemcpyDeviceToHost, stream), "read RoPE query") &&
                 ok(hipMemcpyAsync(k.data(), dk, k.size() * sizeof(float), hipMemcpyDeviceToHost, stream), "read RoPE key") &&
                 ok(hipStreamSynchronize(stream), "synchronize RoPE");
    }
    if (passed) {
        const float error = std::max(max_error(eq, q), max_error(ek, k));
        passed = error < 2e-5f;
        std::printf("%s   RoPE parity (max error %.8g)\n", passed ? "ok" : "FAIL", error);
    }
    if (dq) hipFree(dq);
    if (dk) hipFree(dk);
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
    const bool passed = test_gqa(stream) && test_rope(stream);
    hipStreamDestroy(stream);
    return passed ? 0 : 1;
}
