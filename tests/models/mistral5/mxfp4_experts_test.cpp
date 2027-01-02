// tests/models/mistral5/mxfp4_experts_test.cpp - the exact Mistral5 MXFP4 expert layout on GFX900.
//
// One synthetic layer uses Mistral5's gateless [up | down] MXFP4 blobs (768 -> 4096 -> 768).
// The decode path runs native_expert_grouped with capped squared ReLU. The prompt path runs
// MMQ up, the same softcap_relu2 operation, and MMQ down. Their outputs must agree within
// the tolerance allowed by the two Q8_1 activation quantizers.

#include "basalt/ggml/ggml.h"
#include "basalt/kernels/elementwise.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/prefill/moe_mmq.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

namespace kernels = basalt::kernels;
namespace mmq = basalt::prefill::mmq;

constexpr int kTypeMxfp4 = GGML_TYPE_MXFP4;
constexpr int kExperts = 4;
constexpr int kTokens = 4;
constexpr int kTopK = 2;
constexpr int kAssignments = kTokens * kTopK;
constexpr int kLatent = 768;
constexpr int kFeedForward = 4096;
constexpr float kReluCap = 16.0f;

void check(hipError_t status, const char* operation) {
    if (status != hipSuccess)
        throw std::runtime_error(std::string(operation) + ": " + hipGetErrorString(status));
}

struct DeviceBuffer {
    void* data = nullptr;
    explicit DeviceBuffer(size_t bytes) {
        check(hipMalloc(&data, bytes), "hipMalloc");
    }
    ~DeviceBuffer() {
        if (data) hipFree(data);
    }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    template <typename T> T* as() const { return static_cast<T*>(data); }
};

struct Stream {
    hipStream_t value = nullptr;
    Stream() { check(hipStreamCreateWithFlags(&value, hipStreamNonBlocking), "hipStreamCreateWithFlags"); }
    ~Stream() { if (value) hipStreamDestroy(value); }
};

struct ExpertBlob {
    std::vector<uint8_t> host;
    std::unique_ptr<DeviceBuffer> device;
};

struct Assignment {
    int token = 0;
    int destination = 0;
};

size_t row_bytes(int64_t columns) {
    return ggml_row_size(GGML_TYPE_MXFP4, columns);
}

void make_experts(std::vector<ExpertBlob>& experts) {
    const size_t up_row = row_bytes(kLatent);
    const size_t down_row = row_bytes(kFeedForward);
    const size_t up_bytes = up_row * kFeedForward;
    const size_t down_bytes = down_row * kLatent;
    std::mt19937 rng(0x5a17);
    experts.resize(kExperts);
    for (int e = 0; e < kExperts; ++e) {
        ExpertBlob& expert = experts[(size_t) e];
        expert.host.resize(up_bytes + down_bytes);
        for (uint8_t& value : expert.host) value = (uint8_t) rng();

        // MXFP4 blocks contain one E8M0 exponent followed by sixteen packed E2M1 bytes.
        // Keep every exponent finite and in a range that exercises both small and large products.
        for (int64_t row = 0; row < kFeedForward; ++row)
            for (int64_t block = 0; block < kLatent / 32; ++block)
                expert.host[(size_t) row * up_row + (size_t) block * 17] = (uint8_t) (117 + rng() % 8);
        for (int64_t row = 0; row < kLatent; ++row)
            for (int64_t block = 0; block < kFeedForward / 32; ++block)
                expert.host[up_bytes + (size_t) row * down_row + (size_t) block * 17] =
                    (uint8_t) (117 + rng() % 8);

        expert.device = std::make_unique<DeviceBuffer>(expert.host.size());
        check(hipMemcpy(expert.device->data, expert.host.data(), expert.host.size(), hipMemcpyHostToDevice),
              "uploading expert blob");
    }
}

void make_routes(std::vector<int32_t>& bounds, std::vector<int32_t>& tokens,
                 std::vector<int32_t>& destinations, std::vector<unsigned long long>& grouped_blobs,
                 const std::vector<ExpertBlob>& experts, int& max_rows) {
    std::vector<std::vector<Assignment>> grouped((size_t) kExperts);
    for (int token = 0; token < kTokens; ++token) {
        for (int slot = 0; slot < kTopK; ++slot) {
            const int expert = (token + slot) % kExperts;
            grouped[(size_t) expert].push_back({token, token * kTopK + slot});
        }
    }

    bounds.assign((size_t) kExperts + 1, 0);
    grouped_blobs.resize(kExperts);
    max_rows = 0;
    for (int expert = 0; expert < kExperts; ++expert) {
        const auto& group = grouped[(size_t) expert];
        max_rows = std::max(max_rows, (int) group.size());
        bounds[(size_t) expert + 1] = bounds[(size_t) expert] + (int32_t) group.size();
        grouped_blobs[(size_t) expert] =
            (unsigned long long) (uintptr_t) experts[(size_t) expert].device->data;
        for (const Assignment& assignment : group) {
            tokens.push_back(assignment.token);
            destinations.push_back(assignment.destination);
        }
    }
}

double relative_l2(const std::vector<float>& actual, const std::vector<float>& expected) {
    double difference = 0.0;
    double reference = 0.0;
    for (size_t i = 0; i < actual.size(); ++i) {
        const double delta = (double) actual[i] - (double) expected[i];
        difference += delta * delta;
        reference += (double) expected[i] * (double) expected[i];
    }
    return std::sqrt(difference / std::max(reference, 1e-30));
}

bool all_finite_nonzero(const std::vector<float>& values) {
    double magnitude = 0.0;
    for (float value : values) {
        if (!std::isfinite(value)) return false;
        magnitude += std::fabs((double) value);
    }
    return magnitude > 1e-6;
}

int run_test() {
    int device_count = 0;
    if (hipGetDeviceCount(&device_count) != hipSuccess || device_count == 0) {
        (void) hipGetLastError();
        std::printf("no HIP device: skipped\n");
        return 77;
    }

    if (!kernels::native_expert_supported(kTypeMxfp4, kTypeMxfp4, kLatent, kFeedForward)) {
        std::fprintf(stderr, "GFX900 native expert kernel does not advertise the Mistral5 MXFP4 geometry\n");
        return 1;
    }
    if (!mmq::fits(kTypeMxfp4, kFeedForward) || !mmq::fits(kTypeMxfp4, kLatent)) {
        std::fprintf(stderr, "GFX900 MMQ has no MXFP4 tile for the Mistral5 up/down geometry\n");
        return 1;
    }

    std::vector<ExpertBlob> experts;
    make_experts(experts);

    std::vector<int32_t> bounds, route_tokens, destinations;
    std::vector<unsigned long long> grouped_blobs;
    int max_rows = 0;
    make_routes(bounds, route_tokens, destinations, grouped_blobs, experts, max_rows);

    std::vector<float> input((size_t) kTokens * kLatent);
    std::mt19937 rng(0x91e7);
    std::normal_distribution<float> activations(0.0f, 0.7f);
    for (float& value : input) value = activations(rng);

    Stream stream;
    DeviceBuffer input_device(input.size() * sizeof(float));
    DeviceBuffer native_xq(kernels::native_q8_1_bytes(kLatent, kTokens));
    DeviceBuffer native_group_ptrs(grouped_blobs.size() * sizeof(unsigned long long));
    DeviceBuffer group_bounds(bounds.size() * sizeof(int32_t));
    DeviceBuffer group_count(sizeof(int32_t));
    DeviceBuffer group_tokens(route_tokens.size() * sizeof(int32_t));
    DeviceBuffer group_destinations(destinations.size() * sizeof(int32_t));
    DeviceBuffer native_scratch(kernels::native_expert_scratch_bytes(kAssignments, kFeedForward));
    DeviceBuffer native_output((size_t) kAssignments * kLatent * sizeof(float));

    check(hipMemcpyAsync(input_device.data, input.data(), input.size() * sizeof(float),
                         hipMemcpyHostToDevice, stream.value), "uploading input rows");
    check(hipMemcpyAsync(native_group_ptrs.data, grouped_blobs.data(),
                         grouped_blobs.size() * sizeof(unsigned long long), hipMemcpyHostToDevice, stream.value),
          "uploading native expert pointers");
    check(hipMemcpyAsync(group_bounds.data, bounds.data(), bounds.size() * sizeof(int32_t),
                         hipMemcpyHostToDevice, stream.value), "uploading group bounds");
    const int32_t n_groups = kExperts;
    check(hipMemcpyAsync(group_count.data, &n_groups, sizeof(n_groups), hipMemcpyHostToDevice, stream.value),
          "uploading group count");
    check(hipMemcpyAsync(group_tokens.data, route_tokens.data(), route_tokens.size() * sizeof(int32_t),
                         hipMemcpyHostToDevice, stream.value), "uploading grouped token ids");
    check(hipMemcpyAsync(group_destinations.data, destinations.data(), destinations.size() * sizeof(int32_t),
                         hipMemcpyHostToDevice, stream.value), "uploading grouped destination ids");

    // Decode: the exact gateless MXFP4 dispatch used by Session::decode_experts.
    kernels::native_quantize_q8_1(input_device.as<float>(), native_xq.data, kLatent, kTokens, stream.value);
    kernels::NativeExpertLayout native_layout =
        kernels::native_expert_layout(kTypeMxfp4, kTypeMxfp4, kLatent, kFeedForward);
    kernels::native_expert_gateless(native_layout, kReluCap);
    kernels::native_expert_grouped(native_layout, native_group_ptrs.as<unsigned long long>(),
                                   group_bounds.as<int32_t>(), group_count.as<int32_t>(),
                                   group_destinations.as<int32_t>(), group_tokens.as<int32_t>(),
                                   kExperts, kAssignments, native_xq.data, native_scratch.data,
                                   native_output.as<float>(), stream.value);

    // Prefill: the exact gateless MXFP4 MMQ sequence used by PromptPath::experts.
    std::vector<const void*> host_up_ptrs((size_t) kExperts);
    std::vector<const void*> host_down_ptrs((size_t) kExperts);
    const size_t up_bytes = row_bytes(kLatent) * kFeedForward;
    for (int expert = 0; expert < kExperts; ++expert) {
        const uint8_t* base = (const uint8_t*) experts[(size_t) expert].device->data;
        host_up_ptrs[(size_t) expert] = base;
        host_down_ptrs[(size_t) expert] = base + up_bytes;
    }

    DeviceBuffer up_ptrs((size_t) kExperts * sizeof(void*));
    DeviceBuffer down_ptrs((size_t) kExperts * sizeof(void*));
    DeviceBuffer mmq_tokens(route_tokens.size() * sizeof(int32_t));
    DeviceBuffer mmq_destinations(destinations.size() * sizeof(int32_t));
    DeviceBuffer identity((size_t) kAssignments * sizeof(int32_t));
    DeviceBuffer mmq_xq(mmq::q8_bytes(kAssignments, kLatent));
    DeviceBuffer mmq_hidden((size_t) kAssignments * kFeedForward * sizeof(float));
    DeviceBuffer mmq_hidden_q(mmq::q8_bytes(kAssignments, kFeedForward));
    DeviceBuffer mmq_output((size_t) kAssignments * kLatent * sizeof(float));

    check(hipMemcpyAsync(up_ptrs.data, host_up_ptrs.data(), host_up_ptrs.size() * sizeof(void*),
                         hipMemcpyHostToDevice, stream.value), "uploading MMQ up pointers");
    check(hipMemcpyAsync(down_ptrs.data, host_down_ptrs.data(), host_down_ptrs.size() * sizeof(void*),
                         hipMemcpyHostToDevice, stream.value), "uploading MMQ down pointers");
    check(hipMemcpyAsync(mmq_tokens.data, route_tokens.data(), route_tokens.size() * sizeof(int32_t),
                         hipMemcpyHostToDevice, stream.value), "uploading MMQ token ids");
    check(hipMemcpyAsync(mmq_destinations.data, destinations.data(), destinations.size() * sizeof(int32_t),
                         hipMemcpyHostToDevice, stream.value), "uploading MMQ destination ids");
    mmq::iota(identity.as<int32_t>(), kAssignments, stream.value);
    mmq::quantize(input_device.as<float>(), mmq_tokens.as<int32_t>(), mmq_xq.data, kTypeMxfp4,
                  kLatent, kLatent, kAssignments, stream.value);

    mmq::load(kTypeMxfp4, kFeedForward);
    mmq::load(kTypeMxfp4, kLatent);
    mmq::Context mmq_context;
    mmq::Product up;
    up.type = kTypeMxfp4;
    up.w_rows = kFeedForward;
    up.w_cols = kLatent;
    up.w_ptrs = up_ptrs.as<const void*>();
    up.n = kExperts;
    up.xq = mmq_xq.data;
    up.bounds = group_bounds.as<int32_t>();
    up.ids = identity.as<int32_t>();
    up.total_rows = kAssignments;
    up.max_rows = max_rows;
    up.dst = mmq_hidden.as<float>();
    up.ld_dst = kFeedForward;
    mmq_context.run(up, stream.value);

    kernels::softcap_relu2(mmq_hidden.as<float>(), mmq_hidden.as<float>(),
                           (int64_t) kAssignments * kFeedForward, kReluCap, stream.value);
    mmq::quantize(mmq_hidden.as<float>(), nullptr, mmq_hidden_q.data, kTypeMxfp4,
                  kFeedForward, kFeedForward, kAssignments, stream.value);

    mmq::Product down = up;
    down.w_rows = kLatent;
    down.w_cols = kFeedForward;
    down.w_ptrs = down_ptrs.as<const void*>();
    down.xq = mmq_hidden_q.data;
    down.ids = mmq_destinations.as<int32_t>();
    down.dst = mmq_output.as<float>();
    down.ld_dst = kLatent;
    mmq_context.run(down, stream.value);

    check(hipStreamSynchronize(stream.value), "synchronizing Mistral5 MXFP4 expert paths");

    std::vector<float> native_result((size_t) kAssignments * kLatent);
    std::vector<float> prefill_result((size_t) kAssignments * kLatent);
    check(hipMemcpy(native_result.data(), native_output.data, native_result.size() * sizeof(float),
                    hipMemcpyDeviceToHost), "downloading native decode output");
    check(hipMemcpy(prefill_result.data(), mmq_output.data, prefill_result.size() * sizeof(float),
                    hipMemcpyDeviceToHost), "downloading MMQ prefill output");

    if (!all_finite_nonzero(native_result) || !all_finite_nonzero(prefill_result)) {
        std::fprintf(stderr, "Mistral5 MXFP4 expert output contains non-finite or all-zero values\n");
        return 1;
    }

    const double error = relative_l2(native_result, prefill_result);
    std::printf("Mistral5 MXFP4 gateless experts: decode vs prefill relative L2 %.6f (%d experts, %d assignments, %d latent, %d FF)\n",
                error, kExperts, kAssignments, kLatent, kFeedForward);
    if (error > 0.08) {
        std::fprintf(stderr, "Mistral5 MXFP4 decode/prefill parity failed: %.6f > 0.08\n", error);
        return 1;
    }
    return 0;
}

}  // namespace

int main() {
    try {
        return run_test();
    } catch (const std::exception& error) {
        std::fprintf(stderr, "mistral5_mxfp4_experts_test: %s\n", error.what());
        return 1;
    }
}
