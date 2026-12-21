// GFX900 HIP compatibility regression tests for CUDA-style device intrinsics.
#include "basalt/kernels/dp4a.hpp"

#include <cuda_runtime.h>

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

constexpr uint32_t kX = 0x80eeddccu;
constexpr uint32_t kY = 0xfedcba98u;
constexpr uint32_t kSelectorCount = 1u << 16;

uint32_t byte_perm_reference(uint32_t x, uint32_t y, uint32_t selector) {
    uint32_t result = 0;
    for (unsigned lane = 0; lane < 4; ++lane) {
        const unsigned select = (selector >> (lane * 4)) & 0x0fu;
        uint32_t value = 0;
        const unsigned index = select & 7u;
        const uint32_t source = index < 4u ? x : y;
        const uint32_t byte = (source >> (8u * (index & 3u))) & 0xffu;
        value = (select & 8u) != 0u ? ((byte & 0x80u) != 0u ? 0xffu : 0u) : byte;
        result |= value << (lane * 8u);
    }
    return result;
}

__global__ void byte_perm_kernel(uint32_t* output) {
    const uint32_t selector = blockIdx.x * blockDim.x + threadIdx.x;
    if (selector < kSelectorCount) output[selector] = __byte_perm(kX, kY, selector);
}

__global__ void native_dp4a_kernel(const uint32_t* a, const uint32_t* b, const int32_t* signed_acc,
                                    const uint32_t* unsigned_acc, int32_t* signed_output,
                                    uint32_t* unsigned_output, int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    signed_output[i] = basalt_dp4a(static_cast<int>(a[i]), static_cast<int>(b[i]), signed_acc[i]);
    unsigned_output[i] = basalt_dp4a(a[i], b[i], unsigned_acc[i]);
}

struct Wave64Output {
    int wave_size;
    int lane_id;
    int reduction;
    unsigned long long ballot;
    int subwave_reduction;
    unsigned long long subwave_ballot;
};

__global__ void wave64_semantics_kernel(Wave64Output* output) {
    const int lane = static_cast<int>(threadIdx.x % warpSize);
    const unsigned long long full_mask = 0xffffffffffffffffull;
    int sum = lane;
    for (int offset = warpSize / 2; offset > 0; offset >>= 1)
        sum += __shfl_xor_sync(full_mask, sum, offset, warpSize);
    const unsigned long long ballot = __ballot_sync(full_mask, lane == 0 || lane == 63);

    // Keep each 32-value Q8_1 format block isolated inside the physical Wave64.
    const unsigned long long subwave_mask = 0xffffffffull << (lane & 32);
    int subwave_sum = lane;
    for (int offset = 16; offset > 0; offset >>= 1)
        subwave_sum += __shfl_xor_sync(subwave_mask, subwave_sum, offset, 32);
    const int subwave_lane = lane & 31;
    const unsigned long long subwave_ballot =
        __ballot_sync(subwave_mask, subwave_lane == 0 || subwave_lane == 31);

    output[threadIdx.x] = Wave64Output{warpSize, lane, sum, ballot, subwave_sum, subwave_ballot};
}

bool test_native_wave64_semantics() {
    constexpr int kThreads = 64;
    Wave64Output* device_output = nullptr;
    if (!check(cudaMalloc(&device_output, kThreads * sizeof(Wave64Output)), "cudaMalloc Wave64 output"))
        return false;

    wave64_semantics_kernel<<<1, kThreads>>>(device_output);
    bool ok = check(cudaGetLastError(), "wave64_semantics_kernel launch") &&
              check(cudaDeviceSynchronize(), "wave64_semantics_kernel synchronize");

    std::array<Wave64Output, kThreads> actual{};
    if (ok) {
        ok = check(cudaMemcpy(actual.data(), device_output, sizeof(actual), cudaMemcpyDeviceToHost),
                   "cudaMemcpy Wave64 results");
    }
    if (ok) {
        constexpr unsigned long long kExpectedBallot = 0x8000000000000001ull;
        constexpr int kExpectedReduction = (63 * 64) / 2;
        constexpr int kExpectedSubwaveReduction[2] = {496, 1520};
        constexpr unsigned long long kExpectedSubwaveBallot[2] = {
            0x0000000080000001ull,
            0x8000000100000000ull
        };
        for (int lane = 0; lane < kThreads; ++lane) {
            const Wave64Output& value = actual[static_cast<size_t>(lane)];
            const int subwave = lane >> 5;
            if (value.wave_size != 64 || value.lane_id != lane ||
                value.reduction != kExpectedReduction || value.ballot != kExpectedBallot ||
                value.subwave_reduction != kExpectedSubwaveReduction[subwave] ||
                value.subwave_ballot != kExpectedSubwaveBallot[subwave]) {
                std::fprintf(stderr,
                             "native wave64 mismatch at lane %d: wave=%d lane=%d sum=%d ballot=%016llx subwave_sum=%d subwave_ballot=%016llx\\n",
                             lane, value.wave_size, value.lane_id, value.reduction, value.ballot,
                             value.subwave_reduction, value.subwave_ballot);
                ok = false;
                break;
            }
        }
    }

    return check(cudaFree(device_output), "cudaFree Wave64 output") && ok;
}

struct alignas(16) LoadInput {
    uint4 u4;
    float4 f4;
    uint2 u2;
    uint32_t u32;
    uint16_t u16;
    uint8_t u8;
};

struct alignas(16) LoadOutput {
    uint4 u4;
    float4 f4;
    uint2 u2;
    uint32_t u32;
    uint16_t u16;
    uint8_t u8;
};

__global__ void volatile_load_kernel(const LoadInput* input, LoadOutput* output) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    output->u4 = __ldcv(&input->u4);
    output->f4 = __ldcv(&input->f4);
    output->u2 = __ldcv(&input->u2);
    output->u32 = __ldcv(&input->u32);
    output->u16 = __ldcv(&input->u16);
    output->u8 = __ldcv(&input->u8);
}

bool check(cudaError_t status, const char* operation) {
    if (status == cudaSuccess) return true;
    std::fprintf(stderr, "%s: %s\n", operation, cudaGetErrorString(status));
    return false;
}

bool test_default_stream_async_copy() {
    constexpr size_t kBytes = 64;
    uint8_t* device_src = nullptr;
    uint8_t* device_dst = nullptr;
    cudaStream_t stream = nullptr;

    bool ok = check(cudaMalloc(&device_src, kBytes), "cudaMalloc default-stream source") &&
              check(cudaMalloc(&device_dst, kBytes), "cudaMalloc default-stream destination");

    auto verify = [&](uint8_t expected, const char* operation) {
        std::array<uint8_t, kBytes> actual{};
        if (!check(cudaMemcpy(actual.data(), device_dst, kBytes, cudaMemcpyDeviceToHost), operation)) return false;
        for (uint8_t value : actual) {
            if (value != expected) {
                std::fprintf(stderr, "%s: expected byte 0x%02x, got 0x%02x\n",
                             operation, expected, value);
                return false;
            }
        }
        return true;
    };

    // CUDA's four-argument overload uses the default stream.
    if (ok) ok = check(cudaMemset(device_src, 0x5a, kBytes), "cudaMemset four-argument source") &&
                 check(cudaMemcpyAsync(device_dst, device_src, kBytes, cudaMemcpyDeviceToDevice),
                       "cudaMemcpyAsync four-argument overload") &&
                 check(cudaDeviceSynchronize(), "four-argument copy synchronize") &&
                 verify(0x5a, "four-argument copy result");

    // CUDA also accepts integer literal zero as an explicit null stream.
    if (ok) ok = check(cudaMemset(device_src, 0xa5, kBytes), "cudaMemset integer-zero source") &&
                 check(cudaMemcpyAsync(device_dst, device_src, kBytes, cudaMemcpyDeviceToDevice, 0),
                       "cudaMemcpyAsync with integer null stream") &&
                 check(cudaDeviceSynchronize(), "integer-zero copy synchronize") &&
                 verify(0xa5, "integer-zero copy result");

    // A real HIP stream must continue to pass through without conversion.
    if (ok) ok = check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking),
                       "cudaStreamCreateWithFlags default-stream test") &&
                 check(cudaMemset(device_src, 0x3c, kBytes), "cudaMemset explicit-stream source") &&
                 check(cudaDeviceSynchronize(), "explicit-stream source synchronize") &&
                 check(cudaMemcpyAsync(device_dst, device_src, kBytes, cudaMemcpyDeviceToDevice, stream),
                       "cudaMemcpyAsync with explicit stream") &&
                 check(cudaStreamSynchronize(stream), "explicit-stream copy synchronize") &&
                 verify(0x3c, "explicit-stream copy result");

    bool freed = true;
    if (stream) freed = check(cudaStreamDestroy(stream), "cudaStreamDestroy default-stream test") && freed;
    if (device_dst) freed = check(cudaFree(device_dst), "cudaFree default-stream destination") && freed;
    if (device_src) freed = check(cudaFree(device_src), "cudaFree default-stream source") && freed;
    return freed && ok;
}
bool test_byte_perm() {
    uint32_t* device_output = nullptr;
    if (!check(cudaMalloc(&device_output, kSelectorCount * sizeof(uint32_t)), "cudaMalloc byte_perm")) return false;

    byte_perm_kernel<<<(kSelectorCount + 255u) / 256u, 256>>>(device_output);
    bool ok = check(cudaGetLastError(), "byte_perm_kernel launch") &&
              check(cudaDeviceSynchronize(), "byte_perm_kernel synchronize");

    std::vector<uint32_t> actual(kSelectorCount);
    if (ok) ok = check(cudaMemcpy(actual.data(), device_output, actual.size() * sizeof(uint32_t),
                                  cudaMemcpyDeviceToHost), "cudaMemcpy byte_perm results");
    if (ok) {
        for (uint32_t selector = 0; selector < kSelectorCount; ++selector) {
            const uint32_t expected = byte_perm_reference(kX, kY, selector);
            if (actual[selector] != expected) {
                std::fprintf(stderr, "__byte_perm mismatch: selector=%04x expected=%08x actual=%08x\n",
                             selector, expected, actual[selector]);
                ok = false;
                break;
            }
        }
    }

    const cudaError_t free_status = cudaFree(device_output);
    return check(free_status, "cudaFree byte_perm") && ok;
}

uint32_t abs4_reference(uint32_t value) {
    uint32_t result = 0;
    for (unsigned lane = 0; lane < 4; ++lane) {
        int byte = static_cast<int>((value >> (lane * 8u)) & 0xffu);
        if ((byte & 0x80) != 0) byte -= 0x100;
        const uint32_t magnitude = static_cast<uint32_t>(byte < 0 ? -byte : byte);
        result |= (magnitude & 0xffu) << (lane * 8u);
    }
    return result;
}

unsigned int sum_unsigned_bytes(uint32_t value) {
    unsigned int sum = 0;
    for (unsigned lane = 0; lane < 4; ++lane) sum += (value >> (lane * 8u)) & 0xffu;
    return sum;
}

__global__ void byte_abs_kernel(const uint32_t* input, uint32_t* absolute, unsigned int* sums, int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const unsigned int magnitude = __vabs4(input[i]);
    absolute[i] = magnitude;
    sums[i] = __dp4a(magnitude, 0x01010101u, 0u);
}

bool test_byte_abs_and_unsigned_dp4a() {
    std::vector<uint32_t> input;
    input.reserve(264);
    for (unsigned value = 0; value < 256; ++value) {
        input.push_back(value * 0x01010101u);
    }
    input.insert(input.end(), {
        0x80808080u,
        0x7f7f7f7fu,
        0xff00017fu,
        0x01020304u,
        0x807f80ffu,
        0x80ff017fu,
        0x00000000u,
        0xffffffffu
    });

    uint32_t* device_input = nullptr;
    uint32_t* device_absolute = nullptr;
    unsigned int* device_sums = nullptr;
    bool ok = check(cudaMalloc(&device_input, input.size() * sizeof(uint32_t)), "cudaMalloc abs4 input") &&
              check(cudaMalloc(&device_absolute, input.size() * sizeof(uint32_t)), "cudaMalloc abs4 output") &&
              check(cudaMalloc(&device_sums, input.size() * sizeof(unsigned int)), "cudaMalloc abs4 sums");
    if (ok) {
        ok = check(cudaMemcpy(device_input, input.data(), input.size() * sizeof(uint32_t), cudaMemcpyHostToDevice),
                   "cudaMemcpy abs4 input");
    }
    if (ok) {
        byte_abs_kernel<<<(input.size() + 127u) / 128u, 128>>>(device_input, device_absolute, device_sums,
                                                               static_cast<int>(input.size()));
        ok = check(cudaGetLastError(), "byte_abs_kernel launch") &&
             check(cudaDeviceSynchronize(), "byte_abs_kernel synchronize");
    }

    std::vector<uint32_t> actual_absolute(input.size());
    std::vector<unsigned int> actual_sums(input.size());
    if (ok) {
        ok = check(cudaMemcpy(actual_absolute.data(), device_absolute, actual_absolute.size() * sizeof(uint32_t),
                              cudaMemcpyDeviceToHost), "cudaMemcpy abs4 output") &&
             check(cudaMemcpy(actual_sums.data(), device_sums, actual_sums.size() * sizeof(unsigned int),
                              cudaMemcpyDeviceToHost), "cudaMemcpy abs4 sums");
    }
    if (ok) {
        for (size_t i = 0; i < input.size(); ++i) {
            const uint32_t expected_absolute = abs4_reference(input[i]);
            const unsigned int expected_sum = sum_unsigned_bytes(expected_absolute);
            if (actual_absolute[i] != expected_absolute || actual_sums[i] != expected_sum) {
                std::fprintf(stderr,
                             "__vabs4/__dp4a mismatch: input=%08x expected_abs=%08x actual_abs=%08x "
                             "expected_sum=%u actual_sum=%u\n",
                             input[i], expected_absolute, actual_absolute[i], expected_sum, actual_sums[i]);
                ok = false;
                break;
            }
        }
    }

    bool freed = true;
    if (device_sums) freed = check(cudaFree(device_sums), "cudaFree abs4 sums") && freed;
    if (device_absolute) freed = check(cudaFree(device_absolute), "cudaFree abs4 output") && freed;
    if (device_input) freed = check(cudaFree(device_input), "cudaFree abs4 input") && freed;
    return freed && ok;
}

bool test_native_gfx900_dp4a() {
    constexpr int kCount = 257;
    std::vector<uint32_t> a(kCount), b(kCount), unsigned_acc(kCount), unsigned_output(kCount);
    std::vector<int32_t> signed_acc(kCount), signed_output(kCount);
    uint32_t state = 0x9e3779b9u;
    for (int i = 0; i < kCount; ++i) {
        state = state * 1664525u + 1013904223u;
        a[i] = state;
        state = state * 1664525u + 1013904223u;
        b[i] = state;
        signed_acc[i] = i * 31 - 4000;
        unsigned_acc[i] = static_cast<uint32_t>(i) * 7919u;
    }

    uint32_t *da = nullptr, *db = nullptr, *dua = nullptr, *duo = nullptr;
    int32_t *dsa = nullptr, *dso = nullptr;
    bool ok = check(cudaMalloc(&da, kCount * sizeof(uint32_t)), "native dp4a a") &&
              check(cudaMalloc(&db, kCount * sizeof(uint32_t)), "native dp4a b") &&
              check(cudaMalloc(&dua, kCount * sizeof(uint32_t)), "native dp4a unsigned accumulator") &&
              check(cudaMalloc(&duo, kCount * sizeof(uint32_t)), "native dp4a unsigned output") &&
              check(cudaMalloc(&dsa, kCount * sizeof(int32_t)), "native dp4a signed accumulator") &&
              check(cudaMalloc(&dso, kCount * sizeof(int32_t)), "native dp4a signed output");
    if (ok) {
        ok = check(cudaMemcpy(da, a.data(), kCount * sizeof(uint32_t), cudaMemcpyHostToDevice), "native dp4a upload a") &&
             check(cudaMemcpy(db, b.data(), kCount * sizeof(uint32_t), cudaMemcpyHostToDevice), "native dp4a upload b") &&
             check(cudaMemcpy(dua, unsigned_acc.data(), kCount * sizeof(uint32_t), cudaMemcpyHostToDevice), "native dp4a upload unsigned accumulator") &&
             check(cudaMemcpy(dsa, signed_acc.data(), kCount * sizeof(int32_t), cudaMemcpyHostToDevice), "native dp4a upload signed accumulator");
    }
    if (ok) {
        native_dp4a_kernel<<<(kCount + 127) / 128, 128>>>(da, db, dsa, dua, dso, duo, kCount);
        ok = check(cudaGetLastError(), "native dp4a launch") &&
             check(cudaDeviceSynchronize(), "native dp4a synchronize") &&
             check(cudaMemcpy(signed_output.data(), dso, kCount * sizeof(int32_t), cudaMemcpyDeviceToHost), "native dp4a download signed") &&
             check(cudaMemcpy(unsigned_output.data(), duo, kCount * sizeof(uint32_t), cudaMemcpyDeviceToHost), "native dp4a download unsigned");
    }
    if (ok) {
        for (int i = 0; i < kCount; ++i) {
            int32_t expected_signed = signed_acc[i];
            uint32_t expected_unsigned = unsigned_acc[i];
            for (int lane = 0; lane < 4; ++lane) {
                const int8_t sa = static_cast<int8_t>((a[i] >> (lane * 8)) & 0xffu);
                const int8_t sb = static_cast<int8_t>((b[i] >> (lane * 8)) & 0xffu);
                expected_signed += static_cast<int32_t>(sa) * static_cast<int32_t>(sb);
                const uint32_t ua = (a[i] >> (lane * 8)) & 0xffu;
                const uint32_t ub = (b[i] >> (lane * 8)) & 0xffu;
                expected_unsigned += ua * ub;
            }
            if (signed_output[i] != expected_signed || unsigned_output[i] != expected_unsigned) {
                std::fprintf(stderr, "native GFX900 dp4a mismatch at %d: signed %d/%d unsigned %u/%u\\n",
                             i, expected_signed, signed_output[i], expected_unsigned, unsigned_output[i]);
                ok = false;
                break;
            }
        }
    }

    bool freed = true;
    if (dso) freed = check(cudaFree(dso), "native dp4a free signed output") && freed;
    if (dsa) freed = check(cudaFree(dsa), "native dp4a free signed accumulator") && freed;
    if (duo) freed = check(cudaFree(duo), "native dp4a free unsigned output") && freed;
    if (dua) freed = check(cudaFree(dua), "native dp4a free unsigned accumulator") && freed;
    if (db) freed = check(cudaFree(db), "native dp4a free b") && freed;
    if (da) freed = check(cudaFree(da), "native dp4a free a") && freed;
    return freed && ok;
}

bool test_volatile_vector_loads() {
    LoadInput input{};
    const uint32_t u4[4] = {0x01234567u, 0x89abcdefu, 0x76543210u, 0xfedcba98u};
    const uint32_t f4_bits[4] = {0x3f800000u, 0xc0200000u, 0x41200000u, 0x00000001u};
    const uint32_t u2[2] = {0xdeadbeefu, 0x13579bdfu};
    std::memcpy(&input.u4, u4, sizeof(u4));
    std::memcpy(&input.f4, f4_bits, sizeof(f4_bits));
    std::memcpy(&input.u2, u2, sizeof(u2));
    input.u32 = 0xa5c39e71u;
    input.u16 = 0xb62du;
    input.u8 = 0xe7u;

    LoadInput* device_input = nullptr;
    LoadOutput* device_output = nullptr;
    if (!check(cudaMalloc(&device_input, sizeof(LoadInput)), "cudaMalloc load input") ||
        !check(cudaMalloc(&device_output, sizeof(LoadOutput)), "cudaMalloc load output")) {
        if (device_input) cudaFree(device_input);
        if (device_output) cudaFree(device_output);
        return false;
    }

    bool ok = check(cudaMemcpy(device_input, &input, sizeof(input), cudaMemcpyHostToDevice), "cudaMemcpy load input");
    if (ok) {
        volatile_load_kernel<<<1, 1>>>(device_input, device_output);
        ok = check(cudaGetLastError(), "volatile_load_kernel launch") &&
             check(cudaDeviceSynchronize(), "volatile_load_kernel synchronize");
    }

    LoadOutput output{};
    if (ok) ok = check(cudaMemcpy(&output, device_output, sizeof(output), cudaMemcpyDeviceToHost),
                       "cudaMemcpy load output");
    if (ok) {
        ok = std::memcmp(&input.u4, &output.u4, sizeof(input.u4)) == 0 &&
             std::memcmp(&input.f4, &output.f4, sizeof(input.f4)) == 0 &&
             std::memcmp(&input.u2, &output.u2, sizeof(input.u2)) == 0 &&
             input.u32 == output.u32 && input.u16 == output.u16 && input.u8 == output.u8;
        if (!ok) std::fprintf(stderr, "__ldcv scalar/vector bit patterns differ\n");
    }

    const cudaError_t out_status = cudaFree(device_output);
    const cudaError_t in_status = cudaFree(device_input);
    return check(out_status, "cudaFree load output") && check(in_status, "cudaFree load input") && ok;
}

}  // namespace

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) return 77;
    if (!test_native_wave64_semantics() || !test_default_stream_async_copy() || !test_byte_perm() ||
        !test_byte_abs_and_unsigned_dp4a() || !test_native_gfx900_dp4a() ||
        !test_volatile_vector_loads()) return 1;
    std::puts("GFX900 native HIP Wave64: PASS");
    return 0;
}
