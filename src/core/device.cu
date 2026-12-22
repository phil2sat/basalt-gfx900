// src/core/device.cu - the HIP side of the runtime core.
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/device.hpp"
#include "basalt/core/hip_arch.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstring>

namespace basalt::core {

namespace {

void check(hipError_t e, const char* what) {
    if (e != hipSuccess) {
        throw CudaError(std::string(what) + ": " + hipGetErrorString(e), (int) e);
    }
}

// A NaN pattern, not zero.  Zeros read from uninitialised memory are indistinguishable from real zeros in a
// dequantized weight or a masked attention score, which is exactly the kind of wrong-but-plausible value the
// Phase 1 harnesses kept catching.
__global__ void poison_kernel(float* p, uint64_t n_floats) {
    const uint64_t i = (uint64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n_floats) p[i] = __int_as_float(0x7fc00000);
}


}  // namespace

namespace {
std::atomic<int> g_plan_device{-1};   // plan_sms_device
std::atomic<int> g_plan_sms[64];      // per ordinal, 0 until read
}  // namespace

void plan_sms_device(int ordinal) { g_plan_device.store(ordinal, std::memory_order_relaxed); }

int plan_sms(int ordinal) {
    int dev = g_plan_device.load(std::memory_order_relaxed);
    if (dev < 0) dev = ordinal;
    if (dev < 0 && hipGetDevice(&dev) != hipSuccess) {
        (void) hipGetLastError();
        dev = 0;
    }
    if (dev < 0 || dev >= 64) dev = 0;
    int v = g_plan_sms[dev].load(std::memory_order_relaxed);
    if (v == 0) {
        if (hipDeviceGetAttribute(&v, hipDeviceAttributeMultiprocessorCount, dev) != hipSuccess || v <= 0) {
            (void) hipGetLastError();
            v = 1;
        }
        g_plan_sms[dev].store(v, std::memory_order_relaxed);
    }
    return v;
}

int device_count() {
    int count = 0;
    if (hipGetDeviceCount(&count) != hipSuccess) {
        (void) hipGetLastError();
        return 0;
    }
    return count < 0 ? 0 : count;
}

bool device_summary(int ordinal, std::string& name, std::string& detail) {
    hipDeviceProp_t p{};
    if (ordinal < 0 || ordinal >= device_count() || hipGetDeviceProperties(&p, ordinal) != hipSuccess) {
        (void) hipGetLastError();
        return false;
    }
    char buf[160];
std::snprintf(buf, sizeof(buf), "%s, %.1f GiB", p.gcnArchName,
                  (double) p.totalGlobalMem / (1024.0 * 1024 * 1024));
    name = p.name;
    detail = buf;
    return true;
}

bool device_pci_bus_id(int ordinal, std::string& id) {
    char buf[64] = {};
    if (ordinal < 0 || hipDeviceGetPCIBusId(buf, sizeof buf, ordinal) != hipSuccess) {
        (void) hipGetLastError();
        return false;
    }
    id = buf;
    return true;
}

DeviceRates device_rates(int ordinal) {
    (void) ordinal;
    return {};
}

namespace {

std::string device_fault(const char* call, hipError_t e, int ordinal) {
    return std::string(call) + ": " + hipGetErrorString(e) + " (code " + std::to_string((int) e) + "), device " +
           std::to_string(ordinal) + " of " + std::to_string(device_count());
}
}  // namespace

bool device_memory(int ordinal, uint64_t& free_bytes, uint64_t& total_bytes, std::string& why) {
    int previous = 0;
    hipError_t status = hipGetDevice(&previous);
    const int device = ordinal < 0 ? previous : ordinal;
    const char* operation = "hipGetDevice";
    if (status == hipSuccess && ordinal >= 0 && ordinal != previous) {
        operation = "hipSetDevice";
        status = hipSetDevice(ordinal);
    }
    size_t free_now = 0, total_now = 0;
    if (status == hipSuccess) {
        operation = "hipMemGetInfo";
        status = basalt::core::gpu_mem_info(&free_now, &total_now);
        if (ordinal >= 0 && ordinal != previous) {
            const hipError_t restore = hipSetDevice(previous);
            if (status == hipSuccess) status = restore;
        }
    }
    if (status != hipSuccess) {
        why = device_fault(operation, status, device);
        (void) hipGetLastError();
        return false;
    }
    free_bytes = free_now;
    total_bytes = total_now;
    return true;
}

bool devices_allocate(const std::vector<int>& ordinals, std::string& why) {
    for (int ordinal : ordinals) {
        uint64_t free_bytes = 0, total_bytes = 0;
        if (!device_memory(ordinal, free_bytes, total_bytes, why)) return false;
        int previous = 0;
        hipError_t status = hipGetDevice(&previous);
        if (status != hipSuccess) {
            why = device_fault("hipGetDevice", status, ordinal);
            (void) hipGetLastError();
            return false;
        }
        const int device = ordinal < 0 ? previous : ordinal;
        if (device != previous) status = hipSetDevice(device);
        void* allocation = nullptr;
        if (status == hipSuccess) status = hipMalloc(&allocation, 1ull << 20);
        if (allocation != nullptr) {
            const hipError_t free_status = hipFree(allocation);
            if (status == hipSuccess) status = free_status;
        }
        if (device != previous) {
            const hipError_t restore = hipSetDevice(previous);
            if (status == hipSuccess) status = restore;
        }
        if (status != hipSuccess) {
            why = device_fault("HIP allocation probe", status, device);
            (void) hipGetLastError();
            return false;
        }
    }
    return true;
}

double device_h2d_gbps(int ordinal) {
    constexpr size_t kBytes = 256ull << 20;
    constexpr int kCopies = 6;
    int previous = 0;
    if (ordinal < 0 || ordinal >= device_count() || hipGetDevice(&previous) != hipSuccess ||
        hipSetDevice(ordinal) != hipSuccess) {
        (void) hipGetLastError();
        return 0;
    }
    void* host = nullptr;
    void* device = nullptr;
    hipStream_t stream = nullptr;
    hipEvent_t events[kCopies + 1] = {};
    bool ok = hipHostMalloc(&host, kBytes, hipHostMallocPortable) == hipSuccess;
    ok = ok && hipMalloc(&device, kBytes) == hipSuccess;
    ok = ok && hipStreamCreate(&stream) == hipSuccess;
    for (hipEvent_t& event : events) {
        if (!ok) break;
        ok = hipEventCreate(&event) == hipSuccess;
    }
    double best = 0;
    if (ok) {
        ok = hipMemcpyAsync(device, host, kBytes, hipMemcpyHostToDevice, stream) == hipSuccess;
        ok = ok && hipStreamSynchronize(stream) == hipSuccess;
        ok = ok && hipEventRecord(events[0], stream) == hipSuccess;
        for (int i = 0; i < kCopies && ok; ++i) {
            ok = hipMemcpyAsync(device, host, kBytes, hipMemcpyHostToDevice, stream) == hipSuccess;
            ok = ok && hipEventRecord(events[i + 1], stream) == hipSuccess;
        }
        if (ok) ok = hipEventSynchronize(events[kCopies]) == hipSuccess;
        for (int i = 0; i < kCopies && ok; ++i) {
            float milliseconds = 0.0f;
            if (hipEventElapsedTime(&milliseconds, events[i], events[i + 1]) == hipSuccess &&
                milliseconds > 0.01f) {
                best = std::max(best, (double) kBytes / ((double) milliseconds * 1e-3) / 1e9);
            }
        }
    }
    for (hipEvent_t event : events) if (event != nullptr) (void) hipEventDestroy(event);
    if (stream != nullptr) (void) hipStreamDestroy(stream);
    if (device != nullptr) (void) hipFree(device);
    if (host != nullptr) (void) hipHostFree(host);
    (void) hipGetLastError();
    (void) hipSetDevice(previous);
    return best;
}

}  // namespace basalt::core


namespace basalt::core {

std::string device_code_error() {
    // every .cu of the engine is compiled for the same CMAKE_HIP_ARCHITECTURES, so this kernel stands for all
    hipFuncAttributes a{};
    const hipError_t e = hipFuncGetAttributes(&a, reinterpret_cast<const void*>(poison_kernel));
    if (e == hipSuccess) return {};
    (void) hipGetLastError();
    return hipGetErrorString(e);
}

DeviceInfo device_info(int ordinal) {
    int count = 0;
    check(hipGetDeviceCount(&count), "hipGetDeviceCount");
    if (count == 0) {
        throw CudaError("no HIP device is present; this build needs an AMD GPU of architecture " + hip_arch_name(), -1);
    }
    if (ordinal < 0 || ordinal >= count) {
        throw CudaError("device ordinal " + std::to_string(ordinal) + " is out of range (have " +
                            std::to_string(count) + ")",
                        -1);
    }
    DeviceInfo d;
    d.ordinal = ordinal;
    check(hipSetDevice(ordinal), "hipSetDevice");

    hipDeviceProp_t p{};
    check(hipGetDeviceProperties(&p, ordinal), "hipGetDeviceProperties");
    d.name = p.name;
    d.cc_major = 0;
    d.cc_minor = 0;
    d.multi_processor_count = p.multiProcessorCount;

    size_t free_b = 0, total_b = 0;
    check(basalt::core::gpu_mem_info(&free_b, &total_b), "hipMemGetInfo");
    d.free_bytes = free_b;
    d.total_bytes = total_b;

    check(hipDriverGetVersion(&d.driver_version), "hipDriverGetVersion");
    check(hipRuntimeGetVersion(&d.runtime_version), "hipRuntimeGetVersion");

    // The binary holds code for one GPU architecture only; reject a mismatch before the first kernel launch.
#if defined(BASALT_HIP)
    const std::string actual_hip_arch = hip_arch_base(p.gcnArchName);
    if (!hip_arch_is_ours(actual_hip_arch)) {
        throw CudaError("device " + d.name + " reports HIP arch " + actual_hip_arch +
                            "; this HIP build needs " + hip_arch_name(),
                        -1);
    }
#endif

    return d;
}

DeviceArena::DeviceArena(uint64_t bytes, int ordinal, bool poison)
    : capacity_(bytes), ordinal_(ordinal), poison_(poison) {
    if (bytes == 0) throw CudaError("DeviceArena of 0 bytes", -1);
    check(hipSetDevice(ordinal), "hipSetDevice");
    // One allocation for the whole region.  hipMalloc of a large block is the thing that can fail late, so it
    // happens once, here, before anything depends on it.
    check(hipMalloc(&base_, (size_t) bytes), "hipMalloc");
    if (poison_) {
        const int threads = 256;
        const uint64_t n = bytes / sizeof(float);
        const uint64_t blocks = (n + threads - 1) / threads;
        // gridDim.x is 32-bit, so a large region needs a loop.  12 GB of floats is 3e9 elements = 1.2e7
        // blocks, which fits, but the loop keeps it correct for any size rather than for today's sizes.
        const uint64_t max_blocks = 0x7FFFFFFFull;
        for (uint64_t b = 0; b < blocks; b += max_blocks) {
            const uint64_t chunk = (blocks - b < max_blocks) ? (blocks - b) : max_blocks;
            poison_kernel<<<(unsigned) chunk, threads>>>((float*) base_ + b * threads, n - b * threads);
            check(hipGetLastError(), "poison_kernel");
        }
        check(hipDeviceSynchronize(), "poison sync");
    }
}

DeviceArena::~DeviceArena() {
    if (base_) (void) hipFree(base_);          // best effort: a destructor must not throw
}

void* DeviceArena::alloc(uint64_t bytes, uint64_t align) {
    if (bytes == 0) return nullptr;
    if (align == 0 || (align & (align - 1)) != 0) {
        throw CudaError("DeviceArena::alloc alignment must be a power of two", -1);
    }
    const uint64_t start = (used_ + align - 1) & ~(align - 1);
    if (start + bytes > capacity_) {
        char msg[256];
        std::snprintf(msg, sizeof(msg),
                      "DeviceArena out of memory: asked for %llu B at offset %llu (align %llu) in a %llu B "
                      "region - the memory plan did not close",
                      (unsigned long long) bytes, (unsigned long long) start, (unsigned long long) align,
                      (unsigned long long) capacity_);
        throw CudaError(msg, -1);
    }
    used_ = start + bytes;
    return (char*) base_ + start;
}

}  // namespace basalt::core
