// src/core/device.cu - the HIP side of the runtime core.
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/device.hpp"
#include "basalt/core/hip_arch.hpp"
#include "basalt/core/hip_arch.hpp"
#include "basalt/platform/dynlib.hpp"

#include <hip/hip_runtime.h>
#include "basalt/kernels/wave32.hpp"
#include "basalt/kernels/hip_ops.hpp"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstring>

namespace basalt::core {

namespace {

void check(hipError_t e, const char* what) {
    if (e != hipSuccess) {
        throw HipError(std::string(what) + ": " + hipGetErrorString(e), (int) e);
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
#if defined(BASALT_HIP)
    std::snprintf(buf, sizeof(buf), "%s, %.1f GiB", p.gcnArchName,
                  (double) p.totalGlobalMem / (1024.0 * 1024 * 1024));
#else
    std::snprintf(buf, sizeof(buf), "compute capability %d.%d, %.1f GiB", p.major, p.minor,
                  (double) p.totalGlobalMem / (1024.0 * 1024 * 1024));
#endif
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
    DeviceRates r;
#if defined(BASALT_HIP)
    (void) ordinal;
    return r;
#else
    std::string bus;
    int sms = 0;
    if (!device_pci_bus_id(ordinal, bus) || hipDeviceGetAttribute(&sms, hipDeviceAttributeMultiprocessorCount, ordinal) != hipSuccess) {
        (void) hipGetLastError();
        return r;
    }
    const platform::DynLib lib = platform::DynLib::open_nvml();
    if (!lib) return r;
    const auto init = lib.sym<int (*)()>("nvmlInit_v2");
    const auto shut = lib.sym<int (*)()>("nvmlShutdown");
    const auto by_bus = lib.sym<int (*)(const char*, void**)>("nvmlDeviceGetHandleByPciBusId_v2");
    const auto gen = lib.sym<int (*)(void*, unsigned*)>("nvmlDeviceGetMaxPcieLinkGeneration");
    const auto width = lib.sym<int (*)(void*, unsigned*)>("nvmlDeviceGetCurrPcieLinkWidth");
    const auto clk = lib.sym<int (*)(void*, int, unsigned*)>("nvmlDeviceGetMaxClockInfo");
    if (!init || !by_bus || init() != 0) return r;
    void* h = nullptr;
    unsigned g = 0, w = 0, mhz = 0;
    if (by_bus(bus.c_str(), &h) == 0) {
        // per lane and direction, after line encoding: 8b/10b to generation 2, 128b/130b from generation 3 on
        static constexpr double kLaneBytes[] = {0, 0.25e9, 0.5e9, 0.985e9, 1.969e9, 3.938e9, 7.877e9};
        if (gen && width && gen(h, &g) == 0 && width(h, &w) == 0 && g >= 1 && g <= 6) r.link_bytes = kLaneBytes[g] * w;
        if (clk && clk(h, 1 /* NVML_CLOCK_SM */, &mhz) == 0) r.sm_hz = (double) sms * mhz * 1e6;
    }
    if (shut) shut();
    return r;
#endif
}

namespace {

std::string device_fault(const char* call, hipError_t e, int ordinal) {
    return std::string(call) + ": " + hipGetErrorString(e) + " (code " + std::to_string((int) e) + "), device " +
           std::to_string(ordinal) + " of " + std::to_string(device_count());
}

}  // namespace

bool device_memory(int ordinal, uint64_t& free_bytes, uint64_t& total_bytes, std::string& why) {
    int prev = 0;
    hipError_t e = hipGetDevice(&prev);
    const int at = ordinal < 0 ? prev : ordinal;
    const char* call = "hipGetDevice";
    if (e == hipSuccess && ordinal >= 0 && ordinal != prev) {
        call = "hipSetDevice";
        e = hipSetDevice(ordinal);
    }
    size_t f = 0, t = 0;
    if (e == hipSuccess) {
        call = "hipMemGetInfo";
        e = basalt::core::gpu_mem_info(&f, &t);
        if (ordinal >= 0 && ordinal != prev) hip_check_log(hipSetDevice(prev), "hipSetDevice");
    }
    if (e != hipSuccess) {
        why = device_fault(call, e, at);
        (void) hipGetLastError();
        return false;
    }
    free_bytes = f;
    total_bytes = t;
    return true;
}

bool devices_allocate(const std::vector<int>& ordinals, std::string& why) {
    for (int ordinal : ordinals) {
        uint64_t f = 0, t = 0;
        if (!device_memory(ordinal, f, t, why)) return false;
        int prev = 0;
        hip_check_log(hipGetDevice(&prev), "hipGetDevice");
        const int d = ordinal < 0 ? prev : ordinal;
        void* p = nullptr;
        hipError_t e = d == prev ? hipSuccess : hip_check_log(hipSetDevice(d), "hipSetDevice");
        if (e == hipSuccess) {
            e = hipMalloc(&p, 1ull << 20);
            if (e == hipSuccess) hip_check_log(hipFree(p), "hipFree");
            if (d != prev) hip_check_log(hipSetDevice(prev), "hipSetDevice");
        }
        if (e != hipSuccess) {
            why = device_fault("hipMalloc of 1 MiB", e, d);
            (void) hipGetLastError();
            return false;
        }
    }
    return true;
}

double device_h2d_gbps(int ordinal) {
    constexpr size_t kBytes = 256ull << 20;
    constexpr int kCopies = 6;
    int prev = 0;
    if (ordinal < 0 || ordinal >= device_count() || hipGetDevice(&prev) != hipSuccess || hipSetDevice(ordinal) != hipSuccess) {
        (void) hipGetLastError();
        return 0;
    }
    void* host = nullptr;
    void* dev = nullptr;
    hipStream_t st = nullptr;
    hipEvent_t ev[kCopies + 1] = {};
    bool ok = hipHostMalloc(&host, kBytes, hipHostMallocPortable) == hipSuccess;
    ok = ok && hipMalloc(&dev, kBytes) == hipSuccess && hipStreamCreate(&st) == hipSuccess;
    for (hipEvent_t& e : ev) ok = ok && hipEventCreate(&e) == hipSuccess;
    double best = 0;
    if (ok) {
        hip_check_log(hipMemcpyAsync(dev, host, kBytes, hipMemcpyHostToDevice, st), "hipMemcpyAsync");   // the copy engine and the link up
        hip_check_log(hipStreamSynchronize(st), "hipStreamSynchronize");
        hip_check_log(hipEventRecord(ev[0], st), "hipEventRecord");
        for (int i = 0; i < kCopies; ++i) {
            hip_check_log(hipMemcpyAsync(dev, host, kBytes, hipMemcpyHostToDevice, st), "hipMemcpyAsync");
            hip_check_log(hipEventRecord(ev[i + 1], st), "hipEventRecord");
        }
        if (hipEventSynchronize(ev[kCopies]) == hipSuccess)
            for (int i = 0; i < kCopies; ++i) {
                float ms = 0.f;
                if (hipEventElapsedTime(&ms, ev[i], ev[i + 1]) == hipSuccess && ms > 0.01f)
                    best = std::max(best, (double) kBytes / ((double) ms * 1e-3) / 1e9);
            }
    }
    for (hipEvent_t e : ev)
        if (e) hip_check_log(hipEventDestroy(e), "hipEventDestroy");
    if (st) hip_check_log(hipStreamDestroy(st), "hipStreamDestroy");
    if (dev) hip_check_log(hipFree(dev), "hipFree");
    if (host) hip_check_log(hipFreeHost(host), "hipFreeHost");
    (void) hipGetLastError();
    hip_check_log(hipSetDevice(prev), "hipSetDevice");
    return best;
}

}  // namespace basalt::core


namespace basalt::core {

std::string device_code_error() {
    // every .cu of the engine is compiled for the same CMAKE_HIP_ARCHITECTURES, so this kernel stands for all
    hipFuncAttributes a{};
    const hipError_t e = hipFuncGetAttributes(&a, (const void*) poison_kernel);
    if (e == hipSuccess) return {};
    (void) hipGetLastError();
    return hipGetErrorString(e);
}

DeviceInfo device_info(int ordinal) {
    int count = 0;
    check(hipGetDeviceCount(&count), "hipGetDeviceCount");
    if (count == 0) {
#if defined(BASALT_HIP)
        throw HipError("no HIP device is present; this build needs an AMD GPU of architecture " + hip_arch_name(), -1);
#else
        throw HipError("no HIP device is present; this build needs an NVIDIA GPU of compute capability " + hip_arch_name(), -1);
#endif
    }
    if (ordinal < 0 || ordinal >= count) {
        throw HipError("device ordinal " + std::to_string(ordinal) + " is out of range (have " +
                            std::to_string(count) + ")",
                        -1);
    }
    DeviceInfo d;
    d.ordinal = ordinal;
    check(hipSetDevice(ordinal), "hipSetDevice");

    hipDeviceProp_t p{};
    check(hipGetDeviceProperties(&p, ordinal), "hipGetDeviceProperties");
    d.name = p.name;
#if defined(BASALT_HIP)
    // HIP's major/minor compatibility fields are not NVIDIA compute capabilities.
    d.cc_major = 0;
    d.cc_minor = 0;
#else
    d.cc_major = p.major;
    d.cc_minor = p.minor;
#endif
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
        throw HipError("device " + d.name + " reports HIP arch " + actual_hip_arch +
                            "; this HIP build needs " + hip_arch_name(),
                        -1);
    }
#else
    if (!hip_arch_is_ours(d.cc_major, d.cc_minor)) {
        throw HipError("device " + d.name + " reports compute capability " + std::to_string(d.cc_major) + "." +
                            std::to_string(d.cc_minor) + "; this build needs an NVIDIA GPU of compute capability " +
                            hip_arch_name(),
                        -1);
    }
#endif
    return d;
}

DeviceArena::DeviceArena(uint64_t bytes, int ordinal, bool poison)
    : capacity_(bytes), ordinal_(ordinal), poison_(poison) {
    if (bytes == 0) throw HipError("DeviceArena of 0 bytes", -1);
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
    if (base_) hip_check_log(hipFree(base_), "hipFree");          // best effort: a destructor must not throw
}

void* DeviceArena::alloc(uint64_t bytes, uint64_t align) {
    if (bytes == 0) return nullptr;
    if (align == 0 || (align & (align - 1)) != 0) {
        throw HipError("DeviceArena::alloc alignment must be a power of two", -1);
    }
    const uint64_t start = (used_ + align - 1) & ~(align - 1);
    if (start + bytes > capacity_) {
        char msg[256];
        std::snprintf(msg, sizeof(msg),
                      "DeviceArena out of memory: asked for %llu B at offset %llu (align %llu) in a %llu B "
                      "region - the memory plan did not close",
                      (unsigned long long) bytes, (unsigned long long) start, (unsigned long long) align,
                      (unsigned long long) capacity_);
        throw HipError(msg, -1);
    }
    used_ = start + bytes;
    return (char*) base_ + start;
}

}  // namespace basalt::core
