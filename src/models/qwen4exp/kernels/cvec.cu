// src/models/qwen4exp/kernels/cvec.cu - see include/basalt/models/qwen4exp/kernels/cvec.hpp.
#include "basalt/core/device_copy.hpp"
#include "basalt/models/qwen4exp/kernels/cvec.hpp"

#include <hip/hip_runtime.h>

#include <stdexcept>

namespace basalt::kernels {
namespace {

constexpr int THREADS = 256;
constexpr int kCvecWave = 64;
constexpr unsigned long long kCvecMask = 0xffffffffffffffffull;
constexpr int MAXK = 16;   // n_embd up to 4096, held in registers between the dot and the update

Cvec g_cvec;                 // the description; its device pointers are the uploading device's
bool g_on_host = false;
// the tables on every device that holds them (a layer split applies the vector on several)
constexpr int kDevices = 64;
struct DevTables { float* dir = nullptr; float* s = nullptr; int* on = nullptr; };
DevTables g_dev[kDevices];
std::vector<float> g_dir_host, g_s_host;
int cur_device() {
    int d = 0;
    if (hipGetDevice(&d) != hipSuccess || d < 0 || d >= kDevices) d = 0;
    return d;
}
bool free_tables(DevTables& tables, std::string& err) {
    bool ok = true;
    const auto release = [&](auto*& pointer, const char* name) {
        if (pointer == nullptr) return;
        const hipError_t status = hipFree(pointer);
        if (status == hipSuccess) {
            pointer = nullptr;
        } else {
            if (!err.empty()) err += "; ";
            err += std::string(name) + ": " + hipGetErrorString(status);
            ok = false;
        }
    };
    release(tables.dir, "hipFree control-vector direction");
    release(tables.s, "hipFree control-vector scale");
    release(tables.on, "hipFree control-vector flag");
    return ok;
}

bool upload_here(std::string& err) {
    DevTables& tables = g_dev[cur_device()];
    if (tables.dir != nullptr) return true;

    const int flag = g_on_host ? 1 : 0;
    hipError_t status = hipMalloc(&tables.dir, g_dir_host.size() * sizeof(float));
    if (status == hipSuccess) status = hipMalloc(&tables.s, g_s_host.size() * sizeof(float));
    if (status == hipSuccess) status = hipMalloc(&tables.on, sizeof(int));
    if (status == hipSuccess) {
        status = basalt::core::device_copy(tables.dir, g_dir_host.data(), g_dir_host.size() * sizeof(float),
                                           hipMemcpyHostToDevice);
    }
    if (status == hipSuccess) {
        status = basalt::core::device_copy(tables.s, g_s_host.data(), g_s_host.size() * sizeof(float),
                                           hipMemcpyHostToDevice);
    }
    if (status == hipSuccess) {
        status = basalt::core::device_copy(tables.on, &flag, sizeof(int), hipMemcpyHostToDevice);
    }
    if (status != hipSuccess) {
        err = std::string("control vector upload failed: ") + hipGetErrorString(status);
        std::string cleanup_error;
        if (!free_tables(tables, cleanup_error)) err += "; cleanup failed: " + cleanup_error;
        (void) hipGetLastError();
        return false;
    }
    return true;
}

// the fused hyper-connection read's gate (fused_gr.cu), so a write done here is bitwise the one it would have folded
__device__ __forceinline__ float sigmoidf_(float x) { return 1.0f / (1.0f + __expf(-x)); }

// one block per (stream, token): the pending write, then h . v over the stream, then the update
__global__ void cvec_kernel(float* __restrict__ R, const float* __restrict__ dir, const float* __restrict__ s_l,
                            const int* __restrict__ on, int mode, int64_t layer, int n, int hc, int64_t r_ld,
                            const float* __restrict__ bo, int64_t bo_ld, const float* __restrict__ inj,
                            int64_t inj_ld, int write) {
    const int c = blockIdx.x;
    const int64_t t = blockIdx.y;
    float* r = R + t * r_ld + (int64_t) c * n;
    const float s = s_l[layer];
    const bool steer = *on != 0 && s != 0.0f;   // uniform over the block
    if (!steer && !write) return;
    const float* v = dir + layer * n;
    const float w = write ? 2.0f * sigmoidf_(inj[t * inj_ld + c] / (float) hc) : 0.0f;
    const float* b = write ? bo + t * bo_ld : nullptr;
    float x[MAXK];
    float dot = 0.0f;
#pragma unroll
    for (int k = 0; k < MAXK; ++k) {
        const int d = threadIdx.x + k * THREADS;
        if (d < n) {
            float xv = r[d];
            if (write) xv = fmaf(b[d], w, xv);
            x[k] = xv;
            if (steer && mode == 0) dot = fmaf(xv, v[d], dot);
        }
    }
    if (steer && mode == 0) {
        __shared__ float part[THREADS / kCvecWave];
#pragma unroll
        for (int o = kCvecWave / 2; o > 0; o >>= 1)
            dot += __shfl_xor_sync(kCvecMask, dot, o, kCvecWave);
        if ((threadIdx.x % kCvecWave) == 0) part[threadIdx.x / kCvecWave] = dot;
        __syncthreads();
        if (threadIdx.x < kCvecWave) {
            float p = threadIdx.x < THREADS / kCvecWave ? part[threadIdx.x] : 0.0f;
#pragma unroll
            for (int o = kCvecWave / 2; o > 0; o >>= 1)
                p += __shfl_xor_sync(kCvecMask, p, o, kCvecWave);
            if (threadIdx.x == 0) part[0] = p;
        }
        __syncthreads();
        dot = part[0] * s;   // s (h . v)
    }
#pragma unroll
    for (int k = 0; k < MAXK; ++k) {
        const int d = threadIdx.x + k * THREADS;
        if (d < n) {
            float xv = x[k];
            if (steer) xv = mode == 0 ? fmaf(-dot, v[d], xv) : xv + v[d];
            r[d] = xv;
        }
    }
}

}  // namespace

const Cvec& cvec() { return g_cvec; }

bool cvec_upload(const std::vector<float>& dir, const std::vector<float>& s, int mode, int first, int last,
                 int64_t n_embd, int64_t hc, std::string& err) {
    if (n_embd < 1 || n_embd > (int64_t) THREADS * MAXK) {
        err = "control vector: unsupported n_embd";
        return false;
    }
    if (s.empty() || dir.size() != s.size() * (size_t) n_embd) {
        err = "control vector: bad table sizes";
        return false;
    }

    int previous = 0;
    hipError_t status = hipGetDevice(&previous);
    if (status != hipSuccess) {
        err = std::string("control vector: hipGetDevice failed: ") + hipGetErrorString(status);
        (void) hipGetLastError();
        return false;
    }

    for (int device = 0; device < kDevices; ++device) {
        DevTables& tables = g_dev[device];
        if (tables.dir == nullptr && tables.s == nullptr && tables.on == nullptr) continue;

        status = hipSetDevice(device);
        if (status != hipSuccess) {
            err = std::string("control vector: hipSetDevice failed: ") + hipGetErrorString(status);
            (void) hipGetLastError();
            break;
        }
        status = hipDeviceSynchronize();
        if (status != hipSuccess) {
            err = std::string("control vector: device synchronization failed: ") + hipGetErrorString(status);
            (void) hipGetLastError();
            break;
        }
        if (!free_tables(tables, err)) break;
    }

    const hipError_t restore_status = hipSetDevice(previous);
    if (restore_status != hipSuccess) {
        if (!err.empty()) err += "; ";
        err += std::string("control vector: restoring device failed: ") + hipGetErrorString(restore_status);
        (void) hipGetLastError();
    }
    if (!err.empty()) return false;

    g_dir_host = dir;
    g_s_host = s;
    g_on_host = true;
    if (!upload_here(err)) return false;

    const DevTables& tables = g_dev[cur_device()];
    g_cvec.dir = tables.dir;
    g_cvec.s = tables.s;
    g_cvec.on = tables.on;
    g_cvec.mode = mode;
    g_cvec.first = first;
    g_cvec.last = last;
    g_cvec.n_embd = n_embd;
    g_cvec.hc = hc;
    g_cvec.steered.assign(s.size(), false);
    for (size_t layer = 0; layer < s.size(); ++layer) g_cvec.steered[layer] = s[layer] != 0.0f;
    return true;
}

bool cvec_replicate(std::string& err) { return !g_cvec.loaded() || upload_here(err); }

void cvec_set_enabled(bool on) {
    if (!g_cvec.loaded() || on == g_on_host) return;

    int previous = 0;
    hipError_t status = hipGetDevice(&previous);
    if (status != hipSuccess) {
        (void) hipGetLastError();
        throw std::runtime_error(std::string("control vector: hipGetDevice failed: ") + hipGetErrorString(status));
    }

    const int value = on ? 1 : 0;
    const int old_value = g_on_host ? 1 : 0;
    std::vector<int> updated_devices;
    std::string failure;

    for (int device = 0; device < kDevices; ++device) {
        if (g_dev[device].on == nullptr) continue;

        status = hipSetDevice(device);
        if (status == hipSuccess) status = hipDeviceSynchronize();
        if (status == hipSuccess) {
            status = basalt::core::device_copy(g_dev[device].on, &value, sizeof(int), hipMemcpyHostToDevice);
        }
        if (status != hipSuccess) {
            failure = std::string("control vector: updating device ") + std::to_string(device) + ": " +
                      hipGetErrorString(status);
            (void) hipGetLastError();
            break;
        }
        updated_devices.push_back(device);
    }

    if (!failure.empty()) {
        for (int device : updated_devices) {
            hipError_t rollback = hipSetDevice(device);
            if (rollback == hipSuccess) rollback = hipDeviceSynchronize();
            if (rollback == hipSuccess) {
                rollback = basalt::core::device_copy(g_dev[device].on, &old_value, sizeof(int), hipMemcpyHostToDevice);
            }
            if (rollback != hipSuccess) {
                failure += std::string("; rollback on device ") + std::to_string(device) + " failed: " +
                           hipGetErrorString(rollback);
                (void) hipGetLastError();
            }
        }
    }

    const hipError_t restore_status = hipSetDevice(previous);
    if (restore_status != hipSuccess) {
        if (!failure.empty()) failure += "; ";
        failure += std::string("control vector: restoring device failed: ") + hipGetErrorString(restore_status);
        (void) hipGetLastError();
    }
    if (!failure.empty()) throw std::runtime_error(failure);
    g_on_host = on;
}

bool cvec_enabled() { return g_cvec.loaded() && g_on_host; }

void cvec_apply(float* R, int64_t layer, int64_t T, int64_t r_ld, const float* bo, int64_t bo_ld, const float* inj,
                int64_t inj_ld, bool write, void* stream) {
    if (!g_cvec.loaded() || T < 1) return;
    const DevTables& t = g_dev[cur_device()];
    if (t.dir == nullptr) throw std::runtime_error("cvec_apply: the control vector is not on this device (cvec_replicate)");
    const dim3 grid((unsigned) g_cvec.hc, (unsigned) T);
    cvec_kernel<<<grid, THREADS, 0, reinterpret_cast<hipStream_t>(stream)>>>(R, t.dir, t.s, t.on, g_cvec.mode, layer,
                                                            (int) g_cvec.n_embd, (int) g_cvec.hc, r_ld, bo, bo_ld,
                                                            inj, inj_ld, write ? 1 : 0);
    if (hipPeekAtLastError() != hipSuccess) throw std::runtime_error("cvec_apply: launch failed");
}

}  // namespace basalt::kernels
