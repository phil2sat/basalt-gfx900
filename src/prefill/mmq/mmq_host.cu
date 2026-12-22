// Native HIP host support for the GFX900 MMQ kernels.
#include "mmq_common.cuh"

#include "basalt/core/device.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/log.hpp"

#include <hip/hip_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <vector>

[[noreturn]] void ggml_mmq_error(const char* statement, const char* function, const char* file, int line,
                                 const char* message) {
    basalt::log::error("basalt", "mmq: %s: %s\n  in %s at %s:%d", message, statement, function, file, line);
    std::abort();
}

int ggml_mmq_get_device() {
    int device = 0;
    HIP_CHECK(hipGetDevice(&device));
    return device;
}

void ggml_mmq_func_load(const void* symbol) {
    // HIP modules resolve kernel symbols when loaded; no separate driver load is needed.
    (void) symbol;
}

const ggml_mmq_device_info& ggml_mmq_info() {
    static const ggml_mmq_device_info info = [] {
        ggml_mmq_device_info result{};
        int device_count = 0;
        const hipError_t count_status = hipGetDeviceCount(&device_count);
        if (count_status != hipSuccess) {
            (void) hipGetLastError();
            return result;
        }

        result.device_count = std::min(device_count, GGML_MMQ_MAX_DEVICES);
        for (int device = 0; device < result.device_count; ++device) {
            const auto get_attribute = [device](hipDeviceAttribute_t attribute) {
                int value = 0;
                HIP_CHECK(hipDeviceGetAttribute(&value, attribute, device));
                return value;
            };

            auto& properties = result.devices[device];
            properties.smpbo = static_cast<size_t>(
                get_attribute(hipDeviceAttributeMaxSharedMemoryPerBlock));
            properties.nsm = basalt::core::plan_sms(device);
            properties.warp_size = get_attribute(hipDeviceAttributeWarpSize);
        }
        return result;
    }();
    return info;
}

namespace {

// Scratch buffers are cached because MMQ stream-k fixup repeatedly requests the same sizes.
struct CachingPool final : ggml_mmq_pool {
    explicit CachingPool(int device) : device_(device) {}

    struct Buffer {
        void* pointer;
        size_t size;
        bool used;
    };

    int device_;
    std::vector<Buffer> buffers_;
    std::mutex mutex_;

    void* alloc(size_t size, size_t* actual_size) override {
        std::lock_guard<std::mutex> lock(mutex_);
        for (auto& buffer : buffers_) {
            if (!buffer.used && buffer.size >= size) {
                buffer.used = true;
                *actual_size = buffer.size;
                return buffer.pointer;
            }
        }

        const basalt::core::OnDevice on_device(device_);
        void* pointer = nullptr;
        HIP_CHECK(hipMalloc(&pointer, size));
        buffers_.push_back({pointer, size, true});
        *actual_size = size;
        return pointer;
    }

    void free(void* pointer, size_t) override {
        std::lock_guard<std::mutex> lock(mutex_);
        for (auto& buffer : buffers_) {
            if (buffer.pointer == pointer) {
                buffer.used = false;
                return;
            }
        }
    }

    ~CachingPool() override {
        const basalt::core::OnDevice on_device(device_);
        for (auto& buffer : buffers_) {
            if (buffer.pointer) (void) hipFree(buffer.pointer);
        }
    }
};

}  // namespace

std::unique_ptr<ggml_mmq_pool> ggml_mmq_context::new_pool_for_device(int device) {
    return std::make_unique<CachingPool>(device);
}

ggml_mmq_context::~ggml_mmq_context() = default;
