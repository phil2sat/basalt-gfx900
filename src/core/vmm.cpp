// src/core/vmm.cpp - the driver's virtual memory functions through the runtime's entry points (no link against the
// driver library).  Read the header first.
#include "basalt/core/vmm.hpp"
#include "basalt/log.hpp"

#include "basalt/kernels/wave32.hpp"
#include "basalt/kernels/hip_ops.hpp"

#include <cstdint>
#include <vector>

namespace basalt::core::vmm {
namespace {
// ROCm 7.2's hipMemSetAccess() walks every sub-buffer in the parent reservation's std::set<amd::Memory*>
// and fails with hipErrorInvalidValue if total_size overshoots the requested size. Backing every allocation
// in uniform granularity() pieces keeps all sub-buffers in a reservation the same size so hipMemSetAccess()
// always matches on the first entry.
struct HandleGroup {
    std::vector<hipMemGenericAllocationHandle_t> parts;
};

int current_device() {
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess) {
        (void) hipGetLastError();
        dev = 0;
    }
    return dev;
}

hipMemAllocationProp device_prop(int dev) {
    hipMemAllocationProp prop{};
    prop.type = hipMemAllocationTypePinned;
    prop.requestedHandleType = hipMemHandleTypeNone;
    prop.location.type = hipMemLocationTypeDevice;
    prop.location.id = dev;
    return prop;
}

// On ROCm, hipMemcpyPeerAsync / SDMA P2P accesses require the peer GPU to also be in hipMemSetAccess(),
// otherwise SDMA0/gfxhub raises PERMISSION_FAULTS: 0x5 on VMM-backed buffers (e.g., TP2 ElasticArray).
std::vector<hipMemAccessDesc> device_access_descs(int dev) {
    std::vector<hipMemAccessDesc> desc;
    desc.push_back({{hipMemLocationTypeDevice, dev}, hipMemAccessFlagsProtReadWrite});
    int count = 0;
    if (hipGetDeviceCount(&count) != hipSuccess) {
        (void) hipGetLastError();
        return desc;
    }
    for (int d = 0; d < count; ++d) {
        if (d == dev) continue;
        int can = 0;
        if (hipDeviceCanAccessPeer(&can, d, dev) != hipSuccess) {
            (void) hipGetLastError();
            continue;
        }
        if (can != 0) {
            desc.push_back({{hipMemLocationTypeDevice, d}, hipMemAccessFlagsProtReadWrite});
        }
    }
    return desc;
}

unsigned long long group_to_ull(HandleGroup* g) {
    return static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(g));
}

HandleGroup* ull_to_group(unsigned long long h) {
    return reinterpret_cast<HandleGroup*>(static_cast<uintptr_t>(h));
}
}  // namespace

bool supported() {
    int supported = 0;
    if (hipDeviceGetAttribute(&supported, hipDeviceAttributeVirtualMemoryManagementSupported, current_device()) !=
        hipSuccess) {
        (void) hipGetLastError();
        return false;
    }
    return supported != 0;
}

uint64_t granularity() {
    const hipMemAllocationProp prop = device_prop(current_device());
    size_t g = 0;
    if (hipMemGetAllocationGranularity(&g, &prop, hipMemAllocationGranularityRecommended) != hipSuccess) {
        (void) hipGetLastError();
        return 0;
    }
    constexpr uint64_t kMinGran = 2ull << 20;
    return g ? ((kMinGran + g - 1) / g) * g : 0;
}

uint64_t host_granularity() { return 0; }
uint8_t* alloc_host(uint64_t /*bytes*/, uint64_t& mapped) { mapped = 0; return nullptr; }
void free_host(uint8_t* /*ptr*/, uint64_t /*mapped*/) {}

uint8_t* reserve(uint64_t bytes) {
    const uint64_t align = granularity();
    if (align == 0) return nullptr;
    void* va = nullptr;
    if (hipMemAddressReserve(&va, static_cast<size_t>(bytes), static_cast<size_t>(align), nullptr, 0) != hipSuccess) {
        (void) hipGetLastError();
        return nullptr;
    }
    return static_cast<uint8_t*>(va);
}

void release_range(uint8_t* va, uint64_t bytes) {
    if (va != nullptr && bytes > 0) {
        if (hipMemAddressFree(va, static_cast<size_t>(bytes)) != hipSuccess) (void) hipGetLastError();
    }
}

unsigned long long map(uint8_t* va, uint64_t bytes, bool* out_of_memory) {
    if (out_of_memory) *out_of_memory = false;
    if (va == nullptr || bytes == 0) return 0;
    const uint64_t gran = granularity();
    if (gran == 0) return 0;
    const uint64_t piece = (bytes % gran == 0) ? gran : bytes;
    const size_t n_parts = static_cast<size_t>(bytes / piece);
    const int dev = current_device();
    const hipMemAllocationProp prop = device_prop(dev);
    const std::vector<hipMemAccessDesc> access = device_access_descs(dev);

    auto* grp = new HandleGroup();
    grp->parts.reserve(n_parts);
    const auto rollback = [&]() {
        for (size_t j = 0; j < grp->parts.size(); ++j) {
            if (hipMemUnmap(va + static_cast<uint64_t>(j) * piece, static_cast<size_t>(piece)) != hipSuccess)
                (void) hipGetLastError();
            if (hipMemRelease(grp->parts[j]) != hipSuccess) (void) hipGetLastError();
        }
        delete grp;
    };
    for (size_t i = 0; i < n_parts; ++i) {
        uint8_t* const at = va + static_cast<uint64_t>(i) * piece;
        hipMemGenericAllocationHandle_t h = nullptr;
        if (const hipError_t r = hipMemCreate(&h, static_cast<size_t>(piece), &prop, 0); r != hipSuccess) {
            if (out_of_memory) *out_of_memory = (r == hipErrorOutOfMemory || r == hipErrorMemoryAllocation);
            (void) hipGetLastError();
            rollback();
            return 0;
        }
        if (hipMemMap(at, static_cast<size_t>(piece), 0, h, 0) != hipSuccess) {
            (void) hipGetLastError();
            if (hipMemRelease(h) != hipSuccess) (void) hipGetLastError();
            rollback();
            return 0;
        }
        if (hipMemSetAccess(at, static_cast<size_t>(piece), access.data(), access.size()) != hipSuccess) {
            (void) hipGetLastError();
            if (hipMemUnmap(at, static_cast<size_t>(piece)) != hipSuccess) (void) hipGetLastError();
            if (hipMemRelease(h) != hipSuccess) (void) hipGetLastError();
            rollback();
            return 0;
        }
        grp->parts.push_back(h);
    }
    return group_to_ull(grp);
}

bool unmap(uint8_t* va, uint64_t bytes, unsigned long long handle) {
    if (handle == 0 || va == nullptr || bytes == 0) return false;
    HandleGroup* grp = ull_to_group(handle);
    const size_t n_parts = grp->parts.size();
    if (n_parts == 0 || bytes % n_parts != 0) {
        delete grp;
        return false;
    }
    const size_t piece = static_cast<size_t>(bytes / n_parts);
    bool ok = true;
    for (size_t i = 0; i < n_parts; ++i) {
        if (hipMemUnmap(va + static_cast<uint64_t>(i) * piece, piece) != hipSuccess) {
            (void) hipGetLastError();
            ok = false;
        }
        if (hipMemRelease(grp->parts[i]) != hipSuccess) {
            (void) hipGetLastError();
            ok = false;
        }
    }
    delete grp;
    return ok;
}

unsigned long long create(uint64_t bytes) {
    if (bytes == 0) return 0;
    const uint64_t gran = granularity();
    if (gran == 0) return 0;
    const uint64_t piece = (bytes % gran == 0) ? gran : bytes;
    const size_t n_parts = static_cast<size_t>(bytes / piece);
    const hipMemAllocationProp prop = device_prop(current_device());
    auto* grp = new HandleGroup();
    grp->parts.reserve(n_parts);
    for (size_t i = 0; i < n_parts; ++i) {
        hipMemGenericAllocationHandle_t h = nullptr;
        if (hipMemCreate(&h, static_cast<size_t>(piece), &prop, 0) != hipSuccess) {
            (void) hipGetLastError();
            for (hipMemGenericAllocationHandle_t prev : grp->parts) {
                if (hipMemRelease(prev) != hipSuccess) (void) hipGetLastError();
            }
            delete grp;
            return 0;
        }
        grp->parts.push_back(h);
    }
    return group_to_ull(grp);
}

bool map_handle(uint8_t* va, uint64_t bytes, unsigned long long handle) {
    if (handle == 0 || va == nullptr || bytes == 0) return false;
    const HandleGroup* grp = ull_to_group(handle);
    const size_t n_parts = grp->parts.size();
    if (n_parts == 0 || bytes % n_parts != 0) return false;
    const size_t piece = static_cast<size_t>(bytes / n_parts);
    const std::vector<hipMemAccessDesc> access = device_access_descs(current_device());
    for (size_t i = 0; i < n_parts; ++i) {
        uint8_t* const at = va + static_cast<uint64_t>(i) * piece;
        if (hipMemMap(at, piece, 0, grp->parts[i], 0) != hipSuccess) {
            (void) hipGetLastError();
            for (size_t j = 0; j < i; ++j) {
                if (hipMemUnmap(va + static_cast<uint64_t>(j) * piece, piece) != hipSuccess) (void) hipGetLastError();
            }
            return false;
        }
        if (hipMemSetAccess(at, piece, access.data(), access.size()) != hipSuccess) {
            (void) hipGetLastError();
            if (hipMemUnmap(at, piece) != hipSuccess) (void) hipGetLastError();
            for (size_t j = 0; j < i; ++j) {
                if (hipMemUnmap(va + static_cast<uint64_t>(j) * piece, piece) != hipSuccess) (void) hipGetLastError();
            }
            return false;
        }
    }
    return true;
}

void unmap_only(uint8_t* va, uint64_t bytes) {
    if (va == nullptr || bytes == 0) return;
    const uint64_t gran = granularity();
    const uint64_t piece = (gran > 0 && bytes % gran == 0) ? gran : bytes;
    for (uint64_t off = 0; off < bytes; off += piece) {
        if (hipMemUnmap(va + off, static_cast<size_t>(piece)) != hipSuccess) (void) hipGetLastError();
    }
}

void release(unsigned long long handle) {
    if (handle == 0) return;
    HandleGroup* grp = ull_to_group(handle);
    for (hipMemGenericAllocationHandle_t h : grp->parts) {
        if (hipMemRelease(h) != hipSuccess) (void) hipGetLastError();
    }
    delete grp;
}
}  // namespace basalt::core::vmm
