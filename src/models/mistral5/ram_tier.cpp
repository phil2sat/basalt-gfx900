// src/models/mistral5/ram_tier.cpp - the RAM tier between the VRAM slots and the SSD: when the whole experts section
// does not fit in RAM, the hottest experts the card does not hold are copied into RAM as far as the free memory
// allows.  Everything else stays on the mapped section.
#include "models/mistral5/engine.hpp"

#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/memory.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <thread>
#include <vector>

#include <fcntl.h>
#include <unistd.h>

namespace basalt::models::mistral5 {

namespace {
constexpr uint64_t kAlign = 4096;
constexpr uint64_t kHeadroom = 3ull << 30;   // beside --ram-reserve-mib: the serve's growth and the file cache
constexpr int kReaders = 8;

struct Read {
    int fd;
    uint64_t off, at, bytes;
    int64_t index;
};
}  // namespace

const uint8_t* Engine::ram_held(int64_t l, int64_t e) const {
    if (ram_blob_.empty()) return nullptr;
    return ram_blob_[(size_t) (l * g_->n_expert + e)];
}

bool Engine::open_ram_tier(std::string& err) {
    // The RAM tier is part of the normal three-tier expert cache: fill it from the effective
    // available-memory budget after VRAM admission, while preserving the configured reserve
    // and additional serving headroom. It can be disabled explicitly for constrained systems.
    if (std::getenv("MISTRAL5_NO_RAM_TIER") || esrc_ != &file_src_ ||
        std::getenv("MISTRAL5_MAP_EXPERTS")) {
        if (esrc_ == &file_src_ && std::getenv("MISTRAL5_NO_RAM_TIER"))
            basalt::log::info("basalt mistral5", "experts: RAM tier explicitly disabled; remaining experts stay file-backed");
        return true;
    }
    const auto t0 = std::chrono::steady_clock::now();
    const Geometry& g = *g_;
    const kernels::cpu::ExpertLayout& lay = kernels::cpu::expert_layout();
    bool known = false;
    const uint64_t free_ram = platform::ram_budget(&known);
    if (!known || free_ram <= kHeadroom) return true;
    const uint64_t room = free_ram - kHeadroom;
    const uint64_t pad = 2 * (uint64_t) lay.max_blob;   // the products and the prompt's ring read past a blob

    // the profile's order first (hottest first), then every layer's experts in turn
    std::vector<std::pair<int32_t, int32_t>> order = ranked_;
    for (int64_t e = 0; e < g.n_expert; ++e)
        for (int64_t l = 0; l < g.n_block; ++l) order.emplace_back((int32_t) l, (int32_t) e);

    std::vector<uint8_t> taken((size_t) (g.n_block * g.n_expert), 0);
    std::vector<Read> reads;
    uint64_t bytes = 0;
    for (const auto& [l, e] : order) {
        if (l < 0 || l >= g.n_block || e < 0 || e >= g.n_expert || lay.bytes[(size_t) l] == 0) continue;
        const int64_t index = (int64_t) l * g.n_expert + e;
        if (taken[(size_t) index]) continue;
        if (cache_.valid() && cache_.slot_of(moe_layer_[(size_t) l], e) >= 0) continue;   // on the card
        const uint64_t n = (uint64_t) lay.bytes[(size_t) l];
        const uint64_t stride = (n + kAlign - 1) / kAlign * kAlign;
        if (bytes + stride + pad > room) break;
        int fd = -1;
        uint64_t off = 0;
        if (!file_src_.file_extent(l, e, fd, off)) continue;
        taken[(size_t) index] = 1;
        reads.push_back({fd, off, bytes, n, index});
        bytes += stride;
    }
    if (reads.empty()) return true;
    ram_arena_ = (uint8_t*) platform::alloc_aligned((size_t) (bytes + pad), (size_t) 2 << 20);
    if (!ram_arena_) {
        basalt::log::warn("basalt mistral5", "experts: no %.1f GiB of RAM for the RAM tier", (double) bytes / 1073741824.0);
        return true;
    }
    platform::advise_hugepages(ram_arena_, bytes + pad);
    std::fill(ram_arena_ + bytes, ram_arena_ + bytes + pad, (uint8_t) 0);

    // in file order, by several readers; the file cache's copy is dropped so the RAM holds each expert once
    std::sort(reads.begin(), reads.end(), [](const Read& a, const Read& b) { return a.off < b.off; });
    std::atomic<size_t> next{0};
    std::atomic<bool> failed{false};
    const auto reader = [&] {
        for (size_t i; !failed.load() && (i = next.fetch_add(1)) < reads.size();) {
            const Read& r = reads[i];
            for (uint64_t got = 0; got < r.bytes;) {
                const ssize_t n = pread(r.fd, ram_arena_ + r.at + got, (size_t) (r.bytes - got), (off_t) (r.off + got));
                if (n <= 0) {
                    failed.store(true);
                    return;
                }
                got += (uint64_t) n;
            }
            (void) posix_fadvise(r.fd, (off_t) r.off, (off_t) r.bytes, POSIX_FADV_DONTNEED);
        }
    };
    std::vector<std::thread> readers;
    for (int i = 0; i < kReaders; ++i) readers.emplace_back(reader);
    for (std::thread& t : readers) t.join();
    if (failed.load()) {
        err = "mistral5: reading the experts into RAM failed";
        return false;
    }

    ram_blob_.assign((size_t) (g.n_block * g.n_expert), nullptr);
    uint64_t held_bytes = 0;
    for (const Read& r : reads) {
        ram_blob_[(size_t) r.index] = ram_arena_ + r.at;
        held_bytes += r.bytes;
    }
    ram_bytes_ = (int64_t) bytes;
    spill_.experts = std::max<int64_t>(0, spill_.experts - (int64_t) reads.size());
    spill_.bytes = spill_.bytes > held_bytes ? spill_.bytes - held_bytes : 0;
    basalt::log::info("basalt mistral5", "experts: RAM tier %.1f GiB, %zu experts%s, read in %.1f s",
                      (double) bytes / 1073741824.0, reads.size(), ranked_.empty() ? "" : " by the profile",
                      std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    return true;
}

}  // namespace basalt::models::mistral5
