// src/core/ram_table.cpp - a table held whole in host RAM.  See include/basalt/core/ram_table.hpp.
#include "basalt/core/ram_table.hpp"

#include "basalt/core/load_progress.hpp"
#include "basalt/platform/memory.hpp"

namespace basalt::core {

RamTable::~RamTable() { close(); }

bool RamTable::open(const std::string& path, uint64_t offset, uint64_t bytes, Part part, LoadPlan& reads,
                    std::string& err) {
    (void) part;   // the line a table's bytes print on is the caller's (`LoadProgress` around its own pass)
    close();
    if (bytes == 0) { err = "ram table: nothing to hold (0 bytes of " + path + ")"; return false; }
    platform::RegionBacking got = platform::RegionBacking::NormalPages;
    std::string note;
    void* mapping = nullptr;
    uint64_t mapping_bytes = 0;
    uint8_t* p = static_cast<uint8_t*>(platform::alloc_region(bytes, got, note, std::string(), 0, mapping, mapping_bytes));
    if (p == nullptr) {
        err = "ram table: cannot allocate " + std::to_string(bytes >> 20) + " MiB of RAM for " + path +
              (note.empty() ? "" : " (" + note + ")");
        return false;
    }
    data_ = p;
    bytes_ = bytes;
    mapping_base_ = mapping;
    mapping_bytes_ = mapping_bytes;
    // Held from the open on: the bytes come in with the caller's pass, and what is not locked can be trimmed back out
    // from under a read.  A refusal is reported, not fatal - the table is still readable, merely pageable.
    const platform::LockResult lock = platform::lock_resident(p, bytes);
    held_ = lock.ok && lock.locked_bytes >= bytes;
    note_ = note + (lock.note.empty() ? "" : "; " + lock.note);
    if (!held_ && lock.locked_bytes > 0 && lock.locked_bytes < bytes)
        note_ += " (held " + std::to_string(lock.locked_bytes >> 20) + " of " + std::to_string(bytes >> 20) + " MiB)";
    LoadItem it;
    it.file = reads.file(path);
    it.off = offset;
    it.bytes = bytes;
    it.host = p;
    reads.add(it);
    return true;
}

void RamTable::close() {
    if (data_ != nullptr) {
        if (held_) platform::unlock_resident(data_, bytes_);
        platform::free_region(mapping_base_, mapping_bytes_);
    }
    data_ = nullptr;
    mapping_base_ = nullptr;
    mapping_bytes_ = 0;
    bytes_ = 0;
    held_ = false;
    note_.clear();
}

}  // namespace basalt::core
