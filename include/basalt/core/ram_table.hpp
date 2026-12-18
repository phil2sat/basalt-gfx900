// include/basalt/core/ram_table.hpp - a table the engine keeps whole in RAM instead of streaming it off the SSD.
//
// The n-gram table (`--ple-io ram`) is the case: 40 GB of rows read at every token otherwise, and a table in RAM is
// the difference between an SSD read on the token path and none.  The bytes are allocated as an anonymous region with
// the best pages the OS gives (platform::alloc_region: 2 MiB hugetlb, else transparent huge pages), locked in physical
// memory from the open on, and read by the start's own pass (a LoadPlan item into host memory), so no read of the
// table is a phase of its own when the start has a plan to put it in.
//
// It knows nothing about n-grams: it names the load-progress line its bytes belong to (`Part`) and answers where its
// bytes are.  A caller that opens it owns the bytes until close().
#pragma once

#include "basalt/core/loader.hpp"

#include <cstdint>
#include <string>

namespace basalt::core {

class RamTable {
public:
    /// The load-progress line a table's bytes belong to (LoadProgress's own counted phase, outside the weights).
    enum Part { kNgramPart = 0 };

    RamTable() = default;
    ~RamTable();
    RamTable(const RamTable&) = delete;
    RamTable& operator=(const RamTable&) = delete;

    /// Allocates `bytes` of host memory for the file's range [offset, offset + bytes) and queues the read of that range
    /// into `reads` (one host item, so the caller's pass - or a Loader run of its own - places it).  The region is
    /// locked in physical memory now; `held()` says whether the OS gave all of it.  `part` names the progress line.
    bool open(const std::string& path, uint64_t offset, uint64_t bytes, Part part, LoadPlan& reads, std::string& err);
    /// The table's bytes, once the plan `open` queued into has run; null before or after close().
    const uint8_t* data() const { return data_; }
    uint64_t bytes() const { return bytes_; }
    /// Whether the whole region is held in physical memory (mlock / working-set minimum); false when the OS refused,
    /// in which case the bytes are still readable and merely pageable.
    bool held() const { return held_; }
    /// What the OS did, for the startup print ("hugetlb 2 MB pages; mlock", "mlock failed (raise ulimit -l)", ...).
    const std::string& note() const { return note_; }
    /// The region as a card reads it, when the hold registered it with the driver; null when it did not (a gather on
    /// the device cannot read a host address the driver does not know, so a caller must then keep to the host path).
    const uint8_t* device() const { return device_; }
    /// Unlocks and releases the region and the memory for it.  A null table is fine.
    void close();

private:
    uint8_t* data_ = nullptr;
    const uint8_t* device_ = nullptr;   // set when the hold registered the region with the driver (none today)
    void* mapping_base_ = nullptr;
    uint64_t mapping_bytes_ = 0;
    uint64_t bytes_ = 0;
    bool held_ = false;
    std::string note_;
};

}  // namespace basalt::core
