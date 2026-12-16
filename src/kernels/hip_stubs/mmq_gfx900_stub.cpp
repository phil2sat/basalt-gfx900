// GFX900 GCN5 does not support the wave32 WMMA instructions used by the MMQ kernels.
// The prompt path uses its existing FP16 dequantization and GEMM fallback on this architecture.
#include "basalt/prefill/moe_mmq.hpp"

#include <cstdlib>

namespace basalt::prefill::mmq {
namespace {

[[noreturn]] void unavailable() {
    std::abort();
}

}  // namespace

bool built() { return false; }
bool supported(int) { return false; }
bool fits(int, int64_t) { return false; }

size_t matrix_bytes(int, int64_t, int64_t) { return 0; }
size_t read_past_bytes(int, int64_t) { return 0; }
size_t gu_slot_bytes(int, int, int64_t, int64_t) { return 0; }
size_t q8_bytes(int64_t, int64_t) { return 0; }
int64_t q8_blocks(int64_t) { return 0; }

void quantize(const float*, const int32_t*, void*, int, int64_t, int64_t, int64_t, void*) {
    unavailable();
}

void gather_q8(const void*, int64_t, const int32_t*, void*, int64_t, int64_t, void*) {
    unavailable();
}

void load(int, int64_t) {
    unavailable();
}

Context::Context() = default;
Context::~Context() = default;

void Context::run(const Product&, void*) {
    unavailable();
}

void gather_native(const void*, const void*, size_t, const void*, size_t, void*, void*, void*, const void*, void*, size_t) {
    unavailable();
}

bool gather_native_group(const GatherGroup&, size_t, size_t, size_t, size_t, void*, size_t, void*, size_t, void*,
                         size_t, void*, size_t) {
    unavailable();
}

void gather_q2(const uint8_t*, void*, void*, void*) {
    unavailable();
}

void swiglu(const float*, float*, int64_t, int64_t, bool, void*, const float*, const int32_t*, int,
            const SwigluForm&) {
    unavailable();
}

void iota(int32_t*, int64_t, void*) {
    unavailable();
}

}  // namespace basalt::prefill::mmq
