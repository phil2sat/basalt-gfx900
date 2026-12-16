// GFX900 single-device baseline: multi-GPU prompt sharing is intentionally disabled.
#include "basalt/prefill/peer_share.hpp"

namespace basalt::prefill {

// The HIP stub still needs a complete PImpl type so unique_ptr can instantiate its destructor.
struct PeerShare::Impl {};

uint64_t PeerShare::peer_bytes(const Dims&) { return 0; }
uint64_t PeerShare::host_bytes(const Dims&) { return 0; }

PeerShare::PeerShare() = default;
PeerShare::~PeerShare() = default;

bool PeerShare::open(int, int, const Dims&, std::string& err) {
    err = "peer prompt sharing is disabled in the GFX900 baseline";
    return false;
}

void PeerShare::prepare(const Layer&, const std::vector<Expert>&) {}

bool PeerShare::run(const Layer&, const float*, int, const std::vector<Expert>&, float*, void*, std::string& err) {
    err = "peer prompt sharing is disabled in the GFX900 baseline";
    return false;
}

bool PeerShare::join(void*, std::string& err) {
    err = "peer prompt sharing is disabled in the GFX900 baseline";
    return false;
}

}  // namespace basalt::prefill
