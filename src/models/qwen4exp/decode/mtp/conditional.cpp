#include "common.hpp"

namespace basalt::core {

using namespace mtp_detail;

// HIP does not provide conditional graph nodes; retain the per-step graph fallback.
bool MtpDrafter::prewarm(std::string& err) {
    cond_off_ = true;
    (void) err;
    return true;
}

bool MtpDrafter::capture_cond(int /*T*/, int /*steps*/) {
    cond_off_ = true;
    return false;
}

}  // namespace basalt::core
