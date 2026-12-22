// GFX900 baseline stub for the optional GPU image encoder.
#include "basalt/vision/encoder_hip.hpp"

#include <string>
#include <utility>

namespace basalt::vision {

struct HipEncoder::Impl {
    std::string error = "GPU vision encoding is not implemented for GFX900";
};

HipEncoder::HipEncoder() : impl_(new Impl) {}
HipEncoder::~HipEncoder() = default;

bool HipEncoder::init(const Mmproj&, int, std::string& err) {
    err = impl_->error;
    return false;
}

bool HipEncoder::stage(const Mmproj&, bool, std::string& err) {
    err = impl_->error;
    return false;
}

bool HipEncoder::create(std::string& err) {
    err = impl_->error;
    return false;
}

size_t HipEncoder::weights_bytes() const { return 0; }
size_t HipEncoder::arena_bytes(int) const { return 0; }

bool HipEncoder::attach(void*, size_t, int, std::string& err) {
    err = impl_->error;
    return false;
}

void HipEncoder::detach() {}

bool HipEncoder::encode(const std::vector<float>&, Size, std::vector<float>&, const TapFn&) {
    return false;
}

bool HipEncoder::encode_padded(const Image&, std::vector<float>&, const TapFn&) {
    return false;
}

size_t HipEncoder::device_bytes() const { return 0; }
std::string HipEncoder::last_error() const { return impl_->error; }

bool probe_device(std::string& err) {
    err = "GPU vision encoding is not implemented for GFX900";
    return false;
}

void* current_context() { return nullptr; }

}  // namespace basalt::vision
