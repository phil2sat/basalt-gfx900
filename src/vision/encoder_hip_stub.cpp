// GFX900 baseline stub for the optional GPU image encoder.
#include "basalt/vision/encoder_cuda.hpp"

#include <string>
#include <utility>

namespace basalt::vision {

struct CudaEncoder::Impl {
    std::string error = "GPU vision encoding is not implemented for GFX900";
};

CudaEncoder::CudaEncoder() : impl_(new Impl) {}
CudaEncoder::~CudaEncoder() = default;

bool CudaEncoder::init(const Mmproj&, int, std::string& err) {
    err = impl_->error;
    return false;
}

bool CudaEncoder::stage(const Mmproj&, bool, std::string& err) {
    err = impl_->error;
    return false;
}

bool CudaEncoder::create(std::string& err) {
    err = impl_->error;
    return false;
}

size_t CudaEncoder::weights_bytes() const { return 0; }
size_t CudaEncoder::arena_bytes(int) const { return 0; }

bool CudaEncoder::attach(void*, size_t, int, std::string& err) {
    err = impl_->error;
    return false;
}

void CudaEncoder::detach() {}

bool CudaEncoder::encode(const std::vector<float>&, Size, std::vector<float>&, const TapFn&) {
    return false;
}

bool CudaEncoder::encode_padded(const Image&, std::vector<float>&, const TapFn&) {
    return false;
}

size_t CudaEncoder::device_bytes() const { return 0; }
std::string CudaEncoder::last_error() const { return impl_->error; }

bool probe_device(std::string& err) {
    err = "GPU vision encoding is not implemented for GFX900";
    return false;
}

void* current_context() { return nullptr; }

}  // namespace basalt::vision
