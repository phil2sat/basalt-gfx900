// src/vision/encoder_hip.cu - see basalt/vision/encoder_hip.hpp.
#include "basalt/core/device_copy.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/vision/encoder_hip.hpp"
#include "basalt/vision/muse_glimmer_layout.hpp"

#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>

#include "basalt/vision/preprocess.hpp"
#include "hy4_weights.hpp"
#include "vision_kernels.cuh"
#include <hipblas/hipblas.h>

namespace basalt::vision {

#define CK(x)                                                                                              \
    do {                                                                                                   \
        const hipError_t status_ = (x);                                                                     \
        if (status_ != hipSuccess) {                                                                       \
            fail(std::string(#x) + ": " + hipGetErrorString(status_));                                     \
            return false;                                                                                   \
        }                                                                                                   \
    } while (0)

namespace {
__global__ void probe_kernel(int*) {}
}  // namespace

bool probe_device(std::string& err) {
    probe_kernel<<<1, 1>>>(nullptr);
    hipError_t status = hipGetLastError();
    if (status == hipSuccess) status = hipDeviceSynchronize();
    if (status != hipSuccess) {
        err = hipGetErrorString(status);
        (void) hipGetLastError();
        return false;
    }
    return true;
}

namespace {
constexpr int H = 16;   // heads, every tower

constexpr size_t kAlign = 256;
// the product library's scratch: a fixed size, so the algorithm choice never depends on where the arena sits
constexpr size_t kBlasWorkspace = 0;
// merged rows of room beyond a picture's tokens for the newline rows of its lines (a picture 200 times as wide as it is tall
// at most, 4096 merged tokens: 905 lines)
constexpr size_t kNewlineRows = 1024;
// rows of one product of the class-token tower: its work buffers hold a chunk of rows, not the whole sequence
constexpr int kChunkRows = 8192;

size_t up(size_t n) { return (n + kAlign - 1) / kAlign * kAlign; }

}  // namespace

struct HipEncoder::Impl {
    // byte offsets of the tensors inside the weight image (host copy and device region share the layout)
    struct LayerOff {
        size_t ln1w, ln1b, ln2w, ln2b, bqkv, bo, bup, bdown, wqkv, wo, wup, wdown, ls1, ls2;
    };
    struct Layer {
        float *ln1w, *ln1b, *ln2w, *ln2b, *bqkv, *bo, *bup, *bdown, *ls1, *ls2;
        __hip_bfloat16 *wqkv, *wo, *wup, *wdown;
    };
    struct MuseLayerOff {
        size_t ln1w, ln1b, ln2w, ln2b, bq, bk, bv, bo, bup, bdown;
        size_t wq, wk, wv, wo, wup, wdown;
    };
    struct MuseLayer {
        float *ln1w, *ln1b, *ln2w, *ln2b, *bq, *bk, *bv, *bo, *bup, *bdown;
        __half *wq, *wk, *wv, *wo, *wup, *wdown;
    };
    struct MuseWork {
        size_t patches = 0, x = 0, tmp = 0, norm = 0, sparse = 0, q = 0, k = 0, v = 0, attn = 0;
        size_t raster = 0, pooled = 0, shuffle = 0, mm0 = 0, mm1 = 0, out = 0, w32 = 0;
        size_t perm = 0, inv_perm = 0, pos_w = 0, pos_h = 0, window_begin = 0, window_end = 0, ds_perm = 0;
        size_t bytes = 0;
        size_t total() const { return bytes; }
    };
    int layers = 0, proj = 0, nmax = 0;
    float eps = 1e-6f;
    // the tower's width, MLP width, head width and its padded row in q, k and v, and the values of a patch row
    int E = 1152, F = 4304, D = 72, DP = 80, PV = 768;
    // A SigLIP2-derived tower (projector hy_v4_flash): one patch tap, an edge x edge position table resampled per grid, no rotation,
    // an RMS norm then a 2x2 merge product with an erf GELU, and a newline row after each merged row
    bool hy4 = false;
    int edge = 48;
    // The class-token tower (a file with v.class_embd): 20-pixel patches of a picture on whole cells of patch x merge pixels (the
    // encoder pads and normalises it), a class token in front, a pre-norm, 2D rotary positions on interleaved pairs, layer
    // scale, no post-norm, and the merged rows through two products without bias
    bool cls = false;
    int patch = 16;
    bool muse = false, muse_pre_ln = false, muse_post_ln = false;
    int muse_heads = 0, muse_head_dim = 0, muse_edge = 0, muse_sparse_factor = 4;
    int muse_video_pool = 1, muse_mm0_hidden = 0, muse_mm1_hidden = 0, muse_nmax = 0;
    float muse_rope_theta = 10000.0f;
    Geometry geo{};
    PixelNorm norm{};
    hipStream_t stream = nullptr;
    void* blas_ = nullptr;   ///< hipblas handle for the Muse Glimmer GEMMs (null: the hand-written kernel)
    int device = -1;
    int image_device = -1;
    std::string err;
    // weight image
    uint8_t* image = nullptr;
    bool image_pinned = false;
    size_t wbytes = 0;
    size_t o_wpatch = 0, o_wpatch2 = 0, o_bpatch = 0, o_pos = 0, o_postw = 0, o_postb = 0, o_bm0 = 0, o_bm2 = 0, o_wm0 = 0, o_wm2 = 0, o_newline = 0;
    size_t o_wpatch16 = 0, o_cls = 0;
    struct MuseWeightOff {
        size_t patch0 = 0, patch1 = 0, patch_bias = 0, position = 0;
        size_t pre_ln_w = 0, pre_ln_b = 0, post_ln_w = 0, post_ln_b = 0;
        size_t mm0 = 0, mm1 = 0, mm2 = 0;
    } MO;
    std::vector<MuseLayerOff> muse_LO;
    MuseWork MWO{};
    std::vector<LayerOff> LO;
    // placement
    uint8_t* arena = nullptr;
    size_t arena_size = 0;
    std::vector<Layer> L;
    float *wpatch = nullptr, *wpatch2 = nullptr, *bpatch = nullptr, *pos = nullptr, *postw = nullptr, *postb = nullptr, *bm0 = nullptr, *bm2 = nullptr, *newline = nullptr;
    float* clsrow = nullptr;
    __hip_bfloat16 *wm0 = nullptr, *wm2 = nullptr, *wpatch16 = nullptr;
    __half *muse_patch0 = nullptr, *muse_patch1 = nullptr, *muse_mm0w = nullptr, *muse_mm1w = nullptr, *muse_mm2w = nullptr;
    float* muse_w32 = nullptr;    ///< one weight matrix, widened to f32 for the hipBLAS GEMM
    size_t muse_w32_elems = 0;
    float *muse_patch_bias = nullptr, *muse_position = nullptr;
    float *muse_pre_ln_w = nullptr, *muse_pre_ln_b = nullptr, *muse_post_ln_w = nullptr, *muse_post_ln_b = nullptr;
    std::vector<MuseLayer> muse_L;
    float *muse_patches = nullptr, *muse_x = nullptr, *muse_tmp = nullptr, *muse_norm = nullptr, *muse_sparse = nullptr;
    float *muse_q = nullptr, *muse_k = nullptr, *muse_v = nullptr, *muse_attn = nullptr;
    float *muse_raster = nullptr, *muse_pooled = nullptr, *muse_shuffle = nullptr;
    float *muse_mm0 = nullptr, *muse_mm1 = nullptr, *muse_out = nullptr;
    int32_t *muse_perm = nullptr, *muse_inv_perm = nullptr, *muse_pos_w = nullptr, *muse_pos_h = nullptr;
    int32_t *muse_window_begin = nullptr, *muse_window_end = nullptr, *muse_ds_perm = nullptr;
    // work buffers (nmax patches; the class-token tower's products a chunk of rows at a time); d_patches holds the picture's
    // bytes for the class-token tower
    float *d_patches = nullptr, *x = nullptr, *g = nullptr, *rope = nullptr, *d_out = nullptr;
    __hip_bfloat16* act = nullptr;
    __half *qh = nullptr, *kh = nullptr, *vh = nullptr;

    struct StreamSyncOnFail {
        hipStream_t s;
        bool ok = false;
        ~StreamSyncOnFail() {
            if (!ok && s) {
                (void) hipStreamSynchronize(s);
                (void) hipGetLastError();
            }
        }
    };

    void fail(const std::string& s) { err = s; }
    ~Impl() {
        const basalt::core::OnDevice od(device);
        if (stream) (void) hipStreamSynchronize(stream);
        if (own) {
            (void) hipFree(own);
            own = nullptr;
        }
        release_image();
        if (stream) (void) hipStreamDestroy(stream);
        if (blas_) { (void) hipblasDestroy((hipblasHandle_t) blas_); blas_ = nullptr; }
    }
    void release_image() {
        if (!image) return;
        if (image_pinned) {
            const basalt::core::OnDevice od(image_device >= 0 ? image_device : device);
            (void) hipHostFree(image);
        } else {
            std::free(image);
        }
        image = nullptr;
        image_pinned = false;
        image_device = -1;
    }

    // the work buffers' sizes for `patches` patches, in placement order
    struct Work {
        size_t patches, x, g, act, rope, q, k, v, out, blas;
        size_t total() const { return patches + x + g + act + rope + q + k + v + out + blas; }
    };
    Work work(size_t N) const {
        if (cls) {   // the picture's bytes, the sequence (class token first), a chunk's products
            const size_t T = N + 1, C = std::min<size_t>(T, kChunkRows);
            const size_t gcols = std::max<size_t>({(size_t) 3 * E, (size_t) F, (size_t) 4 * E}), acols = std::max<size_t>(gcols, (size_t) PV);
            return {up(N * (size_t) patch * patch * 3), up(T * E * 4), up(C * gcols * 4), up(C * acols * 2), up(T * 32 * 2 * 4),
                    up((size_t) H * T * DP * 2), up((size_t) H * T * DP * 2), up((size_t) H * T * DP * 2),
                    up(N / 4 * (size_t) proj * 4), kBlasWorkspace};
        }
        return {up(N * 768 * 4), up(N * E * 4), up(N * F * 4), up(N * F * 2), up(N * 36 * 2 * 4),
                up((size_t) H * N * DP * 2), up((size_t) H * N * DP * 2), up((size_t) H * N * DP * 2),
                up((N / 4 + (hy4 ? kNewlineRows : 0)) * (size_t) proj * 4), kBlasWorkspace};
    }

    MuseWork muse_work(size_t n) const {
        MuseWork w{};
        size_t cursor = 0;
        auto take = [&](size_t bytes) {
            const size_t offset = cursor;
            cursor += up(bytes);
            return offset;
        };
        w.patches = take(n * 2 * (size_t) PV * sizeof(float));
        w.x = take(n * (size_t) E * sizeof(float));
        w.tmp = take(n * (size_t) std::max(E, F) * sizeof(float));
        w.norm = take(n * (size_t) E * sizeof(float));
        w.sparse = take(n * (size_t) E * sizeof(float));
        w.q = take(n * (size_t) E * sizeof(float));
        w.k = take(n * (size_t) E * sizeof(float));
        w.v = take(n * (size_t) E * sizeof(float));
        w.attn = take(n * (size_t) E * sizeof(float));
        w.raster = take(n * (size_t) E * sizeof(float));
        w.pooled = take(n * (size_t) E * sizeof(float));
        w.shuffle = take(n * (size_t) E * sizeof(float));
        w.w32 = take(std::max({(size_t) F * (size_t) E, (size_t) 4 * E * (size_t) muse_mm0_hidden,
                               (size_t) muse_mm0_hidden * (size_t) muse_mm1_hidden,
                               (size_t) muse_mm1_hidden * (size_t) proj}) * sizeof(float));
        w.mm0 = take((n / 4) * (size_t) muse_mm0_hidden * sizeof(float));
        w.mm1 = take((n / 4) * (size_t) muse_mm1_hidden * sizeof(float));
        w.out = take((n / 4) * (size_t) proj * sizeof(float));
        w.perm = take(n * sizeof(int32_t));
        w.inv_perm = take(n * sizeof(int32_t));
        w.pos_w = take(n * sizeof(int32_t));
        w.pos_h = take(n * sizeof(int32_t));
        w.window_begin = take(n * sizeof(int32_t));
        w.window_end = take(n * sizeof(int32_t));
        w.ds_perm = take(n * sizeof(int32_t));
        w.bytes = cursor;
        return w;
    }

    // Y[M][N] = X[M][K] . W[N][K]^T
    bool gemm_bf16(const __hip_bfloat16* X, const __hip_bfloat16* W, float* Y, int M, int N, int K) {
        launch_gemm_bf16(X, W, Y, M, N, K, stream);
        CK(hipGetLastError());
        return true;
    }

    bool gemm_f32(const float* X, const float* W, float* Y, int M, int N, int K) {
        launch_gemm_f32(X, W, Y, M, N, K, stream);
        CK(hipGetLastError());
        return true;
    }

    bool create(std::string& e) {
        int dev = -1;
        hipError_t status = hipGetDevice(&dev);
        if (status != hipSuccess) {
            (void) hipGetLastError();
            e = std::string("cannot query the encoder's HIP device: ") + hipGetErrorString(status);
            return false;
        }
        if (stream) {
            device = dev;
            return true;
        }
        status = hipStreamCreateWithFlags(&stream, hipStreamNonBlocking);
        if (status != hipSuccess) {
            (void) hipGetLastError();
            e = std::string("cannot create the encoder's HIP stream: ") + hipGetErrorString(status);
            return false;
        }
        // the Muse Glimmer GEMMs run through hipBLAS when a handle is available; the hand-written kernel is the
        // fallback (a handle that cannot be created leaves blas_ null and changes nothing else)
        if (blas_ == nullptr) {
            hipblasHandle_t handle = nullptr;
            if (hipblasCreate(&handle) == HIPBLAS_STATUS_SUCCESS &&
                hipblasSetStream(handle, stream) == HIPBLAS_STATUS_SUCCESS) {
                blas_ = (void*) handle;
            } else {
                (void) hipGetLastError();
                if (handle) (void) hipblasDestroy(handle);
            }
        }
        device = dev;
        return true;
    }

    bool stage_muse(const Mmproj& m, bool pinned, std::string& e) {
        const Hparams& h = m.hp();
        if (!h.muse_glimmer || h.patch != 14 || h.merge != 2 || h.embd <= 0 || h.ffn <= 0 ||
            h.heads <= 0 || h.embd % h.heads != 0 || h.embd / h.heads != 96 ||
            (h.embd / h.heads) % 4 != 0 || h.layers <= 0 ||
            h.window_side <= 0 || h.sparse_factor <= 0 || h.proj <= 0 ||
            (h.video_pool_factor != 1 && h.video_pool_factor != 2)) {
            e = "invalid Muse Glimmer HIP geometry; the tiled attention needs head dimension 96";
            return false;
        }

        muse = true;
        cls = false;
        hy4 = false;
        patch = h.patch;
        E = h.embd;
        F = h.ffn;
        D = h.embd / h.heads;
        DP = D;
        PV = 3 * patch * patch;
        layers = h.layers;
        proj = h.proj;
        eps = h.eps;
        muse_heads = h.heads;
        muse_head_dim = D;
        muse_edge = h.window_side;
        muse_sparse_factor = h.sparse_factor;
        muse_video_pool = h.video_pool_factor;
        muse_rope_theta = h.rope_theta;
        muse_pre_ln = m.find("v.pre_ln.weight") != nullptr;
        muse_post_ln = m.find("v.post_ln.weight") != nullptr;
        geo = Geometry{};
        geo.patch = patch;
        geo.merge = h.merge;
        geo.muse_glimmer = true;
        geo.min_tokens = 1;
        geo.max_tokens = h.max_tokens > 0 ? h.max_tokens : 1024;
        geo.min_pixels = h.min_pixels;
        geo.lanczos = h.use_lanczos;
        geo.video_pool_factor = muse_video_pool;
        const int cell = patch * h.merge;
        geo.min_tokens = std::max(1, (h.min_pixels + cell * cell - 1) / (cell * cell));
        for (int channel = 0; channel < 3; ++channel) {
            geo.mean[channel] = h.mean[channel];
            geo.std[channel] = h.std[channel];
        }

        size_t cur = 0;
        auto take = [&](size_t bytes) {
            const size_t offset = cur;
            cur += up(bytes);
            return offset;
        };
        MO.patch0 = take((size_t) E * PV * sizeof(__half));
        MO.patch1 = take((size_t) E * PV * sizeof(__half));
        MO.patch_bias = take((size_t) E * sizeof(float));
        MO.position = take((size_t) E * muse_edge * muse_edge * sizeof(float));
        MO.pre_ln_w = take((size_t) E * sizeof(float));
        MO.pre_ln_b = take((size_t) E * sizeof(float));
        MO.post_ln_w = take((size_t) E * sizeof(float));
        MO.post_ln_b = take((size_t) E * sizeof(float));

        muse_LO.assign((size_t) layers, {});
        for (MuseLayerOff& y : muse_LO) {
            y.ln1w = take((size_t) E * sizeof(float));
            y.ln1b = take((size_t) E * sizeof(float));
            y.ln2w = take((size_t) E * sizeof(float));
            y.ln2b = take((size_t) E * sizeof(float));
            y.bq = take((size_t) E * sizeof(float));
            y.bk = take((size_t) E * sizeof(float));
            y.bv = take((size_t) E * sizeof(float));
            y.bo = take((size_t) E * sizeof(float));
            y.bup = take((size_t) F * sizeof(float));
            y.bdown = take((size_t) E * sizeof(float));
            y.wq = take((size_t) E * E * sizeof(__half));
            y.wk = take((size_t) E * E * sizeof(__half));
            y.wv = take((size_t) E * E * sizeof(__half));
            y.wo = take((size_t) E * E * sizeof(__half));
            y.wup = take((size_t) F * E * sizeof(__half));
            y.wdown = take((size_t) E * F * sizeof(__half));
        }

        const TensorRef* mm0 = m.find("mm.0.weight");
        const TensorRef* mm1 = m.find("mm.1.weight");
        const TensorRef* mm2 = m.find("mm.2.weight");
        if (!mm0 || !mm1 || !mm2 || mm0->ne.size() != 2 || mm1->ne.size() != 2 || mm2->ne.size() != 2 ||
            mm0->ne[0] != (int64_t) 4 * E || mm1->ne[0] != mm0->ne[1] ||
            mm2->ne[0] != mm1->ne[1] || mm2->ne[1] != proj ||
            mm0->ne[1] > INT_MAX || mm1->ne[1] > INT_MAX) {
            e = "Muse Glimmer projector MLP has incompatible mm.0/mm.1/mm.2 tensor shapes";
            return false;
        }
        muse_mm0_hidden = (int) mm0->ne[1];
        muse_mm1_hidden = (int) mm1->ne[1];
        MO.mm0 = take((size_t) muse_mm0_hidden * 4 * E * sizeof(__half));
        MO.mm1 = take((size_t) muse_mm1_hidden * muse_mm0_hidden * sizeof(__half));
        MO.mm2 = take((size_t) proj * muse_mm1_hidden * sizeof(__half));
        wbytes = cur;

        release_image();
        if (pinned) {
            int img_dev = -1;
            if (hipGetDevice(&img_dev) == hipSuccess) image_device = img_dev;
            else { (void) hipGetLastError(); image_device = -1; }
            if (hipHostMalloc((void**) &image, wbytes, hipHostMallocDefault) != hipSuccess) {
                (void) hipGetLastError();
                image = nullptr;
                image_device = -1;
                e = "cannot pin the Muse Glimmer vision weights";
                return false;
            }
            image_pinned = true;
        } else {
            image = (uint8_t*) std::malloc(wbytes);
            image_pinned = false;
            image_device = -1;
            if (!image) { e = "out of host memory while staging Muse Glimmer vision weights"; return false; }
        }
        std::memset(image, 0, wbytes);

        auto put_f32 = [&](size_t offset, const std::string& name, size_t count,
                           bool required, float fallback) -> bool {
            const TensorRef* tensor = m.find(name);
            if (!tensor) {
                if (required) { e = "Muse Glimmer projector is missing " + name; return false; }
                std::vector<float> values(count, fallback);
                if (count) std::memcpy(image + offset, values.data(), count * sizeof(float));
                return true;
            }
            if (tensor->elems() != (int64_t) count) {
                e = "Muse Glimmer tensor " + name + " has an unexpected element count";
                return false;
            }
            std::vector<float> values;
            if (!tensor_to_f32(*tensor, values, e)) return false;
            if (count) std::memcpy(image + offset, values.data(), count * sizeof(float));
            return true;
        };
        auto put_f16 = [&](size_t offset, const std::string& name, int64_t in, int64_t out) -> bool {
            const TensorRef* tensor = m.find(name);
            // a matrix is [in, out]; a conv kernel states its inner dims separately ([kw, kh, ch, out])
            int64_t inner = 1;
            const bool rank_ok = tensor != nullptr && !tensor->ne.empty() && tensor->ne.back() == out;
            if (rank_ok) for (size_t d = 0; d + 1 < tensor->ne.size(); ++d) inner *= tensor->ne[d];
            if (!rank_ok || inner != in) {
                e = "Muse Glimmer matrix " + name + " has an unexpected shape";
                return false;
            }
            std::vector<uint16_t> values;
            if (!tensor_to_f16(*tensor, values, e)) return false;
            if (!values.empty()) std::memcpy(image + offset, values.data(), values.size() * sizeof(uint16_t));
            return true;
        };
        if (!put_f16(MO.patch0, "v.patch_embd.weight", PV, E) ||
            !put_f16(MO.patch1, "v.patch_embd.weight.1", PV, E) ||
            !put_f32(MO.patch_bias, "v.patch_embd.bias", (size_t) E, false, 0.0f) ||
            !put_f32(MO.position, "v.position_embd.weight", (size_t) E * muse_edge * muse_edge, true, 0.0f) ||
            !put_f32(MO.pre_ln_w, "v.pre_ln.weight", (size_t) E, muse_pre_ln, 1.0f) ||
            !put_f32(MO.pre_ln_b, "v.pre_ln.bias", (size_t) E, muse_pre_ln, 0.0f) ||
            !put_f32(MO.post_ln_w, "v.post_ln.weight", (size_t) E, muse_post_ln, 1.0f) ||
            !put_f32(MO.post_ln_b, "v.post_ln.bias", (size_t) E, muse_post_ln, 0.0f)) {
            release_image();
            return false;
        }

        for (int layer = 0; layer < layers; ++layer) {
            const std::string prefix = "v.blk." + std::to_string(layer) + ".";
            const MuseLayerOff& y = muse_LO[(size_t) layer];
            if (!put_f32(y.ln1w, prefix + "ln1.weight", (size_t) E, true, 0.0f) ||
                !put_f32(y.ln1b, prefix + "ln1.bias", (size_t) E, false, 0.0f) ||
                !put_f32(y.ln2w, prefix + "ln2.weight", (size_t) E, true, 0.0f) ||
                !put_f32(y.ln2b, prefix + "ln2.bias", (size_t) E, false, 0.0f) ||
                !put_f32(y.bq, prefix + "attn_q.bias", (size_t) E, false, 0.0f) ||
                !put_f32(y.bk, prefix + "attn_k.bias", (size_t) E, false, 0.0f) ||
                !put_f32(y.bv, prefix + "attn_v.bias", (size_t) E, false, 0.0f) ||
                !put_f32(y.bo, prefix + "attn_out.bias", (size_t) E, false, 0.0f) ||
                !put_f32(y.bup, prefix + "ffn_up.bias", (size_t) F, false, 0.0f) ||
                !put_f32(y.bdown, prefix + "ffn_down.bias", (size_t) E, false, 0.0f) ||
                !put_f16(y.wq, prefix + "attn_q.weight", E, E) ||
                !put_f16(y.wk, prefix + "attn_k.weight", E, E) ||
                !put_f16(y.wv, prefix + "attn_v.weight", E, E) ||
                !put_f16(y.wo, prefix + "attn_out.weight", E, E) ||
                !put_f16(y.wup, prefix + "ffn_up.weight", E, F) ||
                !put_f16(y.wdown, prefix + "ffn_down.weight", F, E)) {
                release_image();
                return false;
            }
        }

        if (!put_f16(MO.mm0, "mm.0.weight", 4 * E, muse_mm0_hidden) ||
            !put_f16(MO.mm1, "mm.1.weight", muse_mm0_hidden, muse_mm1_hidden) ||
            !put_f16(MO.mm2, "mm.2.weight", muse_mm1_hidden, proj)) {
            release_image();
            return false;
        }
        return true;
    }

    bool stage(const Mmproj& m, bool pinned, std::string& e) {
        if (m.hp().muse_glimmer) return stage_muse(m, pinned, e);
        muse = false;
        geo = Geometry{};
        const Hparams& h = m.hp();
        cls = m.find("v.class_embd") != nullptr;
        if (cls) { geo.patch = 20; geo.merge = 2; }
        if (cls) {
            E = 1024; F = 4096; D = 64; DP = 64; patch = 20; PV = 3 * 20 * 20;
            for (int c = 0; c < 3; ++c) {
                norm.clip_mean[c] = vision::kClipMean[c];
                norm.clip_std[c] = vision::kClipStd[c];
                norm.mean[c] = h.mean[c];
                norm.std[c] = h.std[c];
            }
        }
        if (h.embd != E || h.heads != H || h.ffn != F || h.patch != patch || h.merge != 2 || h.layers < 1) {
            e = "unexpected projector hyper-parameters";
            return false;
        }
        if (cls) return stage_cls(m, pinned, e);
        hy4 = m.projector() == "hy_v4_flash";
        if (hy4) {
            const TensorRef* pt = m.find("v.position_embd.weight");
            const int64_t rows = pt && pt->ne.size() == 2 && pt->ne[0] == E ? pt->ne[1] : 0;
            edge = (int) std::lround(std::sqrt((double) rows));
            if (edge < 2 || (int64_t) edge * edge != rows) {
                e = "the position table of the projector is not a square grid";
                return false;
            }
        }
        layers = h.layers;
        proj = h.proj;
        eps = h.eps;
        size_t cur = 0;
        auto take = [&](size_t bytes) { const size_t o = cur; cur += up(bytes); return o; };
        o_wpatch = take((size_t) E * 768 * 4);
        o_wpatch2 = take(hy4 ? 0 : (size_t) E * 1536 * 4);
        o_bpatch = take((size_t) E * 4);
        o_pos = take((size_t) E * (hy4 ? (size_t) edge * edge : 2304) * 4);
        o_postw = take((size_t) E * 4);
        o_postb = take(hy4 ? 0 : (size_t) E * 4);
        o_newline = take(hy4 ? (size_t) proj * 4 : 0);
        o_bm0 = take((size_t) 4 * E * 4);
        o_bm2 = take((size_t) proj * 4);
        o_wm0 = take((size_t) 4 * E * 4 * E * 2);
        o_wm2 = take((size_t) 4 * E * proj * 2);
        LO.assign(layers, {});
        for (LayerOff& y : LO) {
            y.ln1w = take(E * 4); y.ln1b = take(E * 4); y.ln2w = take(E * 4); y.ln2b = take(E * 4);
            y.bqkv = take(3 * E * 4); y.bo = take(E * 4); y.bup = take((size_t) F * 4); y.bdown = take(E * 4);
            y.wqkv = take((size_t) 3 * E * E * 2); y.wo = take((size_t) E * E * 2);
            y.wup = take((size_t) F * E * 2); y.wdown = take((size_t) E * F * 2);
        }
        wbytes = cur;
        release_image();
        if (pinned) {
            int img_dev = -1;
            if (hipGetDevice(&img_dev) == hipSuccess) image_device = img_dev;
            else { (void) hipGetLastError(); image_device = -1; }
            if (hipHostMalloc((void**) &image, wbytes, hipHostMallocDefault) != hipSuccess) {
                (void) hipGetLastError();
                image = nullptr;
                image_device = -1;
                e = "cannot pin the encoder weights";
                return false;
            }
            image_pinned = true;
        } else {
            image = (uint8_t*) std::malloc(wbytes);
            image_pinned = false;
            image_device = -1;
            if (!image) { e = "out of memory"; return false; }
        }
        std::memset(image, 0, wbytes);
        std::string er;
        bool ok = true;
        auto put = [&](size_t off, const std::string& n, uint32_t type, int64_t count, size_t esize) {
            const auto* t = m.need(n, type, count, er);
            if (!t) { ok = false; return; }
            std::memcpy(image + off, t->data, (size_t) count * esize);
        };
        auto f32 = [&](size_t off, const std::string& n, int64_t c) { put(off, n, 0, c, 4); };
        auto b16 = [&](size_t off, const std::string& n, int64_t c) { put(off, n, 30, c, 2); };
        if (hy4) {
            f32(o_wpatch, "v.patch_embd.weight", (int64_t) E * 768);
            f32(o_newline, "v.image_newline", proj);
        } else {
            const auto* w0 = m.need("v.patch_embd.weight", 0, (int64_t) E * 768, er);
            const auto* w1 = m.need("v.patch_embd.weight.1", 0, (int64_t) E * 768, er);
            if (w0 && w1) {
                float* w = (float*) (image + o_wpatch);
                for (size_t i = 0; i < (size_t) E * 768; ++i) w[i] = ((const float*) w0->data)[i] + ((const float*) w1->data)[i];
                // a video group's taps apart: per channel, tap 0's 256 weights then tap 1's
                float* w2 = (float*) (image + o_wpatch2);
                for (size_t e = 0; e < (size_t) E; ++e)
                    for (size_t c = 0; c < 3; ++c) {
                        std::memcpy(w2 + e * 1536 + c * 512, (const float*) w0->data + e * 768 + c * 256, 256 * sizeof(float));
                        std::memcpy(w2 + e * 1536 + c * 512 + 256, (const float*) w1->data + e * 768 + c * 256, 256 * sizeof(float));
                    }
            } else ok = false;
        }
        f32(o_bpatch, "v.patch_embd.bias", E);
        f32(o_pos, "v.position_embd.weight", hy4 ? (int64_t) E * edge * edge : (int64_t) E * 2304);
        if (hy4) {
            f32(o_postw, "mm.pre_norm.weight", E);
        } else {
            f32(o_postw, "v.post_ln.weight", E);
            f32(o_postb, "v.post_ln.bias", E);
        }
        f32(o_bm0, "mm.0.bias", 4 * E);
        f32(o_bm2, "mm.2.bias", proj);
        if (hy4) {   // F32 convolutions in the file: the merge product's columns in merge order, bf16
            if (!hy4::merge_matrix(m, E, (uint16_t*) (image + o_wm0), er) || !hy4::out_matrix(m, E, proj, (uint16_t*) (image + o_wm2), er)) ok = false;
        } else {
            b16(o_wm0, "mm.0.weight", (int64_t) 4 * E * 4 * E);
            b16(o_wm2, "mm.2.weight", (int64_t) 4 * E * proj);
        }
        for (int l = 0; ok && l < layers; ++l) {
            const std::string p = "v.blk." + std::to_string(l) + ".";
            const LayerOff& y = LO[l];
            f32(y.ln1w, p + "ln1.weight", E); f32(y.ln1b, p + "ln1.bias", E);
            f32(y.ln2w, p + "ln2.weight", E); f32(y.ln2b, p + "ln2.bias", E);
            f32(y.bo, p + "attn_out.bias", E);
            f32(y.bup, p + "ffn_up.bias", F); f32(y.bdown, p + "ffn_down.bias", E);
            if (hy4) {   // q, k and v are three tensors in the file, one product here
                static const char* const qkv[3] = {"attn_q", "attn_k", "attn_v"};
                for (int i = 0; i < 3; ++i) {
                    f32(y.bqkv + (size_t) i * E * 4, p + qkv[i] + ".bias", E);
                    b16(y.wqkv + (size_t) i * E * E * 2, p + qkv[i] + ".weight", (int64_t) E * E);
                }
            } else {
                f32(y.bqkv, p + "attn_qkv.bias", 3 * E);
                b16(y.wqkv, p + "attn_qkv.weight", (int64_t) 3 * E * E);
            }
            b16(y.wo, p + "attn_out.weight", (int64_t) E * E);
            b16(y.wup, p + "ffn_up.weight", (int64_t) F * E); b16(y.wdown, p + "ffn_down.weight", (int64_t) E * F);
        }
        if (!ok) { e = er; release_image(); return false; }
        return true;
    }

    // The class-token tower's weight image: the patch product and every matrix bf16 (the file's F32 patch convolution holds
    // bf16 values), the class token and its position summed, the merge products' missing biases as zeros.
    bool stage_cls(const Mmproj& m, bool pinned, std::string& e) {
        const Hparams& h = m.hp();
        const TensorRef* pt = m.find("v.position_embd.weight");
        const int64_t rows = pt && pt->ne.size() == 2 && pt->ne[0] == E ? pt->ne[1] : 0;
        edge = (int) std::lround(std::sqrt((double) rows));
        if (edge < 2 || (int64_t) edge * edge != rows) {
            e = "the position table of the projector is not a square grid";
            return false;
        }
        layers = h.layers;
        proj = h.proj;
        eps = h.eps;
        size_t cur = 0;
        auto take = [&](size_t bytes) { const size_t o = cur; cur += up(bytes); return o; };
        o_wpatch16 = take((size_t) E * PV * 2);
        o_pos = take((size_t) E * edge * edge * 4);
        o_cls = take((size_t) E * 4);
        o_postw = take((size_t) E * 4);   // the pre-norm
        o_postb = take((size_t) E * 4);
        o_bm0 = take((size_t) 4 * E * 4);
        o_bm2 = take((size_t) proj * 4);
        o_wm0 = take((size_t) 4 * E * 4 * E * 2);
        o_wm2 = take((size_t) 4 * E * proj * 2);
        LO.assign(layers, {});
        for (LayerOff& y : LO) {
            y.ln1w = take(E * 4); y.ln1b = take(E * 4); y.ln2w = take(E * 4); y.ln2b = take(E * 4);
            y.ls1 = take(E * 4); y.ls2 = take(E * 4);
            y.bqkv = take(3 * E * 4); y.bo = take(E * 4); y.bup = take((size_t) F * 4); y.bdown = take(E * 4);
            y.wqkv = take((size_t) 3 * E * E * 2); y.wo = take((size_t) E * E * 2);
            y.wup = take((size_t) F * E * 2); y.wdown = take((size_t) E * F * 2);
        }
        wbytes = cur;
        release_image();
        if (pinned) {
            int img_dev = -1;
            if (hipGetDevice(&img_dev) == hipSuccess) image_device = img_dev;
            else { (void) hipGetLastError(); image_device = -1; }
            if (hipHostMalloc((void**) &image, wbytes, hipHostMallocDefault) != hipSuccess) {
                (void) hipGetLastError();
                image = nullptr;
                image_device = -1;
                e = "cannot pin the encoder weights";
                return false;
            }
            image_pinned = true;
        } else {
            image = (uint8_t*) std::malloc(wbytes);
            image_pinned = false;
            image_device = -1;
            if (!image) { e = "out of memory"; return false; }
        }
        std::memset(image, 0, wbytes);   // the merge products' biases stay zero
        std::string er;
        bool ok = true;
        auto put = [&](size_t off, const std::string& n, uint32_t type, int64_t count, size_t esize) {
            const auto* t = m.need(n, type, count, er);
            if (!t) { ok = false; return; }
            std::memcpy(image + off, t->data, (size_t) count * esize);
        };
        auto f32 = [&](size_t off, const std::string& n, int64_t c) { put(off, n, 0, c, 4); };
        auto b16 = [&](size_t off, const std::string& n, int64_t c) { put(off, n, 30, c, 2); };
        if (const auto* w = m.need("v.patch_embd.weight", 0, (int64_t) E * PV, er)) {   // [E][3][patch][patch]: channel, row, column
            uint16_t* d = (uint16_t*) (image + o_wpatch16);
            for (int64_t i = 0; i < (int64_t) E * PV; ++i) d[i] = hy4::bf16_of(((const float*) w->data)[i]);
        } else ok = false;
        f32(o_pos, "v.position_embd.weight", (int64_t) E * edge * edge);
        {
            const auto* a = m.need("v.class_embd", 0, E, er);
            const auto* b = m.need("v.class_position_embd.weight", 0, E, er);
            if (a && b) {
                float* d = (float*) (image + o_cls);
                for (int i = 0; i < E; ++i) d[i] = ((const float*) a->data)[i] + ((const float*) b->data)[i];
            } else ok = false;
        }
        f32(o_postw, "v.pre_ln.weight", E);
        f32(o_postb, "v.pre_ln.bias", E);
        b16(o_wm0, "mm.1.weight", (int64_t) 4 * E * 4 * E);
        b16(o_wm2, "mm.2.weight", (int64_t) 4 * E * proj);
        for (int l = 0; ok && l < layers; ++l) {
            const std::string p = "v.blk." + std::to_string(l) + ".";
            const LayerOff& y = LO[l];
            f32(y.ln1w, p + "ln1.weight", E); f32(y.ln1b, p + "ln1.bias", E);
            f32(y.ln2w, p + "ln2.weight", E); f32(y.ln2b, p + "ln2.bias", E);
            f32(y.ls1, p + "ls1.weight", E); f32(y.ls2, p + "ls2.weight", E);
            static const char* const qkv[3] = {"attn_q", "attn_k", "attn_v"};
            for (int i = 0; i < 3; ++i) {
                f32(y.bqkv + (size_t) i * E * 4, p + qkv[i] + ".bias", E);
                b16(y.wqkv + (size_t) i * E * E * 2, p + qkv[i] + ".weight", (int64_t) E * E);
            }
            f32(y.bo, p + "attn_out.bias", E);
            b16(y.wo, p + "attn_out.weight", (int64_t) E * E);
            f32(y.bup, p + "ffn_up.bias", F); f32(y.bdown, p + "ffn_down.bias", E);
            b16(y.wup, p + "ffn_up.weight", (int64_t) F * E); b16(y.wdown, p + "ffn_down.weight", (int64_t) E * F);
        }
        if (!ok) { e = er; release_image(); return false; }
        return true;
    }

    size_t arena_bytes(int max_tokens) const {
        const size_t pool = muse ? (size_t) muse_video_pool : 1;
        if (max_tokens <= 0 || (size_t) max_tokens > (size_t) INT_MAX / (4 * pool * pool)) return 0;
        const size_t n = (size_t) max_tokens * 4 * pool * pool;
        if (muse) {
            if (n == 0 || n > (std::numeric_limits<size_t>::max)()) return 0;
            const MuseWork planned = muse_work(n);
            return wbytes <= (std::numeric_limits<size_t>::max)() - planned.total()
                ? wbytes + planned.total() : 0;
        }
        return wbytes + work(n).total();
    }

    bool attach_muse(void* base, size_t bytes, int max_tokens, std::string& e) {
        if (!image) { e = "the Muse Glimmer vision weights are not staged"; return false; }
        const int pool = muse ? muse_video_pool : 1;
        if (!base || max_tokens <= 0 || max_tokens > INT_MAX / (4 * pool * pool)) {
            e = "invalid Muse Glimmer arena geometry";
            return false;
        }
        if (!create(e)) return false;
        const int nmax = max_tokens * 4 * pool * pool;
        if (nmax <= 0 || nmax > INT_MAX) { e = "Muse Glimmer workspace token count overflows"; return false; }
        const MuseWork w = muse_work((size_t) nmax);
        if (wbytes > bytes || w.total() > bytes - wbytes) {
            e = "the borrowed native dense slab is too small for Muse Glimmer weights and work buffers";
            return false;
        }

        const basalt::core::OnDevice od(device);
        struct AttachGuard {
            Impl* self;
            bool ok = false;
            ~AttachGuard() {
                if (!ok) {
                    if (self->stream) {
                        (void) hipStreamSynchronize(self->stream);
                        (void) hipGetLastError();
                    }
                    self->arena = nullptr;
                    self->arena_size = 0;
                    self->muse_nmax = 0;
                }
            }
        } guard{this};

        arena = (uint8_t*) base;
        arena_size = bytes;
        muse_nmax = nmax;
        MWO = w;
        auto weight_at = [&](size_t offset) { return arena + offset; };
        muse_patch0 = (__half*) weight_at(MO.patch0);
        muse_patch1 = (__half*) weight_at(MO.patch1);
        muse_patch_bias = (float*) weight_at(MO.patch_bias);
        muse_position = (float*) weight_at(MO.position);
        muse_pre_ln_w = (float*) weight_at(MO.pre_ln_w);
        muse_pre_ln_b = (float*) weight_at(MO.pre_ln_b);
        muse_post_ln_w = (float*) weight_at(MO.post_ln_w);
        muse_post_ln_b = (float*) weight_at(MO.post_ln_b);
        muse_mm0w = (__half*) weight_at(MO.mm0);
        muse_mm1w = (__half*) weight_at(MO.mm1);
        muse_mm2w = (__half*) weight_at(MO.mm2);

        muse_L.resize((size_t) layers);
        for (int layer = 0; layer < layers; ++layer) {
            const MuseLayerOff& offset = muse_LO[(size_t) layer];
            MuseLayer& target = muse_L[(size_t) layer];
            target.ln1w = (float*) weight_at(offset.ln1w);
            target.ln1b = (float*) weight_at(offset.ln1b);
            target.ln2w = (float*) weight_at(offset.ln2w);
            target.ln2b = (float*) weight_at(offset.ln2b);
            target.bq = (float*) weight_at(offset.bq);
            target.bk = (float*) weight_at(offset.bk);
            target.bv = (float*) weight_at(offset.bv);
            target.bo = (float*) weight_at(offset.bo);
            target.bup = (float*) weight_at(offset.bup);
            target.bdown = (float*) weight_at(offset.bdown);
            target.wq = (__half*) weight_at(offset.wq);
            target.wk = (__half*) weight_at(offset.wk);
            target.wv = (__half*) weight_at(offset.wv);
            target.wo = (__half*) weight_at(offset.wo);
            target.wup = (__half*) weight_at(offset.wup);
            target.wdown = (__half*) weight_at(offset.wdown);
        }

        auto work_at = [&](size_t offset) { return arena + wbytes + offset; };
        muse_patches = (float*) work_at(w.patches);
        muse_x = (float*) work_at(w.x);
        muse_tmp = (float*) work_at(w.tmp);
        muse_norm = (float*) work_at(w.norm);
        muse_sparse = (float*) work_at(w.sparse);
        muse_q = (float*) work_at(w.q);
        muse_k = (float*) work_at(w.k);
        muse_v = (float*) work_at(w.v);
        muse_attn = (float*) work_at(w.attn);
        muse_raster = (float*) work_at(w.raster);
        muse_pooled = (float*) work_at(w.pooled);
        muse_shuffle = (float*) work_at(w.shuffle);
        muse_mm0 = (float*) work_at(w.mm0);
        muse_mm1 = (float*) work_at(w.mm1);
        muse_out = (float*) work_at(w.out);
        muse_perm = (int32_t*) work_at(w.perm);
        muse_inv_perm = (int32_t*) work_at(w.inv_perm);
        muse_pos_w = (int32_t*) work_at(w.pos_w);
        muse_pos_h = (int32_t*) work_at(w.pos_h);
        muse_window_begin = (int32_t*) work_at(w.window_begin);
        muse_window_end = (int32_t*) work_at(w.window_end);
        muse_ds_perm = (int32_t*) work_at(w.ds_perm);
        muse_w32 = (float*) work_at(w.w32);
        muse_w32_elems = w.w32 / sizeof(float);

        CK(hipMemcpyAsync(arena, image, wbytes, hipMemcpyHostToDevice, stream));
        CK(hipStreamSynchronize(stream));
        guard.ok = true;
        return true;
    }

    bool attach(void* base, size_t bytes, int max_tokens, std::string& e) {
        if (muse) return attach_muse(base, bytes, max_tokens, e);
        if (!image) { e = "the encoder weights are not staged"; return false; }
        if (max_tokens <= 0 || max_tokens > INT_MAX / 4) { e = "invalid max_tokens"; return false; }
        if (!create(e)) return false;
        const int new_nmax = max_tokens * 4;
        const Work w = work((size_t) new_nmax);
        if (bytes < wbytes + w.total()) { e = "the encoder's device region is too small"; return false; }
        const basalt::core::OnDevice od(device);
        struct AttachGuard {
            Impl* self;
            bool ok = false;
            ~AttachGuard() {
                if (!ok) {
                    if (self->stream) {
                        (void) hipStreamSynchronize(self->stream);
                        (void) hipGetLastError();
                    }
                    self->arena = nullptr;
                    self->arena_size = 0;
                    self->nmax = 0;
                }
            }
        } guard{this};
        arena = (uint8_t*) base;
        arena_size = bytes;
        nmax = new_nmax;
        auto at = [&](size_t off) { return arena + off; };
        wpatch = (float*) at(o_wpatch); wpatch2 = (float*) at(o_wpatch2); bpatch = (float*) at(o_bpatch); pos = (float*) at(o_pos);
        postw = (float*) at(o_postw); postb = (float*) at(o_postb); newline = (float*) at(o_newline); bm0 = (float*) at(o_bm0); bm2 = (float*) at(o_bm2);
        wm0 = (__hip_bfloat16*) at(o_wm0); wm2 = (__hip_bfloat16*) at(o_wm2);
        wpatch16 = (__hip_bfloat16*) at(o_wpatch16); clsrow = (float*) at(o_cls);
        L.resize(layers);
        for (int l = 0; l < layers; ++l) {
            const LayerOff& o = LO[l];
            Layer& y = L[l];
            y.ln1w = (float*) at(o.ln1w); y.ln1b = (float*) at(o.ln1b); y.ln2w = (float*) at(o.ln2w); y.ln2b = (float*) at(o.ln2b);
            y.bqkv = (float*) at(o.bqkv); y.bo = (float*) at(o.bo); y.bup = (float*) at(o.bup); y.bdown = (float*) at(o.bdown);
            y.wqkv = (__hip_bfloat16*) at(o.wqkv); y.wo = (__hip_bfloat16*) at(o.wo);
            y.wup = (__hip_bfloat16*) at(o.wup); y.wdown = (__hip_bfloat16*) at(o.wdown);
            y.ls1 = (float*) at(o.ls1); y.ls2 = (float*) at(o.ls2);
        }
        size_t cur = wbytes;
        auto next = [&](size_t n) { uint8_t* p = at(cur); cur += n; return p; };
        d_patches = (float*) next(w.patches); x = (float*) next(w.x); g = (float*) next(w.g);
        act = (__hip_bfloat16*) next(w.act); rope = (float*) next(w.rope);
        qh = (__half*) next(w.q); kh = (__half*) next(w.k); vh = (__half*) next(w.v);
        d_out = (float*) next(w.out);
        uint8_t* ws = next(w.blas);
        (void) ws;
        CK(hipMemcpyAsync(arena, image, wbytes, hipMemcpyHostToDevice, stream));
        // the padding columns of q, k, v stay zero for good: the kernels write columns 0..71 only
        if (DP != D) {
            CK(hipMemsetAsync(qh, 0, (size_t) H * nmax * DP * sizeof(__half), stream));
            CK(hipMemsetAsync(kh, 0, (size_t) H * nmax * DP * sizeof(__half), stream));
            CK(hipMemsetAsync(vh, 0, (size_t) H * nmax * DP * sizeof(__half), stream));
        }
        CK(hipStreamSynchronize(stream));
        guard.ok = true;
        return true;
    }

    void detach() {
        const basalt::core::OnDevice od(device);
        if (stream) (void) hipStreamSynchronize(stream);
        arena = nullptr;
        arena_size = 0;
        nmax = 0;
        muse_nmax = 0;
    }

    bool init(const Mmproj& m, int max_tokens, std::string& e) {
        const int pool = m.hp().muse_glimmer ? m.hp().video_pool_factor : 1;
        if (pool <= 0 || max_tokens <= 0 || max_tokens > INT_MAX / (4 * pool * pool)) {
            e = "invalid max_tokens";
            return false;
        }
        if (own) {
            const basalt::core::OnDevice od(device);
            detach();
            (void) hipFree(own);
            own = nullptr;
        }
        if (!stage(m, false, e)) return false;
        if (muse) geo.max_tokens = max_tokens;
        if (!create(e)) { release_image(); return false; }
        const basalt::core::OnDevice od(device);
        void* base = nullptr;
        const size_t bytes = arena_bytes(max_tokens);
        if (hipMalloc(&base, bytes) != hipSuccess) {
            (void) hipGetLastError();
            release_image();
            e = "out of device memory";
            return false;
        }
        if (!attach(base, bytes, max_tokens, e)) {
            (void) hipFree(base);
            release_image();
            if (e.empty()) e = err;
            return false;
        }
        own = base;
        release_image();   // the weights are on the device
        return true;
    }
    void* own = nullptr;   // the arena `init` allocated

    bool run_muse(const std::vector<float>& patches, Size canvas, std::vector<float>& out, const TapFn& tap) {
        if (!arena || muse_nmax <= 0 || canvas.w <= 0 || canvas.h <= 0) {
            fail("Muse Glimmer image outside the attached device region");
            return false;
        }
        const int gx = canvas.w / patch, gy = canvas.h / patch;
        if (gx <= 0 || gy <= 0 || gx * patch != canvas.w || gy * patch != canvas.h) {
            fail("Muse Glimmer canvas is not aligned to the patch size");
            return false;
        }
        const int64_t n64 = (int64_t) gx * gy;
        if (n64 <= 0 || n64 > muse_nmax) {
            fail("Muse Glimmer image exceeds the attached patch-token capacity");
            return false;
        }
        const int n = (int) n64;
        const size_t patch_values = (size_t) PV;
        const bool video = patches.size() == (size_t) n * patch_values * 2;
        if (!video && patches.size() != (size_t) n * patch_values) {
            fail("Muse Glimmer patch tensor has an invalid shape");
            return false;
        }
        const int pool = video ? muse_video_pool : 1;
        MuseGlimmerLayout layout;
        if (!muse_glimmer_layout(gx, gy, muse_edge, pool, layout, err)) {
            fail("Muse Glimmer layout: " + err);
            return false;
        }
        if (layout.output_tokens() <= 0 || layout.output_tokens() > n / 4) {
            fail("Muse Glimmer output grid exceeds the attached projector buffer");
            return false;
        }

        const basalt::core::OnDevice od(device);
        StreamSyncOnFail guard{stream};
        // BASALT_VISION_PHASES=1: wall time per phase group (hip events, no per-call sync), printed once at the end
        const bool phases = std::getenv("BASALT_VISION_PHASES") != nullptr;
        struct PMark { hipEvent_t e; int tag; };
        std::vector<PMark> marks;
        auto pm = [&](int tag) {
            if (!phases) return;
            hipEvent_t e = nullptr;
            if (hipEventCreate(&e) == hipSuccess && hipEventRecord(e, stream) == hipSuccess) marks.push_back({e, tag});
        };
        auto pm_report = [&](int n, int layers) {
            if (!phases || marks.size() < 2) return;
            (void) hipStreamSynchronize(stream);
            const char* names[8] = {"embed", "norm", "gemm", "attn", "bias+rope", "post+shuffle", "adapter", "copy"};
            double sum[8] = {0};
            for (size_t i = 1; i < marks.size(); ++i) {
                float ms = 0;
                if (hipEventElapsedTime(&ms, marks[i - 1].e, marks[i].e) == hipSuccess) sum[marks[i].tag] += ms;
            }
            std::fprintf(stderr, "vision phases: n=%d layers=%d", n, layers);
            for (int t = 0; t < 8; ++t) std::fprintf(stderr, " %s=%.0f", names[t], sum[t]);
            std::fprintf(stderr, " ms\n");
            std::fflush(stderr);
            for (auto& m : marks) (void) hipEventDestroy(m.e);
            marks.clear();
        };
        // Y[M][N] = X[M][K] . W[N][K]^T through hipBLAS in f32 when the handle and the widened weight buffer
        // exist (measured 4.6-5.9 TFLOP/s against 1.5-2.5 TFLOP/s for the hand-written kernel); the f16 weight
        // matrix is widened into muse_w32 per call, so no second weight image is held. X must be contiguous in K.
        const bool use_blas = muse_w32 != nullptr && blas_ != nullptr;
        auto muse_gemm = [&](const float* X, const __half* W, float* Y, int M, int N, int K, int ldx, int x_offset) {
            if (use_blas && x_offset == 0 && ldx == K && (size_t) N * (size_t) K <= muse_w32_elems) {
                launch_muse_to_f32(W, muse_w32, (size_t) N * (size_t) K, stream);
                pm(7);
                float alpha = 1.0f, beta = 0.0f;
                const hipblasStatus_t bs = hipblasSgemm((hipblasHandle_t) blas_, HIPBLAS_OP_T, HIPBLAS_OP_N,
                                                        N, M, K, &alpha, muse_w32, K, X, K, &beta, Y, N);
                if (bs == HIPBLAS_STATUS_SUCCESS) { pm(2); return; }
                (void) hipGetLastError();
            }
            launch_muse_gemm_f16(X, W, Y, M, N, K, ldx, x_offset, stream);
        };
        auto host_tap = [&](const std::string& name, const float* dev, size_t count) -> bool {
            if (!tap) return true;
            CK(hipStreamSynchronize(stream));
            std::vector<float> values(count);
            if (count) CK(basalt::core::device_copy(values.data(), dev, count * sizeof(float), hipMemcpyDeviceToHost));
            tap(name, values.data(), count);
            return true;
        };
        auto copy_indices = [&](int32_t* destination, const std::vector<int32_t>& source) -> bool {
            if (source.empty()) return true;
            CK(hipMemcpyAsync(destination, source.data(), source.size() * sizeof(int32_t),
                              hipMemcpyHostToDevice, stream));
            return true;
        };

        if (!patches.empty())
            CK(hipMemcpyAsync(muse_patches, patches.data(), patches.size() * sizeof(float),
                              hipMemcpyHostToDevice, stream));
        CK(hipMemcpyAsync(muse_perm, layout.perm.data(), (size_t) n * sizeof(int32_t), hipMemcpyHostToDevice, stream));
        CK(hipMemcpyAsync(muse_inv_perm, layout.inv_perm.data(), (size_t) n * sizeof(int32_t), hipMemcpyHostToDevice, stream));
        CK(hipMemcpyAsync(muse_pos_w, layout.pos_w.data(), (size_t) n * sizeof(int32_t), hipMemcpyHostToDevice, stream));
        CK(hipMemcpyAsync(muse_pos_h, layout.pos_h.data(), (size_t) n * sizeof(int32_t), hipMemcpyHostToDevice, stream));
        CK(hipMemcpyAsync(muse_window_begin, layout.window_begin.data(), (size_t) n * sizeof(int32_t),
                          hipMemcpyHostToDevice, stream));
        CK(hipMemcpyAsync(muse_window_end, layout.window_end.data(), (size_t) n * sizeof(int32_t),
                          hipMemcpyHostToDevice, stream));
        if (!copy_indices(muse_ds_perm, layout.ds_perm)) return false;

        muse_gemm(muse_patches, muse_patch0, muse_x, n, E, PV,
                             video ? 2 * PV : PV, 0);
        CK(hipGetLastError());
        muse_gemm(muse_patches, muse_patch1, muse_tmp, n, E, PV,
                             video ? 2 * PV : PV, video ? PV : 0);
        CK(hipGetLastError());
        launch_muse_embed(muse_x, muse_tmp, muse_patch_bias, muse_position, n, gx, gy, muse_edge, E, stream);
        CK(hipGetLastError());
        pm(0);
        if (!host_tap("embed", muse_x, (size_t) n * E)) return false;

        if (muse_pre_ln) {
            launch_muse_layer_norm(muse_x, muse_pre_ln_w, muse_pre_ln_b, muse_norm, n, E, eps, stream);
            CK(hipGetLastError());
        } else {
            launch_muse_copy(muse_x, muse_norm, (size_t) n * E, stream);
            CK(hipGetLastError());
        }
        launch_muse_gather(muse_norm, muse_perm, muse_sparse, n, E, stream);
        CK(hipGetLastError());
        pm(1);
        float* current = muse_sparse;
        if (!host_tap("after_sp_perm", current, (size_t) n * E)) return false;

        for (int layer = 0; layer < layers; ++layer) {
            const MuseLayer& weights = muse_L[(size_t) layer];
            launch_muse_layer_norm(current, weights.ln1w, weights.ln1b, muse_norm, n, E, eps, stream);
            CK(hipGetLastError());

            muse_gemm(muse_norm, weights.wq, muse_q, n, E, E, E, 0);
            CK(hipGetLastError());
            muse_gemm(muse_norm, weights.wk, muse_k, n, E, E, E, 0);
            CK(hipGetLastError());
            muse_gemm(muse_norm, weights.wv, muse_v, n, E, E, E, 0);
            CK(hipGetLastError());

            pm(2);
            launch_muse_add_bias(muse_q, weights.bq, n, E, stream);
            launch_muse_add_bias(muse_k, weights.bk, n, E, stream);
            launch_muse_add_bias(muse_v, weights.bv, n, E, stream);
            CK(hipGetLastError());
            launch_muse_rope(muse_q, muse_k, muse_pos_w, muse_pos_h, n, E, muse_heads,
                             muse_head_dim, muse_rope_theta, stream);
            CK(hipGetLastError());
            pm(4);

            const bool global = ((layer + 1) % muse_sparse_factor) == 0 || layer == layers - 1;
            launch_muse_attention(muse_q, muse_k, muse_v, muse_attn, muse_window_begin, muse_window_end,
                                  n, E, muse_heads, muse_head_dim, global, 1.0f / sqrtf((float) muse_head_dim), stream);
            CK(hipGetLastError());
            pm(3);
            muse_gemm(muse_attn, weights.wo, muse_tmp, n, E, E, E, 0);
            CK(hipGetLastError());
            pm(2);
            launch_muse_residual(current, muse_tmp, weights.bo, n, E, stream);
            CK(hipGetLastError());
            if (!host_tap("ffn_inp." + std::to_string(layer), current, (size_t) n * E)) return false;

            launch_muse_layer_norm(current, weights.ln2w, weights.ln2b, muse_norm, n, E, eps, stream);
            CK(hipGetLastError());
            muse_gemm(muse_norm, weights.wup, muse_tmp, n, F, E, E, 0);
            CK(hipGetLastError());
            pm(2);
            launch_muse_gelu_bias(muse_tmp, weights.bup, (size_t) n * F, F, stream);
            CK(hipGetLastError());
            muse_gemm(muse_tmp, weights.wdown, muse_attn, n, E, F, F, 0);
            CK(hipGetLastError());
            pm(2);
            launch_muse_residual(current, muse_attn, weights.bdown, n, E, stream);
            CK(hipGetLastError());
            pm(1);
            if (!host_tap("layer_out." + std::to_string(layer), current, (size_t) n * E)) return false;
        }

        const float* final_rows = current;
        if (muse_post_ln) {
            launch_muse_layer_norm(current, muse_post_ln_w, muse_post_ln_b, muse_norm, n, E, eps, stream);
            CK(hipGetLastError());
            final_rows = muse_norm;
        }
        launch_muse_gather(final_rows, muse_inv_perm, muse_raster, n, E, stream);
        CK(hipGetLastError());
        if (!host_tap("after_inv_perm", muse_raster, (size_t) n * E)) return false;

        launch_muse_pool(muse_raster, muse_pooled, gx, gy, E, pool, stream);
        CK(hipGetLastError());
        const int pooled_tokens = layout.pooled_tokens();
        if (!host_tap("video_pool", muse_pooled, (size_t) pooled_tokens * E)) return false;

        const int output_tokens = layout.output_tokens();
        launch_muse_shuffle(muse_pooled, muse_ds_perm, muse_shuffle, pooled_tokens, output_tokens, E, stream);
        CK(hipGetLastError());
        pm(5);
        if (!host_tap("pixel_shuffle", muse_shuffle, (size_t) output_tokens * 4 * E)) return false;

        muse_gemm(muse_shuffle, muse_mm0w, muse_mm0, output_tokens, muse_mm0_hidden, 4 * E, 4 * E, 0);
        CK(hipGetLastError());
        launch_muse_gelu_bias(muse_mm0, nullptr, (size_t) output_tokens * muse_mm0_hidden, muse_mm0_hidden, stream);
        CK(hipGetLastError());
        muse_gemm(muse_mm0, muse_mm1w, muse_mm1, output_tokens, muse_mm1_hidden,
                             muse_mm0_hidden, muse_mm0_hidden, 0);
        CK(hipGetLastError());
        launch_muse_gelu_bias(muse_mm1, nullptr, (size_t) output_tokens * muse_mm1_hidden, muse_mm1_hidden, stream);
        CK(hipGetLastError());
        muse_gemm(muse_mm1, muse_mm2w, muse_out, output_tokens, proj,
                             muse_mm1_hidden, muse_mm1_hidden, 0);
        CK(hipGetLastError());
        pm(6);

        pm_report(n, layers);
        out.resize((size_t) output_tokens * proj);
        CK(hipMemcpyAsync(out.data(), muse_out, out.size() * sizeof(float), hipMemcpyDeviceToHost, stream));
        CK(hipStreamSynchronize(stream));
        CK(hipGetLastError());
        guard.ok = true;
        if (tap) tap("out", out.data(), out.size());
        return true;
    }

    bool run(const std::vector<float>& patches, Size canvas, std::vector<float>& out, const TapFn& tap) {
        if (muse) return run_muse(patches, canvas, out, tap);
        if (cls) { fail("this projector reads a picture, not patch rows"); return false; }
        if (!arena || nmax <= 0 || canvas.w <= 0 || canvas.h <= 0) {
            fail("image outside the sized range");
            return false;
        }
        const int gx = canvas.w / 16, gy = canvas.h / 16;
        const int64_t n64 = (int64_t) gx * (int64_t) gy;
        if (gx <= 0 || gy <= 0 || (gx & 1) != 0 || (gy & 1) != 0 || n64 > nmax) {
            fail("image outside the sized range");
            return false;
        }
        const int n = (int) n64, m = n / 4, ow = gx / 2;
        const bool pair = !hy4 && (int64_t) patches.size() == (int64_t) n * 1536;   // a video group: the two taps apart
        const int out_rows = hy4 ? m + m / ow : m;
        if ((!pair && (int64_t) patches.size() != (int64_t) n * 768) || (hy4 && out_rows > nmax / 4 + (int) kNewlineRows)) {
            fail("image outside the sized range");
            return false;
        }
        const basalt::core::OnDevice od(device);
        StreamSyncOnFail guard{stream};
        auto host_tap = [&](const std::string& name, const void* dev, size_t count, bool bf) -> bool {
            if (!tap) return true;
            CK(hipStreamSynchronize(stream));
            std::vector<float> h(count);
            if (!bf) CK(basalt::core::device_copy(h.data(), dev, count * 4, hipMemcpyDeviceToHost));
            else {
                std::vector<__hip_bfloat16> b(count);
                CK(basalt::core::device_copy(b.data(), dev, count * 2, hipMemcpyDeviceToHost));
                for (size_t i = 0; i < count; ++i) h[i] = __bfloat162float(b[i]);
            }
            tap(name, h.data(), count);
            return true;
        };
        // a video group's rows are twice as wide: they go to the FFN buffer, which is free until the first layer
        float* in = pair ? g : d_patches;
        CK(hipMemcpyAsync(in, patches.data(), patches.size() * 4, hipMemcpyHostToDevice, stream));
        if (!gemm_f32(in, pair ? wpatch2 : wpatch, x, n, E, pair ? 1536 : 768)) return false;
        if (hy4) launch_embed_finish_interp(x, bpatch, pos, n, gx, gy, edge, stream);
        else launch_embed_finish(x, bpatch, pos, n, gx, gy, stream);
        if (!hy4) launch_rope_table(rope, n, gx, stream);
        if (!host_tap("embed", x, (size_t) n * E, false)) return false;
        const float scale_log2 = (1.0f / sqrtf((float) D)) * 1.4426950408889634f;
        for (int l = 0; l < layers; ++l) {
            const Layer& y = L[l];
            launch_layernorm(x, y.ln1w, y.ln1b, act, n, E, eps, stream);
            if (!gemm_bf16(act, y.wqkv, g, n, 3 * E, E)) return false;
            if (hy4) launch_qkv_plain(g, y.bqkv, qh, kh, vh, n, stream);
            else launch_qkv_epilogue(g, y.bqkv, rope, qh, kh, vh, n, stream);
            launch_attention(qh, kh, vh, act, n, 0, n, D, scale_log2, stream);
            if (!gemm_bf16(act, y.wo, g, n, E, E)) return false;
            launch_bias_residual(x, g, y.bo, n, E, stream);
            if (!host_tap("ffn_inp." + std::to_string(l), x, (size_t) n * E, false)) return false;
            launch_layernorm(x, y.ln2w, y.ln2b, act, n, E, eps, stream);
            if (!gemm_bf16(act, y.wup, g, n, F, E)) return false;
            launch_bias_gelu(g, y.bup, act, n, F, stream);
            if (!gemm_bf16(act, y.wdown, g, n, E, F)) return false;
            launch_bias_residual(x, g, y.bdown, n, E, stream);
            if (!host_tap("layer_out." + std::to_string(l), x, (size_t) n * E, false)) return false;
        }
        if (hy4) launch_rmsnorm(x, postw, act, n, eps, stream);
        else launch_layernorm(x, postw, postb, act, n, E, eps, stream);
        if (!host_tap("post_ln", act, (size_t) n * E, true)) return false;
        if (!gemm_bf16(act, wm0, g, m, 4 * E, 4 * E)) return false;
        if (hy4) launch_bias_gelu_erf(g, bm0, act, m, 4 * E, stream);
        else launch_bias_gelu(g, bm0, act, m, 4 * E, stream);
        if (!gemm_bf16(act, wm2, g, m, proj, 4 * E)) return false;
        if (hy4) launch_bias_copy_lines(g, bm2, newline, d_out, m, proj, ow, stream);
        else launch_bias_copy(g, bm2, d_out, m, proj, stream);
        out.resize((size_t) out_rows * proj);
        CK(hipMemcpyAsync(out.data(), d_out, out.size() * 4, hipMemcpyDeviceToHost, stream));
        CK(hipStreamSynchronize(stream));
        CK(hipGetLastError());
        guard.ok = true;
        if (tap) tap("out", out.data(), out.size());
        return true;
    }
    // The class-token tower on a picture at its own size: its bytes go to the device, which cuts them into normalised bf16
    // patch rows; the sequence is the class token and the patches in merge order; every product runs a chunk of rows.
    bool run_cls(const Image& img, std::vector<float>& out, const TapFn& tap) {
        if (!arena || nmax <= 0 || img.w <= 0 || img.h <= 0 ||
            img.rgb.size() != (size_t) img.w * (size_t) img.h * 3) {
            fail("image outside the sized range");
            return false;
        }
        const int cell = 2 * patch;
        const int64_t cols64 = ((int64_t) img.w + cell - 1) / cell;
        const int64_t rows64 = ((int64_t) img.h + cell - 1) / cell;
        const int64_t n64 = (2 * cols64) * (2 * rows64);
        if (n64 <= 0 || n64 > nmax) {
            fail("image outside the sized range");
            return false;
        }
        const int cols = (int) cols64, rows = (int) rows64;
        const int gx = 2 * cols, gy = 2 * rows, n = (int) n64, T = n + 1, m = cols * rows;
        const basalt::core::OnDevice od(device);
        StreamSyncOnFail guard{stream};
        auto host_tap = [&](const std::string& name, const float* dev, size_t count) -> bool {
            if (!tap) return true;
            CK(hipStreamSynchronize(stream));
            std::vector<float> hbuf(count);
            CK(basalt::core::device_copy(hbuf.data(), dev, count * 4, hipMemcpyDeviceToHost));
            tap(name, hbuf.data(), count);
            return true;
        };
        const uint8_t* d_img = (const uint8_t*) d_patches;
        CK(hipMemcpyAsync(d_patches, img.rgb.data(), img.rgb.size(), hipMemcpyHostToDevice, stream));
        for (int r0 = 0; r0 < n; r0 += kChunkRows) {
            const int c = std::min(kChunkRows, n - r0);
            launch_patch_rows(d_img, img.w, img.h, gx, patch, norm, act, r0, c, stream);
            if (!gemm_bf16(act, wpatch16, x + (size_t) (1 + r0) * E, c, E, PV)) return false;
        }
        launch_embed_cls(x, clsrow, pos, gx, gy, edge, E, stream);
        if (!host_tap("embed", x, (size_t) T * E)) return false;
        launch_layernorm_inplace(x, postw, postb, T, eps, stream);
        if (!host_tap("pre_ln", x, (size_t) T * E)) return false;
        launch_rope_axial(rope, T, gx, stream);
        const float scale_log2 = (1.0f / sqrtf((float) D)) * 1.4426950408889634f;
        for (int l = 0; l < layers; ++l) {
            const Layer& y = L[l];
            for (int r0 = 0; r0 < T; r0 += kChunkRows) {   // q, k and v of every row before any row's attention
                const int c = std::min(kChunkRows, T - r0);
                launch_layernorm(x + (size_t) r0 * E, y.ln1w, y.ln1b, act, c, E, eps, stream);
                if (!gemm_bf16(act, y.wqkv, g, c, 3 * E, E)) return false;
                launch_qkv_axial(g, y.bqkv, rope, qh, kh, vh, T, r0, c, stream);
            }
            for (int r0 = 0; r0 < T; r0 += kChunkRows) {
                const int c = std::min(kChunkRows, T - r0);
                float* xr = x + (size_t) r0 * E;
                launch_attention(qh, kh, vh, act, T, r0, r0 + c, D, scale_log2, stream);
                if (!gemm_bf16(act, y.wo, g, c, E, E)) return false;
                launch_bias_scale_residual(xr, g, y.bo, y.ls1, c, E, stream);
                launch_layernorm(xr, y.ln2w, y.ln2b, act, c, E, eps, stream);
                if (!gemm_bf16(act, y.wup, g, c, F, E)) return false;
                launch_bias_gelu_erf(g, y.bup, act, c, F, stream);
                if (!gemm_bf16(act, y.wdown, g, c, E, F)) return false;
                launch_bias_scale_residual(xr, g, y.bdown, y.ls2, c, E, stream);
            }
            if (!host_tap("layer_out." + std::to_string(l), x, (size_t) T * E)) return false;
        }
        // a cell's four patch rows follow each other: the patches' rows are the merge products' [m][4E] input
        for (int c0 = 0; c0 < m; c0 += kChunkRows) {
            const int c = std::min(kChunkRows, m - c0);
            launch_to_bf16(x + (size_t) (1 + 4 * c0) * E, act, (size_t) c * 4 * E, stream);
            if (!gemm_bf16(act, wm0, g, c, 4 * E, 4 * E)) return false;
            launch_bias_gelu_erf(g, bm0, act, c, 4 * E, stream);
            if (!gemm_bf16(act, wm2, d_out + (size_t) c0 * proj, c, proj, 4 * E)) return false;
        }
        out.resize((size_t) m * proj);
        CK(hipMemcpyAsync(out.data(), d_out, out.size() * 4, hipMemcpyDeviceToHost, stream));
        CK(hipStreamSynchronize(stream));
        CK(hipGetLastError());
        guard.ok = true;
        if (tap) tap("out", out.data(), out.size());
        return true;
    }
};

HipEncoder::HipEncoder() : impl_(new Impl) {}
HipEncoder::~HipEncoder() = default;

bool HipEncoder::init(const Mmproj& mp, int max_tokens, std::string& err) {
    if (impl_->init(mp, max_tokens, err)) return true;
    if (err.empty()) err = impl_->err;
    return false;
}

bool HipEncoder::encode(const std::vector<float>& patches, Size canvas, std::vector<float>& out, const TapFn& tap) {
    return impl_->run(patches, canvas, out, tap);
}

bool HipEncoder::encode_padded(const Image& img, std::vector<float>& out, const TapFn& tap) {
    if (!impl_->cls) {
        impl_->fail("this projector reads patch rows, not a picture");
        return false;
    }
    return impl_->run_cls(img, out, tap);
}

bool HipEncoder::stage(const Mmproj& mp, bool pinned, std::string& err) { return impl_->stage(mp, pinned, err); }
bool HipEncoder::create(std::string& err) { return impl_->create(err); }
Geometry HipEncoder::geometry() const { return impl_->geo; }
bool HipEncoder::is_muse_glimmer() const { return impl_->muse; }
int HipEncoder::output_dim() const { return impl_->proj; }
Size HipEncoder::output_grid(Size canvas, bool video) const {
    if (!impl_->muse) return {canvas.w / 32, canvas.h / 32};
    const int pool = video ? impl_->muse_video_pool : 1;
    return {canvas.w / impl_->patch / pool / 2, canvas.h / impl_->patch / pool / 2};
}
size_t HipEncoder::weights_bytes() const { return impl_->wbytes; }
size_t HipEncoder::arena_bytes(int max_tokens) const { return impl_->arena_bytes(max_tokens); }
bool HipEncoder::attach(void* arena, size_t bytes, int max_tokens, std::string& err) {
    if (impl_->attach(arena, bytes, max_tokens, err)) return true;
    if (err.empty()) err = impl_->err;
    return false;
}
void HipEncoder::detach() { impl_->detach(); }
size_t HipEncoder::device_bytes() const { return impl_->arena_size; }
std::string HipEncoder::last_error() const { return impl_->err; }

}  // namespace basalt::vision
