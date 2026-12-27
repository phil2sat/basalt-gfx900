#include "basalt/models/museglimmer/shared_compat.hpp"
#include "run.hpp"
#include "basalt/models/museglimmer/prefill/prefill.hpp"
#include "basalt/models/museglimmer/decode/mtp.hpp"
#include "basalt/models/museglimmer/decode/layout.hpp"
#include "basalt/models/museglimmer/kernels/qsa.hpp"
#include "basalt/models/museglimmer/kernels/attn.hpp"
#include "basalt/models/museglimmer/decode/layer.hpp"
#include "basalt/models/museglimmer/decode/native_head.hpp"
#include "basalt/models/museglimmer/kernels/verify_kernels.hpp"
#include "basalt/core/peer_experts.hpp"
#include "basalt/models/museglimmer/prefill/kernels.hpp"
#include <algorithm>
#include <future>

namespace basalt::models::museglimmer::prefill {
using namespace detail;

bool Prefill::Run::Chunk::inputs() {
    // ---- embeddings, broadcast to the four streams - or, in a later stage of a layer split, the rows the
    // previous stage handed on
    if (owner.hand_in_ != nullptr) {
        const size_t row = (size_t) (g.hc == 0 ? N : D);   // a dense model's row is N wide (no hyper-connection streams)
        if (hipMemcpyAsync(g.hc == 0 ? m.mg_res : m.R, owner.hand_in_ + (size_t) c0 * row, (size_t) T * row * 4,
                            hipMemcpyHostToDevice, m.cs) != hipSuccess) {
            err = "prefill: the layer split's hand-off upload failed";
            return false;
        }
    }
    // the whole chunk's rows in one gather (the same per-element arithmetic as the per-token path, so the
    // same bits); a chunk with picture rows, or a token outside the table, takes the per-token path
    bool batched = first_stage && m.tok_dev != nullptr;
    const core::NativeEmbed* nemb = core::native_embed();
    const basalt::core::WeightRef* wemb = nemb ? nullptr : m.wt->find("token_embd.weight");
    if (batched && nemb == nullptr &&
        (wemb == nullptr || wemb->codebook_iq4nl || wemb->ne0 != g.n_embd || wemb->group_elems <= 0 ||
         (wemb->code_bits != 2 && wemb->code_bits != 4 && wemb->code_bits != 8)))
        batched = false;
    for (int64_t t = 0; batched && t < T; ++t) {
        const int64_t tok = tokens[c0 + t];
        if ((owner.embd_rows && owner.embd_rows[p0 + t]) || tok < 0 || (wemb && tok >= wemb->ne1)) batched = false;
        else m.tok_host[(size_t) t] = (int32_t) tok;
    }
    if (batched) {
        if (hipMemcpyAsync(m.tok_dev, m.tok_host.data(), (size_t) T * sizeof(int32_t), hipMemcpyHostToDevice,
                            m.cs) != hipSuccess) {
            err = "prefill: the token id upload failed";
            return false;
        }
        if (nemb) {
            nemb->gather_dev(m.tok_dev, T, m.emb, m.cs);
        } else {
            const auto* codes = (const uint8_t*) wemb->data;
            const auto* scales = (const float*) (codes + wemb->codes_bytes);
            const auto* offsets = wemb->has_offset ? (const float*) (codes + wemb->codes_bytes + wemb->scales_bytes)
                                                   : nullptr;
            basalt::models::museglimmer::kernels::embedding_gather_dev(codes, scales, offsets, m.tok_dev, (int) T, wemb->ne0,
                                                  wemb->code_bits, wemb->code_bias, wemb->group_elems,
                                                  (uint64_t) (wemb->ne0 / (8 / wemb->code_bits)),
                                                  (uint64_t) (wemb->ne0 / wemb->group_elems), m.emb, m.cs);
        }
    }
    for (int64_t t = 0; first_stage && !batched && t < T; ++t) {
        const float* row = owner.embd_rows ? owner.embd_rows[p0 + t] : nullptr;
        if (row) {
            if (hipMemcpyAsync(m.emb + t * N, row, (size_t) N * 4, hipMemcpyHostToDevice, m.cs) != hipSuccess) {
                err = "prefill: the image embedding upload failed";
                return false;
            }
        } else if (!core::embed_row(*m.wt, g, tokens[c0 + t], m.emb + t * N, m.cs, err)) {
            return false;
        }
    }
    if (g.hc == 0) {
        // dense (Muse Glimmer): the embedding row IS the residual row; then this chunk's RoPE positions and the MMQ
        // row bounds
        if (first_stage &&
            hipMemcpyAsync(m.mg_res, m.mg_emb, (size_t) T * N * 4, hipMemcpyDeviceToDevice, m.cs) != hipSuccess) {
            err = "prefill: the residual upload failed";
            return false;
        }
        // the weightless embedding norm, as `embed_row` applies it on the token path: the batched gather does not
        // (the per-token fallback above went through `embed_row` and has it already)
        if (first_stage && batched && g.embed_norm)
            basalt::models::museglimmer::rms_norm_rows_noweight(m.mg_res, m.mg_res, T, N, (float) g.rms_eps, m.cs);
        m.mg_pos_host.resize((size_t) T * 3);
        for (int64_t t = 0; t < T; ++t)
            for (int a = 0; a < 3; ++a) m.mg_pos_host[(size_t) (t * 3 + a)] = (int32_t) (p0 + t);
        const int32_t bounds[2] = {0, (int32_t) T};
        if (hipMemcpyAsync(m.mg_pos_dev, m.mg_pos_host.data(), (size_t) T * 3 * 4, hipMemcpyHostToDevice, m.cs) !=
                hipSuccess ||
            hipMemcpyAsync(m.mg_bounds_dev, bounds, sizeof bounds, hipMemcpyHostToDevice, m.cs) != hipSuccess) {
            err = "prefill: the position upload failed";
            return false;
        }
        for (int64_t t = 0; t < T; ++t) { prev[0] = prev[1]; prev[1] = (int32_t) tokens[c0 + t]; }
        return true;
    }
    if (first_stage) gr_broadcast(m.emb, m.R, T, m.cs);
    // ---- the PLE rows of the whole chunk, one batched SSD request on a thread (see ple_gather).  A later chunk's
    // were read ahead during the previous chunk; the first chunk's are read beside layer 0 - they are needed from
    // layer 1 on, and gathering them here first would leave the GPU idle for the whole read
    if (ple_on && !ple_next.valid())
        ple_next = std::async(std::launch::async, [&run = run, c0 = c0, b = ple_buf] {
            return run.ple_gather(c0, b, run.ple_next_err);
        });
    for (int64_t t = 0; t < T; ++t) { prev[0] = prev[1]; prev[1] = (int32_t) tokens[c0 + t]; }
    // ---- the QSA step records of every position in the chunk
    for (int64_t t = 0; t < T; ++t) basalt::models::museglimmer::kernels::qsa_step_fill(m.steps_host.data() + t * basalt::models::museglimmer::kernels::kStepCount, p0 + t, s);
    hip_check_log(hipMemcpyAsync(m.steps_dev, m.steps_host.data(), (size_t) T * basalt::models::museglimmer::kernels::kStepCount * 4,
                                 hipMemcpyHostToDevice, m.cs), "hipMemcpyAsync");
    for (int64_t l = 0; l < LB; ++l) (core::is_qsa_layer(g, l) ? qsa_index : gdn_index) += 1;
    return true;
}

}  // namespace basalt::models::museglimmer::prefill
