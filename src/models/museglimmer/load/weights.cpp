#include "basalt/models/museglimmer/shared_compat.hpp"
#include "basalt/kernels/hip_check.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/device_copy.hpp"
#include "basalt/models/museglimmer/shared_names.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/models/museglimmer/decode/dflash.hpp"
#include "basalt/models/museglimmer/decode/native_dense.hpp"
#include "basalt/models/museglimmer/decode/session.hpp"
#include "context.hpp"

#include <limits>

namespace basalt::models::museglimmer::generate {

int weights(Context& context) {
    auto& o = *context.o;
    auto& srcs = *context.srcs;
    auto& pack_files = *context.pack_files;
    auto& multi_gpu = *context.multi_gpu;
    auto& err = *context.err;
    auto& g = *context.g;
    auto& K = *context.K;
    auto& skip = *context.skip;
    auto& hc8_names = *context.hc8_names;
    auto& pool_bytes = *context.pool_bytes;
    auto& model_file = *context.model_file;

    // The DFlash GGUF is a separate architecture inside the .basalt pack. Keep its file mapping alive through
    // sessions, graph capture, and serving; the execution path will consume the validated target taps below.
    context.dflash_storage = std::make_shared<basalt::models::museglimmer::core::DFlashModel>();
    context.dflash = context.dflash_storage.get();
    const basalt::core::FileRange dflash_section = model_file.range("dflash/gguf");
    if (!dflash_section.empty()) {
        if (o.native_shards.empty() || !context.dflash->inspect(dflash_section, o.native_shards.front(), g, err))
            return fatal_start_error(err.empty() ? "DFlash section has no target GGUF metadata source" : err);
        basalt::log::info("basalt museglimmer", "DFlash-2 assistant: %lld layers, block %lld, %zu target taps, "
                          "%zu tensors, %.2f GiB of packed tensor payload (%.2f GiB including alignment); "
                          "embedded in %s",
                          (long long) context.dflash->geometry().layers, (long long) context.dflash->geometry().block_size,
                          context.dflash->geometry().target_layers.size(), context.dflash->tensor_count(),
                          (double) context.dflash->weight_bytes() / 1073741824.0,
                          (double) context.dflash->device_bytes() / 1073741824.0, o.model.c_str());
    } else if (o.spec > 1) {
        return fatal_start_error("--spec requires the Muse Glimmer DFlash-2 assistant in the pack's dflash/gguf section");
    }

    // ---- the model's bytes from the model file's tables: the dense weights, the 8-bit copies, the draft layer, the head
    // and every expert (what the RAM and VRAM checks below weigh; the start's total is what its pass places).
    uint64_t model_bytes = 0, expert_total_bytes = 0, rocm0_fixed_bytes = 0;   // the latter: all but the cache fill
    // a DENSE model (Muse Glimmer: n_expert 0) has no routed experts; there is no blob layout to ask for their size
    if (g.n_expert > 0)
        for (int64_t l = 0; l < g.n_layers; ++l)
            expert_total_bytes += (uint64_t) g.n_expert * basalt::kernels::cpu::expert_layout().blob_bytes(l);
    // The default expert mode copies every expert into RAM and keeps it there, so a machine that cannot hold them
    // would swap until it froze.  Refuse before anything is allocated.  (A shared arena may already be in RAM.)
    if (!o.mmap_experts && o.shared_expert_arena.empty()) {
        bool known = false;
        const uint64_t budget = basalt::platform::ram_budget(&known);
        if (known && expert_total_bytes > budget) {
            basalt::log::error("basalt", "the experts need %.1f GiB of RAM, %.1f GiB is available; use "
                                 "--resident-experts or --mmap-experts",
                         (double) expert_total_bytes / 1073741824.0,
                         (double) basalt::platform::available_memory() / 1073741824.0);
            return 1;
        }
    }
    uint64_t dense_bytes = 0, mtp_bytes = 0, head_bytes = 0;
    uint64_t dflash_bytes = 0, dflash_session_bytes = 0, dense_stream_slot = 0, dense_stream_scratch = 0;
    int64_t dflash_prompt_rows = 1;
    uint64_t dense_resident_raw = 0;
    int64_t dense_stream_first = g.n_layers;
    std::set<std::string> index_names;
    for_each_index_name(pack_files.index, [&](const std::string& n) { index_names.insert(n); });
    const bool dflash_requested = o.spec > 1;
    if (dflash_requested && (!context.dflash || !context.dflash->present())) {
        return fatal_start_error("--spec requires the Muse Glimmer DFlash-2 assistant in the pack's dflash/gguf section");
    }
    if (dflash_requested && (!o.mtp.empty() || multi_gpu || o.batch > 0)) {
        return fatal_start_error("Muse Glimmer DFlash-2 currently requires one GPU, one sequence slot, and no MTP drafter");
    }
    if (dflash_requested) {
        dflash_prompt_rows = o.prefill_auto
            ? std::max<int64_t>(1, std::min(o.prefill_auto_max, o.max_context))
            : std::max<int64_t>(1, o.prefill_chunk);
        if (!basalt::models::museglimmer::core::DFlashSession::plan_bytes(
                context.dflash->geometry(), dflash_prompt_rows, dflash_session_bytes, err)) {
            return fatal_start_error("DFlash sequence-state plan: " + err);
        }
    }

    std::vector<uint64_t> native_per_layer;
    uint64_t native_shared = 0;
    const bool planned =
        basalt::models::museglimmer::core::NativeDense::plan_bytes(o.native_shards, true, 0, -1, dense_bytes, err) &&
        basalt::models::museglimmer::core::NativeHead::plan_bytes(o.native_shards, head_bytes, err) &&
        (o.mtp.empty() || o.spec < 2 ||
         basalt::models::museglimmer::core::MtpDrafter::plan_bytes(basalt::models::museglimmer::core::MtpFiles::from(srcs),
                                               basalt::models::museglimmer::core::mtp_geometry(basalt::models::museglimmer::core::MtpFiles::from(srcs), g),
                                               mtp_bytes, err));
    if (planned && dflash_requested) {
        if (!basalt::models::museglimmer::core::NativeDense::plan_bytes_by_layer(
                o.native_shards, true, g.n_layers, native_per_layer, native_shared, err) ||
            !basalt::models::museglimmer::core::NativeDenseStream::plan_bytes(
                o.native_shards, 2, g.n_layers, dense_stream_slot, dense_stream_scratch, err)) {
            return fatal_start_error("DFlash target-layer residency plan: " + err);
        }
        if (native_per_layer.size() != (size_t) g.n_layers) {
            return fatal_start_error("DFlash target-layer residency plan returned an incomplete layer table");
        }

        // DFlash remains resident. The target's tail layers can be streamed through one fixed native projection slot.
        // Price persistent target/prompt state, the native head, the target arena, the assistant, and verify/runtime
        // headroom before selecting the largest resident prefix. The layer-1 PLE key stays in the resident prefix.
        size_t free_bytes = 0, total_bytes = 0;
        if (const hipError_t e = basalt::core::gpu_mem_info(&free_bytes, &total_bytes); e != hipSuccess) {
            (void) hipGetLastError();
            return fatal_start_error(std::string("DFlash VRAM preflight failed: ") + hipGetErrorString(e));
        }
        const uint64_t session_reserve =
            basalt::models::museglimmer::core::session_bytes(g, o.max_context, K) +
            basalt::models::museglimmer::core::prompt_session_bytes(g, o.max_context, 0, -1);
        constexpr uint64_t kVerifyAndDFlashReserve = 768ull << 20;
        auto checked_add = [](uint64_t& total, uint64_t value) {
            if (value > (std::numeric_limits<uint64_t>::max)() - total) return false;
            total += value;
            return true;
        };

        bool found_fit = false;
        uint64_t required_fit = 0;
        for (int64_t first_stream = g.n_layers; first_stream >= 2; --first_stream) {
            uint64_t resident_raw = native_shared;
            bool arithmetic_ok = true;
            for (int64_t layer = 0; layer < first_stream; ++layer)
                arithmetic_ok = arithmetic_ok && checked_add(resident_raw, native_per_layer[(size_t) layer]);
            if (!arithmetic_ok) return fatal_start_error("DFlash VRAM preflight overflowed the resident target byte count");

            uint64_t required = 0;
            arithmetic_ok = checked_add(required, pool_bytes) &&
                            checked_add(required, head_bytes) &&
                            checked_add(required, context.dflash->device_bytes()) &&
                            checked_add(required, session_reserve) &&
                            checked_add(required, basalt::models::museglimmer::core::NativeDense::slab_bytes(resident_raw)) &&
                            checked_add(required, basalt::kernels::native_q8_1_bytes(g.n_ff)) &&
                            checked_add(required, kVerifyAndDFlashReserve) &&
                            checked_add(required, dflash_session_bytes);
            if (arithmetic_ok && first_stream < g.n_layers) {
                arithmetic_ok = checked_add(required, dense_stream_slot) &&
                                checked_add(required, dense_stream_scratch);
            }
            if (!arithmetic_ok) return fatal_start_error("DFlash VRAM preflight overflowed the total byte count");
            required_fit = required;
            if (required <= (uint64_t) free_bytes) {
                dense_stream_first = first_stream;
                dense_resident_raw = resident_raw;
                found_fit = true;
                break;
            }
        }
        if (!found_fit) {
            return fatal_start_error(
                "DFlash cannot fit on the active GPU even after streaming target layers 2..51: needs at least " +
                std::to_string(required_fit >> 20) + " MiB, has " + std::to_string(free_bytes >> 20) +
                " MiB free. Reduce --max-context or close other GPU workloads.");
        }

        if (dense_stream_first < g.n_layers) {
            dense_bytes = basalt::models::museglimmer::core::NativeDense::slab_bytes(dense_resident_raw) +
                          basalt::kernels::native_q8_1_bytes(g.n_ff) +
                          dense_stream_slot + dense_stream_scratch;
            basalt::log::info("basalt dflash", "VRAM plan keeps target layers 0-%lld resident and streams layers %lld-%lld "
                              "through a %.1f MiB native projection slot; %.2f GiB of target matrices stay on device",
                              (long long) dense_stream_first - 1, (long long) dense_stream_first,
                              (long long) g.n_layers - 1, (double) dense_stream_slot / 1048576.0,
                              (double) dense_resident_raw / 1073741824.0);
        } else {
            dense_bytes = basalt::models::museglimmer::core::NativeDense::slab_bytes(dense_resident_raw) +
                          basalt::kernels::native_q8_1_bytes(g.n_ff);
            basalt::log::info("basalt dflash", "VRAM plan keeps all %lld target layers resident",
                              (long long) g.n_layers);
        }
        dflash_bytes = context.dflash->device_bytes() + dflash_session_bytes;
        if (!context.dflash->load(*context.reads, err))
            return fatal_start_error("loading the embedded DFlash-2 assistant: " + err);
        if (!context.dflash->create_session(dflash_prompt_rows, err))
            return fatal_start_error("allocating the DFlash sequence state: " + err);
    }
    if (planned) {
        // DFlash shares the target head and does not allocate a second vocabulary projection.
        const bool draft_head = multi_gpu && !o.mtp.empty() && o.spec >= 2;
        rocm0_fixed_bytes = pool_bytes + dense_bytes + head_bytes + (draft_head ? head_bytes : 0) + mtp_bytes +
                            dflash_bytes +
                            basalt::models::museglimmer::core::Verifier::hc8_plan_bytes(
                                [&](const std::string& n) { return index_names.count(n) > 0; }, g);
        model_bytes = rocm0_fixed_bytes + expert_total_bytes;
    } else {
        basalt::log::warn("basalt generate", "the model's size not computed: %s", err.c_str());
    }
    void* arena = nullptr;
    if (const hipError_t ce = hipMalloc(&arena, pool_bytes); ce != hipSuccess) {
        // the arena is the first large allocation and its size does not depend on the context, so what is
        // missing is held by something else: say how much was free
        (void) hipGetLastError();
        size_t free_b = 0, total_b = 0;
        hip_check_log(basalt::core::gpu_mem_info(&free_b, &total_b), "gpu_mem_info");
        basalt::log::error("basalt generate", "hipMalloc(%llu) for the weight arena failed (%s): %llu MiB of %llu "
                             "MiB VRAM free on this GPU. The arena is allocated first, before the KV and expert "
                             "caches: another program (or an engine that is still exiting) holds the rest - "
                             "nvidia-smi / rocm-smi lists them",
                     (unsigned long long) pool_bytes, hipGetErrorString(ce), (unsigned long long) (free_b >> 20),
                     (unsigned long long) (total_b >> 20));
        return 1;
    }
    auto load_t0 = std::chrono::steady_clock::now();
    auto load_s = [&] {
        const auto t = std::chrono::steady_clock::now();
        const double s = std::chrono::duration<double>(t - load_t0).count();
        load_t0 = t;
        return s;
    };
    basalt::core::WeightTable wt;
    if (!wt.load(pack_files, arena, pool_bytes, err, skip.empty() ? nullptr : &skip, true, context.reads)) {
        return fatal_start_error(err);
    }
    // every tensor's shape and engine form against what the kernels read (skipped rows keep their metadata)
    if (!basalt::models::museglimmer::core::check_all(wt, g, err)) {
        return fatal_start_error(o.model + ": " + err);
    }
    basalt::log::info("basalt generate", "%llu MiB of weights from %s laid out in %.1f s (%zu tensors "
                         "skipped: served from the source tensors)",
                 (unsigned long long) (pool_bytes >> 20), o.model.c_str(), load_s(), skip.size());
    if (!hc8_names.empty()) {
        // the matrices held only as 8-bit copies are registered from the model file's table
        for (const std::string& n : hc8_names) {
            const basalt::core::WeightRef* r0 = wt.find(n);
            const void* q = r0 ? basalt::models::museglimmer::core::hc8_table_adopt(n, nullptr, (int) r0->ne1, (int) r0->ne0, *context.reads) : nullptr;
            if (q == nullptr || !wt.rebind(n, q)) {
                basalt::log::error("basalt generate", "hc8: no 8-bit copy of %s", n.c_str());
                return 1;
            }
        }
        for (const auto& kv : wt.all())   // the injections stay bf16 in the arena, with copies beside them
            if (kv.first.ends_with("_inject.weight") && kv.first.find(".hc_") != std::string::npos && kv.second.data &&
                basalt::models::museglimmer::core::hc8_table_adopt(kv.first, (const uint16_t*) kv.second.data, (int) kv.second.ne1,
                                              (int) kv.second.ne0, *context.reads) == nullptr) {
                basalt::log::error("basalt generate", "hc8: no 8-bit copy of %s", kv.first.c_str());
                return 1;
            }
        basalt::log::info("basalt hc8", "%zu hyper-connection matrices held only as 8-bit copies (%.0f MiB of copies) "
                             "in %.1f s",
                     hc8_names.size(), (double) basalt::models::museglimmer::kernels::hc8_bytes() / 1048576.0, load_s());
    }

    basalt::models::museglimmer::core::NativeDense native_dense;
    basalt::models::museglimmer::core::NativeDenseStream dense_stream;
    {
        const int64_t resident_hi = dflash_requested ? dense_stream_first : -1;
        basalt::models::museglimmer::core::NativeDense::set_layer_range(-1, -1);
        if (!native_dense.load(o.native_shards, wt, err, true, 0, resident_hi, nullptr, 0, context.reads)) {
            basalt::log::error("basalt generate", "native dense projections: %s", err.c_str());
            return 1;
        }
        basalt::log::info("basalt generate", "%zu resident native projection matrices, %.2f MiB of weights, in %.1f s",
                     native_dense.tensor_count(), (double) native_dense.weight_bytes() / (1024.0 * 1024.0), load_s());
    }
    if (dflash_requested && dense_stream_first < g.n_layers &&
        !dense_stream.load(o.native_shards, wt, dense_stream_first, g.n_layers, err)) {
        return fatal_start_error("preparing streamed target layers: " + err);
    }

    // The fused hyper-connection read needs the layout where R lags by one pending write; the per-stage measurement
    // needs the unfused layout of R.
    basalt::models::museglimmer::core::layer_set_fused_gr(!o.gpu_stages && !o.stage_timing);
    // The vision path: every rope kernel reads a cell's (t, h, w) from this table (basalt/kernels/mrope.hpp).  It is
    // the identity until an image request, and it is set here, before any HIP graph captures a rope kernel.
    int32_t* d_mrope = nullptr;
    std::vector<int32_t> mrope_host;
    if (o.vision) {
        const int64_t cells = o.max_context + 64;
        mrope_host.resize((size_t) cells * 3);
        for (int64_t c = 0; c < cells; ++c)
            mrope_host[(size_t) c * 3] = mrope_host[(size_t) c * 3 + 1] = mrope_host[(size_t) c * 3 + 2] = (int32_t) c;
        if (hipMalloc(&d_mrope, mrope_host.size() * sizeof(int32_t)) != hipSuccess ||
            basalt::core::device_copy(d_mrope, mrope_host.data(), mrope_host.size() * sizeof(int32_t), hipMemcpyHostToDevice) !=
                hipSuccess) {
            basalt::log::error("basalt generate", "cannot allocate the image position table");
            return 1;
        }
        basalt::models::museglimmer::kernels::mrope_table_set(d_mrope);
    }
    // before session_init: every graph captured from here on has the vector's kernels where it applies
    std::string cvec_summary = "0";
    if (!o.cvec_files.empty()) {
        std::string ce;
        if (!cli::load_control_vectors(o, g, cvec_summary, ce)) {
            basalt::log::error("basalt generate", "control vector: %s", ce.c_str());
            return 2;
        }
    }
    if (o.max_context < (int64_t) o.tokens.size() + o.max_new) {
        basalt::log::error("basalt generate", "--max-context %lld cannot hold %zu prompt + %lld new tokens",
                     (long long) o.max_context, o.tokens.size(), (long long) o.max_new);
        return 2;
    }

    basalt::models::museglimmer::core::SessionState ss;
    ss.dense_stream = &dense_stream;
    ss.dflash_session = dflash_requested ? context.dflash->session() : nullptr;
    ss.dflash_model = dflash_requested ? context.dflash : nullptr;
    context.dense_stream = &dense_stream;
    void* sbuf = nullptr;   // allocated after the layer-split search, sized to GPU0's own layer range (the carve)
    // The engine runs its captured graphs and kernels on its own stream, not the legacy default stream: every
    // session call - `session_capture`, `session_replay`, `session_token` and `session_loop` - is handed that stream,
    // because a launch through stream 0 carries a large fixed per-launch cost.
    hipStream_t main_stream = nullptr;
    if (hipStreamCreateWithFlags(&main_stream, hipStreamNonBlocking) != hipSuccess) {
        basalt::log::error("basalt generate", "cannot create the main stream");
        return 1;
    }
    void* const main_cs = (void*) main_stream;

    basalt::models::museglimmer::core::Doorbell db;
    if (basalt::models::museglimmer::core::doorbell_init(g, K, db) == 0) {
        basalt::log::error("basalt generate", "doorbell_init failed");
        return 1;
    }
    ss.db = &db;


    context.model_bytes = &model_bytes;
    context.expert_total_bytes = &expert_total_bytes;
    context.rocm0_fixed_bytes = &rocm0_fixed_bytes;
    context.arena = &arena;
    context.wt = &wt;
    context.native_dense = &native_dense;
    context.d_mrope = &d_mrope;
    context.mrope_host = &mrope_host;
    context.cvec_summary = &cvec_summary;
    context.ss = &ss;
    context.sbuf = &sbuf;
    context.main_stream = &main_stream;
    context.main_cs = &main_cs;
    context.db = &db;
    return vision(context);
}

}
