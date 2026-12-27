#include "basalt/models/museglimmer/shared_compat.hpp"
#include "basalt/models/museglimmer/shared_names.hpp"
#include "context.hpp"

namespace basalt::models::museglimmer::generate {

namespace {

// Muse Glimmer (dense, `g.hc == 0`): one token at a time through the dense layer.  There is no expert cache, no
// drafted window and no token graph, so the prompt's conditioning positions and the generated tokens take the same
// path: the embedding row (the weightless norm), the 52 dense layers and the head.
int dense_decode(Context& context) {
    auto& o = *context.o;
    auto& err = *context.err;
    auto& g = *context.g;
    auto& wt = *context.wt;
    auto& ss = *context.ss;
    auto& main_cs = *context.main_cs;
    auto& n_vocab = *context.n_vocab;
    auto& d_logits = *context.d_logits;
    auto& sp = *context.sp;
    auto& produced = *context.produced;
    auto& total_ms = *context.total_ms;
    auto& prefill_ms = *context.prefill_ms;
    auto& t_start = *context.t_start;
    auto& ttft_ms = *context.ttft_ms;
    auto& n_prompt = *context.n_prompt;
    auto& ms_embed = *context.ms_embed;
    auto& ms_layers = *context.ms_layers;
    auto& ms_head = *context.ms_head;
    auto& ms_readback = *context.ms_readback;
    auto& ms_sample = *context.ms_sample;
    auto& phase_tokens = *context.phase_tokens;

    using Clock = std::chrono::steady_clock;
    const int64_t nv = n_vocab;
    int* d_next = nullptr;
    if (hipMalloc((void**) &d_next, sizeof(int)) != hipSuccess) {
        basalt::log::error("basalt generate", "the sampler output buffer failed");
        return 1;
    }
    // the batched prompt path leaves the session at `spec_pos` with `tok` the token there; otherwise the whole prompt
    // runs through this loop
    int64_t p = *context.spec_pos >= 0 ? *context.spec_pos : 0;
    int64_t x = *context.tok;
    bool have_ttft = false;
    const Clock::time_point t_begin = Clock::now();
    auto& native_head = *context.native_head;
    auto sync = [&]() -> bool {
        if (hipStreamSynchronize((hipStream_t) main_cs) != hipSuccess) { err = "the token stream failed"; return false; }
        return true;
    };
    auto step = [&](int64_t tok, int64_t pos) -> bool {
        const auto t0 = Clock::now();
        basalt::models::museglimmer::core::stage_token(g, pos, 0, ss);
        if (!basalt::models::museglimmer::core::embed_row(wt, g, tok, ss.block.res, main_cs, err)) return false;
        const auto t1 = Clock::now();
        for (int64_t l = 0; l < g.n_layers; ++l) {
            basalt::models::museglimmer::core::QsaState& qst =
                ss.qsa_states[basalt::models::museglimmer::core::attn_state_index(g, l)];
            if (!basalt::models::museglimmer::core::block_layer_pre(wt, g, l, pos, 0, ss.gdn, qst, ss.qsa_bufs, ss.moe,
                                                                   ss.k, ss.block, main_cs, err, nullptr, nullptr, 0, 0))
                return false;
        }
        if (o.stats && !sync()) return false;   // the phases are measured against the GPU, not the launch
        const auto t2 = Clock::now();
        if (native_head.loaded()) {
            if (!basalt::models::museglimmer::core::lm_head_mix(wt, g, ss.block, main_cs, err) ||
                !native_head.run(ss.block.mixed, d_logits, main_cs, err))
                return false;
        } else if (!basalt::models::museglimmer::core::lm_head(wt, g, ss.block, d_logits, main_cs, err)) {
            return false;
        }
        if (o.stats && !sync()) return false;
        const auto t3 = Clock::now();
        basalt::kernels::sample_tokens(d_logits, 1, (int) nv, nullptr, 0, sp, d_next, main_cs);
        int32_t picked = -1;
        if (hipMemcpyAsync(&picked, d_next, sizeof(int32_t), hipMemcpyDeviceToHost, (hipStream_t) main_cs) != hipSuccess ||
            hipStreamSynchronize((hipStream_t) main_cs) != hipSuccess) {
            err = "the sampled token readback failed";
            return false;
        }
        const auto t4 = Clock::now();
        ms_embed += std::chrono::duration<double, std::milli>(t1 - t0).count();
        ms_layers += std::chrono::duration<double, std::milli>(t2 - t1).count();
        ms_head += std::chrono::duration<double, std::milli>(t3 - t2).count();
        ms_sample += std::chrono::duration<double, std::milli>(t4 - t3).count();
        ++phase_tokens;
        x = picked;
        return true;
    };
    // the prompt's conditioning positions: the state only, no head and no sample
    while (p < n_prompt - 1) {
        if (!step(x, p)) return fatal_start_error(err);
        x = o.tokens[(size_t) (p + 1)];
        ++p;
    }
    // the batched path's own time is already in prefill_ms; this adds what the token loop read of the prompt
    prefill_ms += std::chrono::duration<double, std::milli>(Clock::now() - t_begin).count();
    while ((int64_t) produced.size() < o.max_new) {
        if (!step(x, p)) return fatal_start_error(err);
        if (!have_ttft) {
            have_ttft = true;
            ttft_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_begin).count();
        }
        produced.push_back(x);
        if (o.stop_eos && std::find(o.eos_ids.begin(), o.eos_ids.end(), x) != o.eos_ids.end()) break;
        ++p;
    }
    total_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_begin).count();
    (void) hipFree(d_next);
    const double decode_ms = cli::print_generation(o, produced, n_prompt, total_ms, prefill_ms, ttft_ms);
    if (o.stats && phase_tokens > 0) {
        const double pt = (double) phase_tokens;
        std::printf("%-24s %.3f ms/token over %lld layers (%.0f positions)\n", "  dense token", ms_layers / pt,
                    (long long) g.n_layers, pt);
        std::printf("%-24s embed %.3f  LAYERS %.3f  head %.3f  sample %.3f  (sum %.3f of %.3f ms)\n",
                    "  token host phases", ms_embed / pt, ms_layers / pt, ms_head / pt, ms_sample / pt,
                    (ms_embed + ms_layers + ms_head + ms_sample) / pt, decode_ms);
    }
    if (const int rc = basalt::models::museglimmer::measure::write_host_dumps({&o, &g, &ss}, err); rc != 0) return rc;
    return 0;
}

}  // namespace

int decode(Context& context) {
    auto& o = *context.o;
    auto& err = *context.err;
    auto& g = *context.g;
    auto& arena = *context.arena;
    auto& wt = *context.wt;
    auto& ss = *context.ss;
    auto& sbuf = *context.sbuf;
    auto& db = *context.db;
    auto& ple_table = *context.ple_table;
    auto& d_parts = *context.d_parts;
    auto& mtp = *context.mtp;
    auto& n_vocab = *context.n_vocab;
    auto& native_head = *context.native_head;
    auto& d_logits = *context.d_logits;
    auto& src = *context.src;
    auto& srcp = *context.srcp;
    auto& xcache = *context.xcache;
    auto& drive = *context.drive;
    auto& routing = *context.routing;
    auto& gr = *context.gr;
    auto& d_emb = *context.d_emb;
    auto& d_next = *context.d_next;
    auto& sp = *context.sp;
    auto& produced = *context.produced;
    auto& total_ms = *context.total_ms;
    auto& prefill_ms = *context.prefill_ms;
    auto& t_start = *context.t_start;
    auto& ttft_ms = *context.ttft_ms;
    auto& n_prompt = *context.n_prompt;
    auto& tok = *context.tok;
    auto& tgraph = *context.tgraph;
    auto& host_res = *context.host_res;
    auto& res_put = context.res_put;
    auto& d_res = *context.d_res;
    auto& thits = *context.thits;
    auto& ms_ple = *context.ms_ple;
    auto& ms_embed = *context.ms_embed;
    auto& ms_layers = *context.ms_layers;
    auto& ms_head = *context.ms_head;
    auto& ms_readback = *context.ms_readback;
    auto& ms_sample = *context.ms_sample;
    auto& phase_tokens = *context.phase_tokens;
    auto& pool = *context.pool;
    auto& spec_pos = *context.spec_pos;

    if (g.hc == 0) return dense_decode(context);   // Muse Glimmer: dense, no drafted window

    // ================================ SPECULATIVE DECODING ================================
    //
    // Each round verifies [the last emitted token, drafts...] in one window; the window's argmax after token t is
    // exactly what greedy decode would emit there, so the first draft that differs ends the round and the round emits
    // (accepted drafts + 1) tokens.  `commit` keeps the state of the tokens that were emitted.
    const bool ended = o.stop_eos && !produced.empty() &&
                       std::find(o.eos_ids.begin(), o.eos_ids.end(), (int64_t) produced.back()) != o.eos_ids.end();
    if (spec_pos >= 0 && (int64_t) produced.size() < o.max_new && !ended) {
        std::vector<int64_t> oracle;
        if (const auto code = cli::load_spec_oracle(o.spec_oracle, oracle)) return *code;
        if (thits.d_res == nullptr) {
            basalt::log::error("basalt generate", "--spec needs the device residency table (an expert profile, "
                                 "--expert-cache and the token graph)");
            return 2;
        }
        basalt::models::museglimmer::core::Verifier ver;
        basalt::models::museglimmer::core::VerifyHits vh;
        vh.d_res = thits.d_res;
        vh.h_res = host_res.empty() ? nullptr : host_res.data();
        vh.cache_base = thits.cache_base;
        vh.blob = thits.blob;
        vh.slot_off = xcache.slot_offsets();   // the device plan's pointers
        vh.n_slots = xcache.slots();
        ver.set_cpu_warm(drive.d.pool, drive.d.src);
        ver.set_route_tail_skip(o.route.tail_skip);
        ver.set_route_prior(o.route.prior);
        if (!ver.init(wt, g, ss, vh, native_head.loaded() ? &native_head : nullptr, o.spec, err)) {
            return fatal_start_error(err);
        }
        const bool use_mtp = !o.mtp.empty();
        if (use_mtp && !mtp.bind(wt, &native_head, ver.final_R_all(), err)) {
            return fatal_start_error(err);
        }
        ver.set_sampling(sp);   // the CLI's own sampling; no penalties here
        if (use_mtp) mtp.begin_request(o.tokens.data(), (int64_t) o.tokens.size());
        drive.d.plan = ver.plan_sink();
        drive.d.pcie_num = (int) (o.pcie_frac * 256.0 + 0.5);
        if (drive.d.pcie_num < 0) drive.d.pcie_num = 0;
        if (drive.d.pcie_num > 256) drive.d.pcie_num = 256;
        const int64_t pcie0 = drive.d.pcie_experts;
        // CS-T: the file tier since the decode began (the prompt path's copies are before this)
        const int64_t files0 = src.file_reads(), ram0 = src.ram_reads();
        const uint64_t fall0 = src.file_read_bytes();
        if (o.adapt_every > 0 && o.adapt_swaps > 0) drive.d.usage.assign((size_t) (g.n_layers * g.n_expert), 0.0f);
        int64_t swaps_total = 0;
        double ms_adapt = 0;
        hipStream_t adapt_stream = nullptr;
        if (!drive.d.usage.empty() && hipStreamCreateWithFlags(&adapt_stream, hipStreamNonBlocking) != hipSuccess) {
            basalt::log::error("basalt generate", "cannot create the refill stream");
            return 1;
        }
        // swaps in flight - (residency index, slot) admitted when adapt_ev has completed
        std::vector<std::pair<int32_t, int32_t>> pending;
        hipEvent_t adapt_ev = nullptr;
        (void) hipEventCreateWithFlags(&adapt_ev, hipEventDisableTiming);
        int64_t adapt_rounds = 0;   // counted here: `rounds` is declared below the adapt lambda
        auto apply_pending = [&](bool wait) {
            if (pending.empty()) return;
            if (wait) (void) hipEventSynchronize(adapt_ev);
            else if (hipEventQuery(adapt_ev) != hipSuccess) {
                return;
            }
            src.commit_exchanges();   // the resident RAM mode: the evicted experts take their places in RAM
            for (const auto& [i, slot] : pending) {
                host_res[(size_t) i] = slot;
                srcp->release((int64_t) i / g.n_expert, (int64_t) i % g.n_expert);   // in VRAM now: RAM not needed
            }
            pending.clear();
            if (d_res != nullptr)
                (void) res_put(d_res);
        };
        // The VRAM tier follows the conversation.  Candidates are missing experts routed at least twice (decayed); each
        // is paired with its layer's least-routed resident expert and swapped when it was routed clearly more often.
        // Copies run between rounds, when the GPU is idle.
        auto adapt = [&]() -> bool {
            const Clock::time_point ta = Clock::now();
            ++adapt_rounds;
            if (!pending.empty()) {
                return true;   // the previous swaps are still in flight
            }
            struct Swap { float gain; int32_t layer, in, out; };
            std::vector<Swap> swaps;
            std::vector<std::pair<float, int32_t>> cand, vict;
            for (int64_t l = 0; l < g.n_layers; ++l) {
                cand.clear();
                vict.clear();
                const float* u = drive.d.usage.data() + l * g.n_expert;
                const int32_t* r = host_res.data() + l * g.n_expert;
                for (int32_t e = 0; e < (int32_t) g.n_expert; ++e) {
                    if (r[e] < 0) { if (u[e] >= 2.0f) cand.emplace_back(u[e], e); }
                    else vict.emplace_back(u[e], e);
                }
                if (cand.empty() || vict.empty()) continue;
                std::sort(cand.begin(), cand.end(), [](auto& a, auto& b) { return a.first > b.first; });
                const size_t nc = std::min(cand.size(), vict.size());
                std::partial_sort(vict.begin(), vict.begin() + (ptrdiff_t) nc, vict.end(),
                                  [](auto& a, auto& b) { return a.first < b.first; });
                for (size_t i = 0; i < nc; ++i) {
                    if (cand[i].first < vict[i].first + 1.5f) break;
                    swaps.push_back({cand[i].first - vict[i].first, (int32_t) l, cand[i].second, vict[i].second});
                }
            }
            std::sort(swaps.begin(), swaps.end(), [](const Swap& a, const Swap& b) { return a.gain > b.gain; });
            if ((int) swaps.size() > o.adapt_swaps) swaps.resize((size_t) o.adapt_swaps);
            const auto copy_back = [&](int32_t layer, int32_t slot, uint8_t* dst) -> bool {
                return hipMemcpyAsync(dst, xcache.device_slot(slot),
                                       (size_t) basalt::kernels::cpu::expert_layout().blob_bytes(layer),
                                       hipMemcpyDeviceToHost, adapt_stream) == hipSuccess;
            };
            if (!resident_stage_swaps(src, host_res, g.n_expert, swaps, copy_back,
                                      [&]() { return hipStreamSynchronize(adapt_stream) == hipSuccess; })) {
                basalt::log::error("basalt generate", "an adaptive refill failed (copying evicted experts back)");
                return false;
            }
            for (const Swap& s : swaps) {
                const size_t in = (size_t) s.layer * g.n_expert + s.in, out = (size_t) s.layer * g.n_expert + s.out;
                const int32_t slot = host_res[out];
                const uint8_t* b = srcp->blob(s.layer, s.in);
                // asynchronous: the copies run while the MTP drafts; the next window waits for them
                if (slot < 0 || b == nullptr ||
                    hipMemcpyAsync(xcache.device_slot(slot), b, (size_t) basalt::kernels::cpu::expert_layout().blob_bytes(s.layer),
                                    hipMemcpyHostToDevice, adapt_stream) != hipSuccess) {
                    basalt::log::error("basalt generate", "an adaptive refill failed");
                    return false;
                }
                host_res[out] = basalt::core::kNotResident;   // evicted now: the CPU computes it meanwhile
                srcp->prefetch(s.layer, s.out);   // a file-backed arena released its pages: read them back ahead
                pending.emplace_back((int32_t) in, slot);      // resident once the copy has landed
            }
            if (!swaps.empty()) (void) hipEventRecord(adapt_ev, adapt_stream);
            for (float& v : drive.d.usage) v *= o.adapt_decay;
            swaps_total += (int64_t) swaps.size();
            ms_adapt += std::chrono::duration<double, std::milli>(Clock::now() - ta).count();
            return true;
        };
        int64_t p = spec_pos;
        int32_t x = (int32_t) tok;
        std::vector<int32_t> drafts((size_t) o.spec, 0);
        std::vector<float> dprob((size_t) o.spec, 1.0f);
        basalt::core::DraftCumAdapt cum_adapt;
        std::vector<int64_t> window_hist((size_t) o.spec + 1, 0);
        // the first window is the last prompt token alone (it produces the first generated token and the MTP's
        // first cell)
        bool first_window = true;
        std::vector<int32_t> window((size_t) o.spec), outv((size_t) o.spec);
        std::vector<int64_t> accepted_hist((size_t) o.spec, 0);
        int64_t rounds = 0, drafts_total = 0, drafts_ok = 0, corrupt_counter = 0;
        const int S_mtp = o.mtp_max_t > 0 ? std::min(o.mtp_max_t, o.spec) : o.spec;
        if (use_mtp && S_mtp < o.spec) mtp.set_max_drafts(S_mtp - 1);
        if (use_mtp && !mtp.prewarm(err)) {
            basalt::log::error("basalt", "mtp: capturing the draft graphs failed: %s", err.c_str());
            return 1;
        }
        basalt::spec::SuffixDrafter sfx(std::max(1, o.suffix_draft), 64, (size_t) o.max_context + 4096);
        basalt::spec::DraftPolicy policy(o.spec, 0.03, false);   // MTP or lookup window (see draft_policy.hpp)
        std::vector<int32_t> sbuf((size_t) o.spec, 0);
        int64_t sfx_windows = 0, sfx_drafts = 0, sfx_ok = 0;
        if (o.suffix_draft > 0) {
            for (int64_t t : o.tokens) sfx.append((int32_t) t);
            for (int64_t t : produced) sfx.append((int32_t) t);
        }
        const double pool_ms0 = drive.cpu_ms;
        const int64_t misses0 = drive.d.multi_misses, entries0 = drive.d.multi_entries;
        while ((int64_t) produced.size() < o.max_new) {
            const Clock::time_point t0 = Clock::now();
            int T = S_mtp;
            if (use_mtp) {
                T = 1;
                while (T < S_mtp && basalt::core::draft_keep(dprob.data(), T - 1, cum_adapt.th())) ++T;
            }
            if (first_window) T = 1;
            bool from_sfx = false;
            int sfx_match = 0;
            if (o.suffix_draft > 0 && !first_window) {
                const int k = sfx.propose(o.spec - 1, sbuf.data());
                sfx_match = sfx.last_match();
                if (k > 0 && (!use_mtp || sbuf[0] == drafts[0])) {
                    const basalt::spec::DraftPolicy::Pick pk = policy.choose(T, k, sfx_match);
                    if (pk.lookup) { T = pk.t; from_sfx = true; }
                }
            }
            const bool timed_round = !first_window;
            ++window_hist[(size_t) T];
            if (p + T > o.max_context) {
                basalt::log::error("basalt generate", "ran out of context at position %lld", (long long) p);
                return 2;
            }
            window[0] = x;
            for (int i = 1; i < T; ++i) {
                const size_t at = produced.size() - 1 + (size_t) i;
                int32_t d = from_sfx ? sbuf[(size_t) i - 1] : use_mtp ? drafts[(size_t) i - 1]
                                                    : at < oracle.size() ? (int32_t) oracle[at] : 0;
                if (o.spec_corrupt > 0 && (++corrupt_counter % o.spec_corrupt) == 0) d = (d + 1) % (int32_t) n_vocab;
                window[(size_t) i] = d;
            }
            drive.d.layers = 0;
            drive.d.experts = 0;
            drive.d.failed = false;
            // the previous adapt round's copies land first: with a non-blocking query, whether a swapped-in expert ran
            // on the GPU or the CPU (they round differently) would depend on the copy's timing
            apply_pending(true);
            if (!ver.run(T, window.data(), p, &drive_pool_multi, &drive, outv.data(), err)) {
                return fatal_start_error(err);
            }
            if (drive.d.failed) {
                basalt::log::error("basalt generate", "the expert pool failed at layer %lld expert %lld: %s",
                             (long long) drive.d.fail_layer, (long long) drive.d.fail_expert,
                             drive.d.fail ? drive.d.fail : "(no message)");
                return 1;
            }
            int a = 0;
            while (a < T - 1 && window[(size_t) a + 1] == outv[(size_t) a]) ++a;
            if (first_window) {
                first_window = false;
                ttft_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_start).count();
            }
            // the adaptive tier's host work (ranking, copy submission) runs on its own thread while the GPU commits and
            // drafts; it touches only the residency tables, which nothing reads until the next window
            std::thread adapt_thr;
            bool adapt_ok = true;
            if (!drive.d.usage.empty() && ((rounds + 1) % o.adapt_every) == 0)
                adapt_thr = std::thread([&] { adapt_ok = adapt(); });
            if (!ver.commit(a + 1, err)) {
                if (adapt_thr.joinable()) adapt_thr.join();
                return fatal_start_error(err);
            }
            ++rounds;
            drafts_total += T - 1;
            drafts_ok += a;
            ++accepted_hist[(size_t) a];
            if (from_sfx) { ++sfx_windows; sfx_drafts += T - 1; sfx_ok += a; }
            bool eos = false;
            for (int i = 0; i <= a && (int64_t) produced.size() < o.max_new && !eos; ++i) {
                produced.push_back(outv[(size_t) i]);
                if (o.suffix_draft > 0) sfx.append(outv[(size_t) i]);
                eos = o.stop_eos && std::find(o.eos_ids.begin(), o.eos_ids.end(), (int64_t) outv[(size_t) i]) != o.eos_ids.end();
            }
            if (eos) {
                if (adapt_thr.joinable()) adapt_thr.join();
                total_ms += std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
                break;
            }
            if (use_mtp && !from_sfx) cum_adapt.observe(dprob.data(), T - 1, a);
            if (use_mtp) mtp.set_cum_th(cum_adapt.th());
            const bool drafted = !use_mtp || (int64_t) produced.size() >= o.max_new ||
                                 mtp.draft(T, outv.data(), p, a, drafts.data(), err, dprob.data());
            if (adapt_thr.joinable()) adapt_thr.join();
            if (!adapt_ok) return 1;
            if (!drafted) {
                return fatal_start_error(err);
            }
            x = outv[(size_t) a];
            p += a + 1;
            const double round_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
            total_ms += round_ms;
            if (timed_round) policy.observe(from_sfx, T, a, sfx_match, round_ms);
            if (rounds % 64 == 0)
                basalt::log::info("basalt generate", "position %lld, %lld tokens, %lld rounds", (long long) p,
                             (long long) produced.size(), (long long) rounds);
        }
        // the last commit (set_commit_async) before anything reads the session again
        if (!ver.wait_commit(err)) {
            return fatal_start_error(err);
        }
        cli::print_speculation({
            .o = o, .g = g, .drive = drive,
            .pool = pool, .src = src, .srcp = srcp,
            .ver = ver, .mtp = mtp, .rounds = rounds,
            .drafts_ok = drafts_ok, .drafts_total = drafts_total, .window_hist = window_hist,
            .accepted_hist = accepted_hist, .sfx_windows = sfx_windows, .sfx_ok = sfx_ok,
            .sfx_drafts = sfx_drafts, .misses0 = misses0, .entries0 = entries0,
            .swaps_total = swaps_total, .ram0 = ram0, .files0 = files0,
            .pcie0 = pcie0, .fall0 = fall0, .pool_ms0 = pool_ms0,
            .ms_adapt = ms_adapt, .use_mtp = use_mtp
        });
    }

    if (routing != nullptr) {
        std::fclose(routing);
        drive.routing = nullptr;
        cli::print_routing_dump(o.dump_routing, drive.calls);
    }
    if (o.stage_timing) basalt::models::museglimmer::core::stage_timing_report(g.n_layers);

    const double decode_ms = cli::print_generation(o, produced, n_prompt, total_ms, prefill_ms, ttft_ms);
    if (const int rc = basalt::models::museglimmer::measure::write_host_dumps({&o, &g, &ss}, err); rc != 0) return rc;

    cli::print_stats({
        .o = o, .g = g, .drive = drive,
        .pool = pool, .ple_table = ple_table, .srcp = srcp,
        .xcache = xcache, .tgraph = tgraph,
        .gr = gr, .decode_ms = decode_ms, .phase_tokens = phase_tokens,
        .ms_ple = ms_ple, .ms_embed = ms_embed, .ms_layers = ms_layers,
        .ms_head = ms_head, .ms_readback = ms_readback, .ms_sample = ms_sample
    });

    basalt::models::museglimmer::core::session_graphs_free(gr);
    basalt::models::museglimmer::core::doorbell_free(db);
    (void) hipFree(d_next);
    (void) hipFree(d_logits);
    (void) hipFree(d_emb);
    (void) hipFree(d_parts);
    (void) hipFree(sbuf);
    (void) hipFree(arena);
    return 0;
}

}
