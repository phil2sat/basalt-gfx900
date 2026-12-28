// src/models/museglimmer/serve/vision.cpp - vision operations for the persistent engine.
#include "basalt/models/museglimmer/shared_compat.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/models/museglimmer/shared_names.hpp"
#include "mgm_state.hpp"
#include "basalt/vision/video.hpp"

#include <future>
#include <cstring>
#include <utility>

#include <chrono>
#include <hip/hip_runtime.h>

namespace basalt::models::museglimmer::serve {

// ---- ENC <image> <out> [<image> <out> ...] and ENCV <video> <out> [k=v ...] (--vision), between requests and
// between batch windows. Dense Muse Glimmer has no expert cache: the encoder borrows the NativeDense projection
// slab in place, uploads its pinned vision weights, encodes the media, then restores every original GGUF projection
// to the same device address before the next inference graph can read it. One reply line per image,
// `ENC OK <n> <nx> <ny> <ms>`; for a video one line, `ENC OK <groups> <nx> <ny> <ms> <time,time,...>`, and its file
// holds one record per group; or a single `ENC ERR <message>`.
void QfnRuntime::enc_command(const std::string& cmd) {
    auto reply_err = [&](const std::string& m, bool logged = false) {
        if (!logged) basalt::log::warn("basalt serve", "image encoder: refused: %s", m.c_str());
        std::printf("ENC ERR %s\n", m.c_str());
        std::fflush(stdout);
    };
    if (!o.vision_in_engine) { reply_err("this engine was started without --vision"); return; }
    const bool video = cmd.rfind("ENCV ", 0) == 0;
    if (multi_gpu || !stages.empty()) {
        reply_err("dynamic Muse Glimmer vision currently requires the model and its native dense slab on one GPU");
        return;
    }
    if (!native_dense.borrowable()) {
        reply_err("the native dense projections do not have a contiguous, restorable device slab");
        return;
    }
    std::vector<std::string> words;
    if (!video) {
        size_t pos = 3;
        for (;;) {
            pos = cmd.find_first_not_of(' ', pos);
            if (pos == std::string::npos) break;
            const size_t end = cmd.find(' ', pos);
            words.push_back(cmd.substr(pos, end == std::string::npos ? std::string::npos : end - pos));
            if (end == std::string::npos) break;
            pos = end;
        }
    }
    if (!video && (words.empty() || words.size() % 2 != 0)) { reply_err("expected: ENC <image> <output> [<image> <output> ...]"); return; }
    const auto t0 = Clock::now();
    // a picture is one group of 768-wide rows; a video is `groups` groups of 1536-wide rows, `times` their times
    struct Job {
        std::string out;
        basalt::vision::Size sz;
        std::vector<float> patches;
        std::vector<uint8_t> video_frames;
        int frame_count = 0;
        int groups = 1;
        std::string times;
    };
    std::vector<Job> jobs;
    const basalt::vision::Geometry geo = vis_enc.geometry();
    const bool muse = vis_enc.is_muse_glimmer();
    int max_patches = 0;
    if (video) {
        std::string vpath, opath, verr;
        basalt::vision::VideoOptions vo;
        if (muse) {
            vo.max_frames = 600;
            vo.max_tokens = 76800;
            vo.group_tokens = 256;
            vo.alignment = 56;
            vo.pixels_per_token = 6272;
            vo.max_held_pixels = 512ll << 20;
            vo.lanczos = true;
        } else {
            vo.group_tokens = geo.max_tokens;
        }
        basalt::vision::Video v;
        if (!basalt::vision::parse_encv(cmd, vpath, opath, vo, verr)) { reply_err(verr); return; }

        // Decode frames on a worker thread while active batch slots keep running their windows.
        bool windows_ok = true;
        std::future<bool> dec = std::async(std::launch::async, [&] {
            return basalt::vision::read_video(vpath, vo, v, verr);
        });
        while (dec.wait_for(std::chrono::seconds(0)) != std::future_status::ready) {
            if (batch_on() && windows_ok) windows_ok = next_batch_window();
            else dec.wait();
        }
        if (!dec.get()) { reply_err(verr); return; }
        if (!windows_ok) { reply_err("a batch window failed while the video was decoded"); return; }
        Job j;
        j.out = opath;
        j.sz = v.canvas;
        j.groups = v.groups();
        j.times = basalt::vision::times_text(basalt::vision::group_times(v.indices, v.fps));
        if (muse) {
            j.frame_count = (int) v.indices.size();
            j.video_frames = std::move(v.frames);
        } else {
            basalt::vision::patchify_video(v.frames, (int) v.indices.size(), v.canvas, geo, j.patches);
        }
        max_patches = j.sz.w / geo.patch * (j.sz.h / geo.patch);
        jobs.push_back(std::move(j));
    }
    for (size_t i = 0; i < words.size(); i += 2) {
        std::ifstream f(words[i], std::ios::binary);
        const std::vector<uint8_t> bytes((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
        const bool read_ok = static_cast<bool>(f);
        f.close();   // the server removes the input once it has the reply
        basalt::vision::Image img;
        std::string ierr;
        if (!read_ok || bytes.empty() || !basalt::vision::decode_image(bytes.data(), bytes.size(), img, ierr)) {
            reply_err("cannot read the image " + words[i]);
            return;
        }
        Job j;
        j.out = words[i + 1];
        j.sz = basalt::vision::fit_size(img.w, img.h, geo);
        const auto canvas = basalt::vision::to_canvas(img, j.sz, geo.lanczos);
        if (muse) {
            basalt::vision::patchify_muse(canvas, geo, j.patches);
        } else {
            std::vector<float> planar;
            basalt::vision::normalize_planar(canvas, planar);
            basalt::vision::patchify(planar, j.sz, geo, j.patches);
        }
        max_patches = std::max(max_patches, j.sz.w / geo.patch * (j.sz.h / geo.patch));
        jobs.push_back(std::move(j));
    }
    const int pool_divisor = muse && video ? geo.video_pool_factor * geo.video_pool_factor : 1;
    const int tokens = std::max(max_patches / (4 * pool_divisor), geo.min_tokens);
    const auto t_dec = Clock::now();

    // Drain every operation that can read or mutate the native projections before lending their slab.
    std::string e;
    if (ba_job) { ba_thr.join(); ba_job = false; }
    if (!ver.wait_commit(e)) { reply_err(e); return; }
    apply_pending(true);
    if (!xq_drain()) { reply_err("an adaptive swap failed"); return; }
    const hipError_t sync_status = hipDeviceSynchronize();
    if (sync_status != hipSuccess) {
        reply_err(std::string("device: ") + hipGetErrorString(sync_status));
        return;
    }

    const size_t required = vis_enc.arena_bytes(tokens);
    const uint64_t available = native_dense.borrow_capacity();
    if (required == 0 || required > available) {
        reply_err("the image needs " + std::to_string((unsigned long long) (required >> 20)) +
                  " MiB of temporary device memory, but the restorable dense slab has " +
                  std::to_string((unsigned long long) (available >> 20)) + " MiB");
        return;
    }

    const auto t_lend = Clock::now();
    std::string eerr;
    bool attached = vis_enc.attach(native_dense.borrow_base(), (size_t) available, tokens, eerr);
    if (!attached && eerr.empty()) eerr = "the encoder could not borrow the native dense slab";
    const auto t_up = Clock::now();

    std::vector<std::string> done;
    int groups = 0;
    for (size_t i = 0; attached && i < jobs.size(); ++i) {
        const Job& j = jobs[i];
        const auto ti = Clock::now();
        const basalt::vision::Size grid = vis_enc.output_grid(j.sz, video);
        const int nx = grid.w, ny = grid.h, n = nx * ny, n_embd = vis_enc.output_dim();
        std::FILE* fo = std::fopen(j.out.c_str(), "wb");
        if (!fo) { attached = false; eerr = "cannot write " + j.out; break; }
        const size_t per = j.groups > 1 && !j.patches.empty()
            ? j.patches.size() / (size_t) j.groups : 0;
        const size_t frame_bytes = (size_t) j.sz.w * j.sz.h * 3;
        for (int gi = 0; attached && gi < j.groups; ++gi) {
            std::vector<float> out, part;
            if (muse && video) {
                part.resize(0);
                std::vector<uint8_t> pair(frame_bytes * 2);
                const int first = std::min(2 * gi, j.frame_count - 1);
                const int second = std::min(2 * gi + 1, j.frame_count - 1);
                std::memcpy(pair.data(), j.video_frames.data() + (size_t) first * frame_bytes, frame_bytes);
                std::memcpy(pair.data() + frame_bytes,
                            j.video_frames.data() + (size_t) second * frame_bytes, frame_bytes);
                basalt::vision::patchify_muse_video(pair, 2, j.sz, geo, part);
            } else if (j.groups > 1) {
                part.assign(j.patches.begin() + (ptrdiff_t) (gi * per),
                            j.patches.begin() + (ptrdiff_t) ((gi + 1) * per));
            }
            const std::vector<float>& input = (muse && video) || j.groups > 1 ? part : j.patches;
            if (!vis_enc.encode(input, j.sz, out)) {
                attached = false;
                eerr = "the vision encoder failed: " + vis_enc.last_error();
                break;
            }
            const int32_t hdr[5] = {0x31455653, n, nx, ny, n_embd};
            const bool wrote = (int) (out.size() / (size_t) n_embd) == n &&
                               std::fwrite(hdr, sizeof hdr, 1, fo) == 1 &&
                               std::fwrite(out.data(), sizeof(float) * (size_t) n_embd, (size_t) n, fo) == (size_t) n;
            if (!wrote) { attached = false; eerr = "short write to " + j.out; }
        }
        std::fclose(fo);
        if (!attached) break;
        groups += j.groups;
        char line[96];
        std::snprintf(line, sizeof line, "ENC OK %d %d %d %.0f", video ? j.groups : n, nx, ny,
                      std::chrono::duration<double, std::milli>(Clock::now() - ti).count());
        done.push_back(std::string(line) + (video ? " " + j.times : ""));
    }

    // detach() synchronizes the encoder stream before the target's quantized projections are restored.
    vis_enc.detach();
    const auto t_enc = Clock::now();
    std::string restore_error;
    if (!native_dense.restore((void*) main_stream, restore_error)) {
        basalt::log::error("basalt serve", "restoring native dense projections after vision failed: %s", restore_error.c_str());
        stop_req.store(true);  // never let a later request read a partially restored model
        reply_err("restoring the model's dense weights failed; the engine is stopping: " + restore_error, true);
        return;
    }
    const hipError_t restored_sync = hipDeviceSynchronize();
    if (restored_sync != hipSuccess) {
        stop_req.store(true);
        reply_err(std::string("restoring dense weights could not be synchronized; the engine is stopping: ") +
                  hipGetErrorString(restored_sync), true);
        return;
    }

    const auto ms = [](Clock::time_point a, Clock::time_point b) {
        return std::chrono::duration<double, std::milli>(b - a).count();
    };
    if (video)
        basalt::log::info("basalt serve", "video encoder: %d groups of %d tokens, borrowed %.2f GiB from the native dense slab; "
                             "decode %.0f ms (ffmpeg, software), slab lend %.0f ms, weights %.0f ms, encode %.0f ms, restore %.0f ms",
                     groups, tokens, (double) required / 1073741824.0,
                     ms(t0, t_dec), ms(t_dec, t_lend), ms(t_lend, t_up), ms(t_up, t_enc), ms(t_enc, Clock::now()));
    else
        basalt::log::info("basalt serve", "image encoder: %zu image(s) up to %d tokens, borrowed %.2f GiB from the native dense slab; "
                             "decode %.0f ms, slab lend %.0f ms, weights %.0f ms, encode %.0f ms, restore %.0f ms",
                     jobs.size(), tokens, (double) required / 1073741824.0,
                     ms(t0, t_dec), ms(t_dec, t_lend), ms(t_lend, t_up), ms(t_up, t_enc), ms(t_enc, Clock::now()));
    if (!attached) { reply_err(eerr); return; }
    for (const std::string& d : done) std::printf("%s\n", d.c_str());
    std::fflush(stdout);
}

}  // namespace basalt::models::museglimmer::serve
