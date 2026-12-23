// src/program/gpu_select.cpp - see gpu_select.hpp.
#include "basalt/program/gpu_select.hpp"

#include "basalt/core/hip_arch.hpp"

#include "basalt/log.hpp"
#include "basalt/platform/process.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace basalt::program {

namespace {

std::string trim(const std::string& s) {
    size_t a = 0, b = s.size();
    while (a < b && (s[a] == ' ' || s[a] == '\t')) ++a;
    while (b > a && (s[b - 1] == ' ' || s[b - 1] == '\t')) --b;
    return s.substr(a, b - a);
}

std::vector<std::string> split_commas(const std::string& s) {
    std::vector<std::string> out;
    size_t at = 0;
    while (at <= s.size()) {
        size_t end = s.find(',', at);
        if (end == std::string::npos) end = s.size();
        out.push_back(trim(s.substr(at, end - at)));
        at = end + 1;
    }
    return out;
}

bool all_digits(const std::string& s) {
    if (s.empty() || s.size() > 4) return false;
    for (char c : s)
        if (c < '0' || c > '9') return false;
    return true;
}

std::string json_str(const std::string& s) {
    std::string o = "\"";
    for (char c : s) {
        if (c == '"' || c == '\\') { o += '\\'; o += c; }
        else if ((unsigned char) c < 0x20) { char b[8]; std::snprintf(b, sizeof b, "\\u%04x", c); o += b; }
        else o += c;
    }
    return o + "\"";
}

// The runtime's view of every card, in the order rocm-smi lists them.
struct CardTable {
    std::vector<GpuCard> cards;       // token = the rocm-smi number
    bool ok = false;
};

CardTable read_cards() {
    CardTable out;
    int n = 0;
    if (hipGetDeviceCount(&n) != hipSuccess || n < 0) {
        (void) hipGetLastError();
        return out;
    }
    for (int i = 0; i < n; ++i) {
        hipDeviceProp_t p{};
        GpuCard c;
        c.token = std::to_string(i);
        c.smi = i;
        if (hipGetDeviceProperties(&p, i) == hipSuccess) {
            c.name = p.name;
            c.vram = static_cast<uint64_t>(p.totalGlobalMem);
            c.hip_arch = core::hip_arch_base(p.gcnArchName);
            if (p.memoryClockRate > 0 && p.memoryBusWidth > 0) {
                c.mem_gbps = static_cast<double>(p.memoryClockRate) * 2.0 *
                             static_cast<double>(p.memoryBusWidth) / 8.0 / 1e6;
            }
        }
        out.cards.push_back(c);
    }
    out.ok = true;
    return out;
}

}  // namespace

const char* gpu_mode_name(GpuMode m) {
    return m == GpuMode::Peer ? "peer" : m == GpuMode::Split ? "split" : m == GpuMode::Tensor ? "tensor" : "";
}

bool parse_gpu_spec(const std::string& text, GpuSpec& out, std::string& err) {
    out = GpuSpec{};
    const std::string t = trim(text);
    if (t.empty()) return true;
    if (t == "all") { out.kind = GpuSpec::Kind::All; out.text = t; return true; }
    out.kind = GpuSpec::Kind::List;
    for (const std::string& w : split_commas(t)) {
        if (!all_digits(w)) {
            err = "gpu \"" + t + "\": expected a card number like 0, a list like 0,1 (the first is the main card), or all; see docs/configuration/gpus.md";
            return false;
        }
        const int v = std::atoi(w.c_str());
        if (std::find(out.list.begin(), out.list.end(), v) != out.list.end()) {
            err = "gpu " + t + ": GPU " + w + " is listed twice";
            return false;
        }
        out.list.push_back(v);
        out.text += (out.text.empty() ? "" : ",") + std::to_string(v);
    }
    return true;
}

bool parse_gpu_mode(const std::string& text, GpuMode& out, std::string& err) {
    out = GpuMode::One;
    const std::string t = trim(text);
    if (t.empty()) return true;
    for (GpuMode m : {GpuMode::Peer, GpuMode::Split, GpuMode::Tensor})
        if (t == gpu_mode_name(m)) { out = m; return true; }
    err = "gpu-mode \"" + t + "\": expected peer, split or tensor; see docs/configuration/gpus.md";
    return false;
}

namespace {

// "3,1" as numbers, one per card; false when any is not a positive finite number or the count is not `n`.
bool parse_shares(const std::string& text, size_t n, std::vector<double>& out) {
    out.clear();
    for (const std::string& w : split_commas(trim(text))) {
        char* end = nullptr;
        const double v = w.empty() ? 0.0 : std::strtod(w.c_str(), &end);
        if (w.empty() || end != w.c_str() + w.size() || !(v > 0.0) || !std::isfinite(v)) return false;
        out.push_back(v);
    }
    return out.size() == n;
}

std::string arch_name(const GpuCard& c) {
    return c.hip_arch.empty() ? std::string("an unknown architecture") : c.hip_arch;
}

std::string required_arch_name() { return core::hip_arch_name(); }

}  // namespace

// The main card runs the model's decode kernels for the architecture this binary targets.
bool gpu_main_supported(const GpuCard& c) {
    if (c.hip_arch.empty()) return true;   // nothing to check against
    return core::hip_arch_is_ours(c.hip_arch);
}

// A peer card runs the very same kernels: the same architecture.
bool gpu_peer_supported(const GpuCard& c) { return gpu_main_supported(c); }

std::string gpu_label(const std::vector<GpuCard>& visible, int index) {
    std::string s = "GPU " + std::to_string(index);
    if (index >= 0 && (size_t) index < visible.size() && !visible[(size_t) index].name.empty())
        s += " (" + visible[(size_t) index].name + ")";
    return s;
}

GpuChoice choose_gpus(const GpuSpec& spec, GpuMode mode, const std::string& share_text, const std::vector<GpuCard>& visible,
                      bool known) {
    GpuChoice c;
    const int n = (int) visible.size();
    const std::string shown = spec.kind == GpuSpec::Kind::Unset ? "0" : spec.text;
    // the cards
    if (spec.kind == GpuSpec::Kind::All) {
        if (!known) { c.error = "gpu all: the runtime lists no GPU"; return c; }
        if (n == 0) { c.error = "gpu all: no GPU is visible"; return c; }
        for (int i = 0; i < n; ++i) c.cards.push_back(i);
    } else if (spec.kind == GpuSpec::Kind::Unset) {
        if (known && n == 0) { c.error = "gpu: no GPU is visible"; return c; }
        c.cards.push_back(0);
    } else {
        for (const int i : spec.list) {
            if (known && i >= n) {
                c.error = "gpu " + std::to_string(i) + ": " +
                          (n == 0 ? std::string("no GPU is visible")
                                  : std::to_string(n) + (n == 1 ? " GPU is" : " GPUs are") + " visible (0-" + std::to_string(n - 1) + ")");
                c.cards.clear();
                return c;
            }
            c.cards.push_back(i);
        }
    }
    auto refuse = [&](const std::string& why) {
        c.error = why;
        c.cards.clear();
        return c;
    };
    // The main card runs the model's own kernels for this binary's target architecture only.
    if (known && !gpu_main_supported(visible[(size_t) c.cards[0]]))
        return refuse("gpu " + shown + ": " + gpu_label(visible, c.cards[0]) + " is " + arch_name(visible[(size_t) c.cards[0]]) +
                      "; the main card must be " + required_arch_name());
    // what the settings say about the number of cards
    const size_t count = c.cards.size();
    const std::string mode_text = gpu_mode_name(mode);
    if (count == 1) {
        if (mode != GpuMode::One)
            return refuse("gpu-mode " + mode_text + ": gpu names one card (gpu \"" + shown + "\"); a mode needs two or more");
        if (!trim(share_text).empty())
            return refuse("gpu-share: gpu names one card (gpu \"" + shown + "\"); shares need two or more");
        c.mode = mode;
        if (spec.kind == GpuSpec::Kind::Unset) {
            std::vector<int> others;
            for (int i = 1; i < n; ++i)
                if (gpu_peer_supported(visible[(size_t) i])) others.push_back(i);
            if (!others.empty()) {
                std::string names;
                for (int i : others) names += (names.empty() ? "" : ", ") + gpu_label(visible, i);
                c.warning = names + " unused; to use more cards set gpu (0,1 or all) and gpu-mode";
            }
        }
        return c;
    }
    if (mode == GpuMode::One)
        return refuse("gpu " + shown + " names " + std::to_string(count) + " cards: set gpu-mode to peer, split or tensor; see docs/configuration/gpus.md");
    c.mode = mode;
    if (!trim(share_text).empty()) {
        std::vector<double> shares;
        if (!parse_shares(share_text, count, shares))
            return refuse("gpu-share \"" + trim(share_text) + "\": expected one positive number per card of gpu (" +
                          std::to_string(count) + " cards), like 3,1");
        double sum = 0;
        for (double v : shares) sum += v;
        for (double v : shares) c.shares.push_back(v / sum);
    }
    // The remaining cards must match the target architecture too.
    for (size_t idx = 1; known && idx < count; ++idx) {
        const GpuCard& g = visible[(size_t) c.cards[idx]];
        const std::string who = gpu_label(visible, c.cards[idx]);
        if (mode == GpuMode::Peer) {
            if (!gpu_peer_supported(g))
                return refuse("gpu-mode peer: " + who + " is " + arch_name(g) + "; peer runs on " + required_arch_name() + " cards");
        } else if (!gpu_main_supported(g)) {
            return refuse("gpu-mode " + mode_text + ": " + who + " is " + arch_name(g) + "; split and tensor run on " + required_arch_name() + " cards");
        }
    }
    return c;
}

std::string check_gpu_modes(const GpuChoice& c, const std::string& model, const GpuModes& m, const std::vector<GpuCard>& visible) {
    if (c.mode == GpuMode::One) return {};
    const char* name = gpu_mode_name(c.mode);
    const int most = c.mode == GpuMode::Peer ? m.peer : c.mode == GpuMode::Split ? m.split : m.tensor;
    const std::string head = std::string("gpu-mode ") + name + ": " + model;
    if (most == 0) {
        std::string runs;
        const char* names[3] = {"peer", "split", "tensor"};
        const int takes[3] = {m.peer, m.split, m.tensor};
        for (int i = 0; i < 3; ++i)
            if (takes[i] > 0) runs += (runs.empty() ? "" : " or ") + std::string(names[i]);
        return head + " does not run it" + (c.mode == GpuMode::Tensor ? " (not built)" : "") + "; it runs " + runs;
    }
    if ((int) c.cards.size() > most)
        return head + " takes at most " + std::to_string(most) + " cards" +
               (c.mode == GpuMode::Peer ? " (the main card and " + std::to_string(most - 1) + (most == 2 ? " peer)" : " peers)") : std::string()) +
               "; gpu names " + std::to_string(c.cards.size());
    (void) visible;
    return {};
}

std::vector<GpuCard> visible_gpus(bool& known) {
    const CardTable cards = read_cards();
    const char* env = std::getenv("HIP_VISIBLE_DEVICES");
    if (env == nullptr) env = std::getenv("ROCR_VISIBLE_DEVICES");
    if (env == nullptr) {
        known = cards.ok;
        return cards.cards;
    }
    known = true;
    std::vector<GpuCard> out;
    size_t ord = 0;
    for (const std::string& w : split_commas(env)) {
        if (w.empty() || w == "-1") break;
        GpuCard c;
        if (ord < cards.cards.size()) c = cards.cards[ord];
        c.smi = all_digits(w) ? std::atoi(w.c_str()) : static_cast<int>(ord);
        c.token = w;
        out.push_back(c);
        ++ord;
    }
    return out;
}

void apply_gpus(const std::vector<GpuCard>& visible, const std::vector<int>& cards) {
    std::string list;
    for (int i : cards) {
        if (!list.empty()) list += ',';
        list += (i >= 0 && (size_t) i < visible.size()) ? visible[(size_t) i].token : std::to_string(i);
    }
    basalt::platform::set_env("HIP_VISIBLE_DEVICES", list);
}

// a card named only by its index
GpuCard unknown_card(int i) {
    GpuCard c;
    c.token = std::to_string(i);
    return c;
}

std::string gpu_identity(size_t n) {
    std::string s;
    for (size_t i = 0; i < n; ++i) s += (i ? "," : "") + std::to_string(i);
    return s;
}

std::string gpu_plan_json(const std::vector<GpuCard>& visible, const GpuChoice& c, const std::string& arch,
                          const std::string& quality_flags, int quality_window, int spec, int64_t max_context,
                          const std::string& model_name, const std::string& lossy, const std::string& community_kv) {
    std::string devices, cards;
    for (int i : c.cards) {
        const GpuCard g = (size_t) i < visible.size() ? visible[(size_t) i] : unknown_card(i);
        devices += (devices.empty() ? "" : ",") + g.token;
        cards += std::string(cards.empty() ? "" : ",") + "{\"visible\":" + std::to_string(i) + ",\"token\":" +
                 json_str(g.token) + ",\"smi\":" + std::to_string(g.smi) + ",\"name\":" + json_str(g.name) + "}";
    }
    std::string notes, shares;
    for (const std::string& s : c.notes) notes += (notes.empty() ? "" : ",") + json_str(s);
    for (double v : c.shares) {
        char b[32];
        std::snprintf(b, sizeof b, "%.6g", v);
        shares += (shares.empty() ? "" : ",") + std::string(b);
    }
    return "{" + (arch.empty() ? std::string() : "\"arch\":" + json_str(arch) + ",\"model\":" + json_str(model_name) + ",\"community_kv\":" + json_str(community_kv) + ",\"quality_flags\":" + json_str(quality_flags) +
                                     ",\"quality_window\":\"" + std::to_string(quality_window) + "\",\"lossy\":" + json_str(lossy) + ",\"spec\":" +
                                     std::to_string(spec) + ",\"max_context\":" + std::to_string(max_context) + ",") + "\"devices\":" + json_str(devices) + ",\"cards\":[" + cards + "],\"mode\":" + json_str(gpu_mode_name(c.mode)) + ",\"shares\":[" + shares + "],\"notes\":[" + notes +
           "],\"warning\":" + json_str(c.warning) + ",\"error\":" + json_str(c.error) + "}";
}

bool select_gpus(const std::string& text, const std::string& mode_text, const std::string& share_text, const char* label,
                 std::string& engine_value, std::vector<GpuCard>& used, std::string& err) {
    GpuSpec spec;
    GpuMode mode = GpuMode::One;
    if (!parse_gpu_spec(text, spec, err) || !parse_gpu_mode(mode_text, mode, err)) return false;
    bool known = false;
    const std::vector<GpuCard> visible = visible_gpus(known);
    const GpuChoice c = choose_gpus(spec, mode, share_text, visible, known);
    if (!c.error.empty()) { err = c.error; return false; }
    for (const std::string& s : c.notes) basalt::log::info(label, "%s", s.c_str());
    if (!c.warning.empty()) basalt::log::warn(label, "%s", c.warning.c_str());
    apply_gpus(visible, c.cards);
    used.clear();
    for (int i : c.cards) used.push_back((size_t) i < visible.size() ? visible[(size_t) i] : unknown_card(i));
    engine_value = gpu_identity(c.cards.size());
    return true;
}

}  // namespace basalt::program
