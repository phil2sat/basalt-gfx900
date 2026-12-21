// src/models/mistral5/adapter.cpp - Mistral 5 (nemochonk) adapter: the architecture guard, the geometry from the
// pack's `nemochonk.*` metadata, the tokenizer and the chat form of the release ([TOOL_CALLS]NAME[ARGS]{json},
// [THINK] ... [/THINK], </s> ends a reply, [INST] opens a user turn, [IMG] stands for an image's rows).
#include "models/mistral5/adapter.hpp"

#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/core/model_file.hpp"
#include "basalt/model/flags.hpp"
#include "basalt/log.hpp"
#include "basalt/program/options.hpp"
#include "models/mistral5/meta.hpp"
#include "models/mistral5/model.hpp"

#include <cstdlib>

namespace basalt::models::mistral5 {
namespace {

class Adapter final : public model::ModelAdapter {
public:
    explicit Adapter(const char* name) : name_(name) {}
    const char* arch() const override { return name_; }
    std::string validate(const GgufFile& g) const override { return validate_meta(g); }
    model::ModelDesc describe(const GgufFile& g) const override { return describe_meta(g); }
    std::unique_ptr<model::LoadedModel> make_model() const override { return std::make_unique<Mistral5Model>(); }

    model::TokenizerSpec tokenizer_spec() const override { return {"tokenizer.ggml.tokens", "mistral5"}; }

    // one card (no peer, no split on gfx900)
    program::GpuModes gpu_modes() const override { return {1, 0, 0}; }
    int max_slots() const override { return 1; }
    const char* model_name() const override { return "Mistral 5 Nano"; }

    // A call: [TOOL_CALLS]NAME[ARGS]{json arguments}, each call with its own [TOOL_CALLS].
    program::grammar::ToolForm tool_form() const override {
        program::grammar::ToolForm f;
        f.call_open = "[TOOL_CALLS]";
        f.fn_mid = "[ARGS]";
        f.json_args = true;
        f.trigger = "[TOOL_CALLS]";
        return f;
    }

    // A reply's thinking: [THINK] ... [/THINK], then the answer (the model writes [THINK] itself).
    program::grammar::ReplyForm reply_form() const override {
        program::grammar::ReplyForm f;
        f.think_open = "[THINK]";
        f.think_close = "[/THINK]";
        return f;
    }

    // </s> ends a reply, [INST] opens a user turn, runs of [IMG] hold a picture's rows.
    model::TokenNames token_names() const override { return {{"</s>"}, "[INST]", "[IMG]", "", ""}; }

    PreTokenizer pretokenizer() const override {
        PreTokenizer p;
        p.name = "mistral5";
        p.split = pretok_mistral5;
        p.ignore_merges = true;
        return p;
    }

    // --kv: the sparse attention's caches; on gfx900 the 16-bit form is BF16 (the engine's kv16_* helpers). --spec and
    // --prefill are the server's engine flags (the engine drafts from the pack's own block / runs token by token, the
    // values are read so a start passes, as qwen4exp's flags.cpp does).
    bool parse_flag(const std::string& a, model::FlagArgs& args, program::CommonOptions& o, int& code) const override {
        (void) code;
        if (a == "--kv") {
            o.kv = args.next("--kv");
            return true;
        }
        if (a == "--spec") {
            o.spec = std::atoi(args.next("--spec"));
            o.spec_given = true;
            return true;
        }
        if (a == "--prefill-cpu-share") {
            const double f = std::atof(args.next("--prefill-cpu-share"));
            g_prefill_cpu_share = f < 0 ? 0 : f > 1 ? 1 : f;
            return true;
        }
        if (a == "--pcie-frac") {
            const double f = std::atof(args.next("--pcie-frac"));
            g_pcie_frac = f < 0 ? 0 : f > 1 ? 1 : f;
            return true;
        }
        if (a == "--prefill") {
            // the prompt chunk: the workspace is laid out for this many rows (and the expert cache sized beside it)
            const long long v = std::atoll(args.next("--prefill"));
            g_prefill_chunk = v < 64 ? 64 : v > 4096 ? 4096 : v;
            if (v != g_prefill_chunk)
                basalt::log::warn("basalt mistral5", "--prefill %lld: the chunk runs %lld tokens", v,
                                  (long long) g_prefill_chunk);
            return true;
        }
        return false;
    }

    std::optional<int> finish_flags(program::CommonOptions& o) const override {
        if (!o.kv.empty() && o.kv != "bf16" && o.kv != "fp16") {
            basalt::log::error("basalt mistral5", "--kv %s: the sparse attention's caches are bf16 on this build", o.kv.c_str());
            return 2;
        }
        if (o.kv == "fp16") o.kv = "bf16";   // 16-bit is BF16 on HIP (kernels/f16_bits.hpp)
        return std::nullopt;
    }

private:
    const char* name_;
};

}  // namespace

std::unique_ptr<model::ModelAdapter> make_adapter() {
    // A pack made from a llama.cpp GGUF keeps that file's `general.architecture` (nemochonk) in its gguf_kv, which is
    // what the registry looks an adapter up by; the same adapter answers to it.
    if (model::find_adapter(kGgufArch) == nullptr) model::register_adapter(std::make_unique<Adapter>(kGgufArch));
    return std::make_unique<Adapter>(kArch);
}

}  // namespace basalt::models::mistral5
