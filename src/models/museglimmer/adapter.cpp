// museglimmer adapter. Decode, prefill and the drafter stay on the engine's own paths (core/verify, prefill,
// mtp); this adapter owns the architecture guard, the geometry and the side-table/tokenizer descriptions.
//
// qwen4exp's adapter, adapted to Muse Glimmer: the architecture is `muse-glimmer` (the GGUF's name) and `museglimmer`
// (the pack's `meta.arch`), the tokenizer is o200k/llama4 (`pretok_cased` + `ignore_merges`), the tool dialect is ATEM
// (`<atem:function_calls>`) and the reply has its own thinking channel.  There are no side tables (no per-layer
// embeddings) and the pack carries no drafter (DFlash 2 is not packed yet).
#include "models/museglimmer/adapter.hpp"
#include "models/museglimmer/load/engine_local.hpp"
#include "models/museglimmer/meta.hpp"

#include "basalt/models/museglimmer/decode/layout.hpp"
#include "basalt/models/museglimmer/kernels/verify_kernels.hpp"
#include "basalt/models/museglimmer/kernels/dec_moe.hpp"

#include "basalt/models/museglimmer/options.hpp"

#include "pretok_cased.hpp"

namespace basalt::models::museglimmer {
namespace {

constexpr const char* kPrefix = "muse-glimmer.";

/// The model's pre-tokenizer: o200k's pattern (llama.cpp's `llama4`/`gpt-4o` pre-tokenizer) and Hugging Face BPE's
/// `ignore_merges` (a piece that is itself a vocabulary entry is that token).  With qwen35's pattern and no
/// ignore_merges a rendered Muse chat prompt came out 154 tokens instead of the reference's 148.
void pretok_museglimmer(const char* text, size_t size, std::vector<size_t>& ends) {
    program::tokenizer::pretok_cased(text, size, ends, {true, false});
}

class Adapter final : public model::ModelAdapter {
public:
    const char* arch() const override { return "museglimmer"; }

    // the pack's GGUF names its architecture `muse-glimmer` (llama.cpp's name for this model); the engine's model id and
    // the pack's `meta.arch` are `museglimmer` (upstream basalt's id), so the lookup by the GGUF name finds this adapter
    std::vector<const char*> arch_aliases() const override { return {"muse-glimmer"}; }

    std::string validate(const GgufFile& g) const override { return validate_meta(g); }

    model::ModelDesc describe(const GgufFile& g) const override { return describe_meta(g); }

    std::optional<int> run(program::CommonOptions& o, std::vector<program::GpuCard>& cards) const override {
        return run_engine(static_cast<Options&>(o), cards);
    }

    // Muse Glimmer is dense and runs one token's window at a time: no verify window, no expert split, one card.
    int max_slots() const override { return 1; }

    // peer: none; split: one stage (single card); 0 for everything else
    program::GpuModes gpu_modes() const override { return {1, 0, 0}; }

    const char* model_name() const override { return "Muse Glimmer 1.5 30B"; }

    // the KV format a community benchmark row runs this model with when it takes no int8
    const char* community_kv() const override { return "fp16"; }

    // no per-layer embeddings, no Engram table: no side tables at all
    std::vector<model::SideTableSpec> side_tables(const model::ModelDesc&) const override { return {}; }

    model::TokenizerSpec tokenizer_spec() const override { return {"tokenizer.ggml.tokens", "museglimmer"}; }

    PreTokenizer pretokenizer() const override {
        PreTokenizer r;
        r.name = "museglimmer";
        r.split = pretok_museglimmer;
        r.ignore_merges = true;   // the tokenizer.json's BPE: a piece that is a vocabulary entry is that token
        return r;
    }

    // the ATEM reply's tokens: <|eot|> ends a turn, <|start|> opens a message before its role word
    model::TokenNames token_names() const override {
        return {{"<|end_of_text|>", "<|eot|>"}, "<|start|>", "<|patch|>", "<|video|>", "assistant"};
    }

    // <atem:function_calls>\n<atem:invoke name="NAME">\n<atem:parameter name="P">VALUE</atem:parameter>\n...</atem:invoke>\n</atem:function_calls>
    program::grammar::ToolForm tool_form() const override {
        program::grammar::ToolForm f;
        f.call_open = "<atem:function_calls>\n";
        f.call_close = "\n</atem:function_calls>";
        f.fn_open = "<atem:invoke name=\"";
        f.fn_mid = "\">\n";
        f.fn_close = "</atem:invoke>";
        f.param_open = "<atem:parameter name=\"";
        f.param_mid_text = f.param_mid_value = "\">";
        f.param_close = "</atem:parameter>\n";
        f.text_end = "</atem:parameter>";
        f.trigger = "<atem:function_calls>";
        return f;
    }

    // the reply's channels: " to=self<|message|>" ... "<|eom|>" for the thinking, then the answer channel
    program::grammar::ReplyForm reply_form() const override {
        program::grammar::ReplyForm f;
        f.think_open = " to=self<|message|>";
        f.think_close = "<|eom|>";
        f.answer_open = " to=user<|message|>";
        return f;
    }

    std::unique_ptr<program::CommonOptions> make_options() const override { return std::make_unique<Options>(); }
    bool parse_flag(const std::string& name, model::FlagArgs& args, program::CommonOptions& o, int& code) const override {
        return museglimmer::parse_flag(name, args, static_cast<Options&>(o), code);
    }
    // the pack carries no drafter yet (DFlash 2: `--spec 2` once one is packed), so a plain decode is what a start
    // with no --spec runs
    int planned_spec(const program::CommonOptions& o) const override {
        if (o.spec_given) return o.spec >= 2 ? o.spec : 0;
        return 0;
    }
    std::optional<int> finish_flags(program::CommonOptions& o) const override {
        return museglimmer::finish_flags(static_cast<Options&>(o));
    }
};

}  // namespace

std::unique_ptr<model::ModelAdapter> make_adapter() { return std::make_unique<Adapter>(); }

}  // namespace basalt::models::museglimmer
