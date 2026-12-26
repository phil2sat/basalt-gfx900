// src/models/museglimmer/adapter.cpp - the Muse Glimmer 1.5 30B adapter for the local Basalt model API.
//
// Text only so far: the pack holds the language model, its tokenizer (llama4's o200k BPE, ignore_merges) and its
// ATEM chat template.  The vision tower and Meta's DFlash 2 drafter are not packed.
#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/log.hpp"
#include "basalt/model/adapter.hpp"
#include "basalt/model/flags.hpp"
#include "basalt/program/options.hpp"
#include "models/museglimmer/meta.hpp"
#include "models/museglimmer/model.hpp"
#include "pretok_cased.hpp"

namespace basalt::models::museglimmer {
namespace {

// The tokenizer.json splits with OpenAI's o200k expression (llama.cpp's GPT4O pre-type): the shared cased split with its
// contractions, digits in groups of three from the left (program/tokenizer/pretok_cased.hpp); the BPE sets
// ignore_merges (a piece that is a vocabulary entry is that one token).
void pretok_museglimmer(const char* text, size_t size, std::vector<size_t>& ends) {
    program::tokenizer::pretok_cased(text, size, ends, {true, false});
}

class Adapter final : public model::ModelAdapter {
public:
    explicit Adapter(const char* name) : name_(name) {}

    const char* arch() const override { return name_; }
    std::string validate(const GgufFile& g) const override { return validate_meta(g); }
    model::ModelDesc describe(const GgufFile& g) const override { return describe_meta(g); }
    std::unique_ptr<model::LoadedModel> make_model() const override { return std::make_unique<Model>(); }

    model::TokenizerSpec tokenizer_spec() const override { return {"tokenizer.ggml.tokens", "museglimmer"}; }

    program::GpuModes gpu_modes() const override { return {1, 0, 0}; }
    int max_slots() const override { return 1; }
    const char* model_name() const override { return "Muse Glimmer 1.5 30B"; }

    // the ATEM reply's tokens: <|eot|> ends a turn, <|start|> opens a message before its role word
    model::TokenNames token_names() const override {
        return {{"<|end_of_text|>", "<|eot|>"}, "<|start|>", "<|patch|>", "<|video|>", "assistant"};
    }

    PreTokenizer pretokenizer() const override {
        PreTokenizer r;
        r.name = "museglimmer";
        r.split = pretok_museglimmer;
        r.ignore_merges = true;   // the tokenizer.json's BPE: a piece that is a vocabulary entry is that token
        return r;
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

    // the model's own flags: --kv (fp16; the pack's norm and cache format)
    bool parse_flag(const std::string& name, model::FlagArgs& args, program::CommonOptions& o, int& code) const override {
        if (name == "--kv") {
            o.kv = args.next("--kv");
            return true;
        }
        (void) code;
        return false;
    }

    std::optional<int> finish_flags(program::CommonOptions& o) const override {
        if (o.vision) {
            basalt::log::error("basalt museglimmer", "the vision tower is not packed yet: this build reads text only");
            return 2;
        }
        if (!o.kv.empty() && o.kv != "fp16" && o.kv != "bf16") {
            basalt::log::error("basalt museglimmer", "--kv %s is unsupported; use fp16", o.kv.c_str());
            return 2;
        }
        o.kv = "fp16";
        if (o.spec > 1) {
            basalt::log::error("basalt museglimmer", "the pack carries no drafter (DFlash 2 is not packed yet)");
            return 2;
        }
        return std::nullopt;
    }

private:
    const char* name_;
};

}  // namespace

std::unique_ptr<model::ModelAdapter> make_adapter() {
    // the GGUF's architecture is "muse-glimmer"; the pack id is "museglimmer"
    if (model::find_adapter(kGgufArch) == nullptr) model::register_adapter(std::make_unique<Adapter>(kGgufArch));
    return std::make_unique<Adapter>(kArch);
}

}  // namespace basalt::models::museglimmer
