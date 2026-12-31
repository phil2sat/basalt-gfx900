// Mistral 5 Nano / NemoChonk adapter for the local Basalt model API.
#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/log.hpp"
#include "basalt/model/flags.hpp"
#include "basalt/program/options.hpp"
#include "models/mistral5/meta.hpp"
#include "models/mistral5/model.hpp"
#include "pretok_cased.hpp"

namespace basalt::models::mistral5 {
namespace {

void pretokenize_mistral5(const char* text, size_t size, std::vector<size_t>& ends) {
    program::tokenizer::pretok_cased(text, size, ends, {false, true});
}

class Adapter final : public model::ModelAdapter {
public:
    explicit Adapter(const char* name) : name_(name) {}

    const char* arch() const override { return name_; }
    std::string validate(const GgufFile& gguf) const override { return validate_meta(gguf); }
    model::ModelDesc describe(const GgufFile& gguf) const override { return describe_meta(gguf); }
    std::unique_ptr<model::LoadedModel> make_model() const override { return std::make_unique<Mistral5Model>(); }

    model::TokenizerSpec tokenizer_spec() const override {
        return {"tokenizer.ggml.tokens", "mistral5"};
    }

    program::GpuModes gpu_modes() const override { return {1, 0, 0}; }
    int max_slots() const override { return 1; }
    const char* model_name() const override { return "Mistral 5 Nano"; }

    model::TokenNames token_names() const override {
        return {{"</s>"}, "[INST]", "[IMG]", "", ""};
    }

    PreTokenizer pretokenizer() const override {
        PreTokenizer result;
        result.name = "mistral5";
        result.split = pretokenize_mistral5;
        result.ignore_merges = true;
        return result;
    }

    program::grammar::ToolForm tool_form() const override {
        program::grammar::ToolForm form;
        form.call_open = "[TOOL_CALLS]";
        form.fn_mid = "[ARGS]";
        form.json_args = true;
        form.trigger = "[TOOL_CALLS]";
        return form;
    }

    program::grammar::ReplyForm reply_form() const override {
        program::grammar::ReplyForm form;
        form.think_open = "[THINK]";
        form.think_close = "[/THINK]";
        return form;
    }

    bool parse_flag(const std::string& name, model::FlagArgs& args,
                    program::CommonOptions& options, int& code) const override {
        (void) code;
        if (name == "--kv") {
            options.kv = args.next("--kv");
            return true;
        }
        return false;
    }

    int planned_spec(const program::CommonOptions& options) const override {
        (void) options;
        return 0;
    }

    std::optional<int> finish_flags(program::CommonOptions& options) const override {
        if (options.spec_given && options.spec >= 2) {
            basalt::log::error("basalt mistral5",
                               "speculative decoding is unavailable: the MTP drafter is a separate GGUF and is not loaded by this runtime");
            return 2;
        }
        if (!options.kv.empty() && options.kv != "bf16" && options.kv != "fp16") {
            basalt::log::error("basalt mistral5", "--kv %s is unsupported on gfx900; use bf16", options.kv.c_str());
            return 2;
        }
        options.kv = "bf16";
        return std::nullopt;
    }

private:
    const char* name_;
};

}  // namespace

std::unique_ptr<model::ModelAdapter> make_adapter() {
    // Source GGUF files identify the architecture as "nemochonk"; Basalt packs identify it as "mistral5".
    if (model::find_adapter(kGgufArch) == nullptr) {
        model::register_adapter(std::make_unique<Adapter>(kGgufArch));
    }
    return std::make_unique<Adapter>(kArch);
}

}  // namespace basalt::models::mistral5
