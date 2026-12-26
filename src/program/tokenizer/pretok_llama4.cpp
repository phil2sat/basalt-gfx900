// Muse Glimmer's standard GGUF uses the GPT-4o/o200k cased pre-tokenizer.
#include "pretok_cased.hpp"

namespace basalt::program::tokenizer {

void pretok_llama4(const char* text, size_t size, std::vector<size_t>& ends) {
    // Match llama.cpp's GPT-4o expression: contractions enabled, left-to-right digit groups.
    pretok_cased(text, size, ends, {true, false});
}

}  // namespace basalt::program::tokenizer
