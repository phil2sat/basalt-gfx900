// src/models/mistral5/adapter.hpp - the Mistral 5 adapter: the architecture guard, the geometry and the tokenizer
// descriptions of `nemochonk` (llama.cpp) / `mistral5` packs.
#pragma once

#include "basalt/model/adapter.hpp"

namespace basalt::models::mistral5 {

std::unique_ptr<model::ModelAdapter> make_adapter();

/// The Mistral 5 (Tekken num3) pre-tokenizer: llama.cpp's LLAMA_VOCAB_PRE_TYPE_TEKKEN_NUM3 split.
void pretok_mistral5(const char* text, size_t size, std::vector<size_t>& ends);

}  // namespace basalt::models::mistral5
