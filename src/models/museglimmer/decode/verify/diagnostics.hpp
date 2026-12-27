#pragma once
#include "basalt/models/museglimmer/shared_compat.hpp"

#include "common.hpp"
#include "basalt/models/museglimmer/decode/verify.hpp"
#include <atomic>
#include <cstdio>
#include <string>

namespace basalt::models::museglimmer::core::verify_detail {
constexpr int kLiveMax = 16;
extern std::atomic<Verifier*> g_live[kLiveMax];
extern std::atomic<const Verifier*> g_diag_verifier;
void diag_active_verifier(std::FILE* f);
void release_live_verifiers(std::FILE* f);
std::string released_note(bool drained);
}
