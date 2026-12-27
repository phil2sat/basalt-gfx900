// include/basalt/models/museglimmer/kernels/hc_fp8_mix.hpp - the FP8 hyper-connection chain of a 2048-wide pack.
//
// A 2048-wide pack may carry its hyper-connection matrices as FP8 rows (`hc_fp8` section, E4M3 codes with BF16 row
// scales) instead of BF16; the chain then runs on FP8 tensor cores, one token at a time.  It exists for a pack that
// stores them that way, and for nothing else: `hc_fp8_mix_has(w_down)` is false for a BF16 matrix, and the read then
// takes the ordinary path (`fused_gr_read`'s 8-bit copies or the BF16 MMVF).
//
// THIS BUILD HAS NO FP8 CHAIN: nothing writes an `hc_fp8` section for a pack the converter of this fork builds (the
// hyper-connection matrices are BF16 in the dense pool plus their `hc8` copies), and the FP8 fast path is NVIDIA
// tensor-core code.  `hc_fp8_mix_has` is therefore always false and `hc_fp8_mix_read` refuses - the guard is what
// keeps a pack that DID carry FP8 rows from running the chain silently on the wrong path.
//
// GFX900/HIP only: no E4M3 matmul exists on this target (no matrix cores), so the chain could not run here anyway.
#pragma once
#include "basalt/models/museglimmer/shared_compat.hpp"

#include <cstdio>
#include <cstdlib>

#include "basalt/log.hpp"
#include "basalt/models/museglimmer/kernels/hc_fused.hpp"

namespace basalt::models::museglimmer::kernels {

/// Whether this matrix is one of the FP8 rows: never, in this build (see the file comment).  A BF16 matrix (the only
/// form a pack of this fork holds) always answers false, and every reader then takes the ordinary path.
inline bool hc_fp8_mix_has(const void*) { return false; }

/// The FP8 chain of one token.  Refused, not silently wrong: reaching this means `hc_fp8_mix_has` answered true, which
/// this build never does.
inline bool hc_fp8_mix_read(const HcFusedArgs&, void*) {
    basalt::log::error("basalt", "hc_fp8_mix_read: this build has no FP8 hyper-connection chain (a pack with FP8 "
                                "rows cannot run here; convert it with the hyper-connection matrices in BF16)");
    std::exit(1);
     return false;
}

}  // namespace basalt::models::museglimmer::kernels
