#include "basalt/models/museglimmer/shared_compat.hpp"
#include "basalt/kernels/hip_check.hpp"
#include "experts.hpp"
#include "basalt/models/museglimmer/prefill/prefill.hpp"
#include "basalt/models/museglimmer/decode/mtp.hpp"
#include "basalt/core/peer_experts.hpp"
#include "basalt/models/museglimmer/prefill/kernels.hpp"

namespace basalt::models::museglimmer::prefill {
using namespace detail;

bool Prefill::Run::Chunk::Experts::finish() {
    if (cpu_fut.valid()) {   // CPU share: its rows into Dm's tail
        hip_check_log(hipEventRecord(m.cpu_gev[1], m.cs), "hipEventRecord");   // after the GPU's expert work
        if (!cpu_fut.get()) { err = "prefill: a CPU expert has no blob"; return false; }
        hip_check_log(hipMemcpyAsync(m.Dm + (size_t) (T * K - rows_cpu) * N, m.cpu_rows,
                                     (size_t) rows_cpu * N * sizeof(float), hipMemcpyHostToDevice, m.cs),
                      "hipMemcpyAsync");
        owner.stats_.experts_cpu += n_cpu;
        owner.stats_.cpu_share = m.cpu_share_now;
    }
    if (peer_now && !ppc->share->join(m.cs, err)) return false;   // multi-GPU: the peer's rows are in Dm
    if (!(l == 0 && ple_on)) copy_ahead(l + 1);   // layer 1's upload of its PLE rows goes first
    moe_combine(m.Dm, m.slot_dev, m.w, m.shared, m.sg, m.bo, T, K, m.cs);
    return true;
}

}  // namespace basalt::models::museglimmer::prefill
