#pragma once
// The Muse Glimmer engine's namespaces (`basalt::models::museglimmer::{core,kernels,prefill}`) are its copy of the
// engine, and the shared engine underneath stays in `basalt::core` / `basalt::kernels` / `basalt::prefill`
// (`WeightTable`, the loader, `native_mmvq`, the CPU helpers, the shared device math, ...).  Importing the shared
// namespaces here keeps every shared name visible unqualified inside the Muse namespaces, as it was in the copy.
// The shared namespaces are declared here so this header stands on its own wherever it is included.
namespace basalt::core {}
namespace basalt::kernels {}
namespace basalt::kernels::cpu {}
namespace basalt::prefill {}

namespace basalt::models::museglimmer::core { using namespace ::basalt::core; }
namespace basalt::models::museglimmer::kernels { using namespace ::basalt::kernels; }
namespace basalt::models::museglimmer::prefill { using namespace ::basalt::prefill; }
namespace basalt::models::museglimmer::kernels::cpu { using namespace ::basalt::kernels::cpu; }
