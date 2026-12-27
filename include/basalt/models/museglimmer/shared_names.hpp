// include/basalt/models/museglimmer/shared_names.hpp - this model's namespaces see the shared server's and tools' names.
#pragma once
#include "basalt/models/museglimmer/shared_compat.hpp"

namespace basalt::program {
namespace cli {}
namespace serve {}
namespace tokenizer {}
}  // namespace basalt::program

namespace basalt::models::museglimmer {
using namespace basalt::program;
namespace cli { using namespace basalt::program::cli; }
namespace serve { using namespace basalt::program::serve; }
namespace tokenizer { using namespace basalt::program::tokenizer; }
}  // namespace basalt::models::museglimmer
