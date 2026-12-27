// Load the control-vector files selected by the CLI.
#pragma once
#include "basalt/models/museglimmer/shared_compat.hpp"

#include "basalt/models/museglimmer/shared_names.hpp"
#include <string>

namespace basalt::models::museglimmer::core {
struct ModelGeometry;
}

namespace basalt::models::museglimmer {
struct Options;
}

namespace basalt::models::museglimmer::cli {

bool load_control_vectors(const Options& o, const basalt::models::museglimmer::core::ModelGeometry& g, std::string& summary,
                          std::string& error);

}  // namespace basalt::models::museglimmer::cli
