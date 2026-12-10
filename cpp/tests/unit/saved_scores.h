// Comparisons in a saved scores' folder, as the app saves them.
#pragma once

#include <filesystem>
#include <string>

#include "vml/results.h"

namespace vml::test {

// `result` saved in `cache` under `label`, with the options a new video has.
// Its two files are made where they are not there: each is told by what is in
// it. The folder it was saved in.
std::filesystem::path save(const std::filesystem::path& cache, const ComparisonResult& result,
                           const std::string& label);

}  // namespace vml::test
