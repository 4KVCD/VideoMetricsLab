#pragma once

#include <string>

namespace vml {

// Observed in the scoring worker. The display label also includes the transfer
// route, which must not become part of the GPU model used for time estimates.
struct ScoringAdapter {
    std::string model{};
    std::string uuid{};
    bool single = false;
    bool duplicate_name = false;

    bool operator==(const ScoringAdapter&) const = default;
};

}  // namespace vml
