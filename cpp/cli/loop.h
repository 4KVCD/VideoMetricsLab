// CLI entry points for encoding-loop subcommands (`target` and `diff`; core
// logic in vml/encoding_loop.h).
#pragma once

#include "arguments.h"
#include "vml/settings.h"

namespace vml::cli {

// Runs `target` (finds the bitrate/parameter where encodes hit a target score).
// Returns 0 if every sequence has an answer (including extrapolated), 1 if any
// sequence cannot be solved or JSON fails to write, 2 on usage error, or 4 if
// an input file is unreadable or lacks scores for the metric.
int target(const TargetArguments& arguments);

// Runs `diff` (compares scores and weak segments between an old and new run).
// Returns 0 on success, 1 on JSON write failure, 2 on usage error, or 4 if a
// run file cannot be read.
int diff(const SavedArguments& arguments, const Settings& settings);

}  // namespace vml::cli
