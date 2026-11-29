// The command line's encoding-loop commands: target (the rate, or a setting
// such as CRF, at which a sequence's encodes reach a score) and diff (how a
// new run's scores and weak segments differ from an old one's), their logic
// in encoding_loop.h.
#pragma once

#include "arguments.h"
#include "vml/settings.h"

namespace vml::cli {

// Runs the target command; returns the exit code: 0 when every sequence
// has an answer (extrapolated ones too); 1 when one has none, or the JSON
// file could not be written; 2 for a wrong command (a --by column no file
// has); 4 when a file cannot be read or has no scores of the metric.
int target(const TargetArguments& arguments);

// Runs the diff command; returns the exit code: 0; 1 when the JSON file
// could not be written; 2 for a wrong command; 4 when a run cannot be read.
int diff(const SavedArguments& arguments, const Settings& settings);

}  // namespace vml::cli
