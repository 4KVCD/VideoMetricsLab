// The `bdrate` subcommand: computes per-metric BD-rates (vml/bd_rate_report.h)
// comparing a test encoder CSV against an anchor CSV, reporting per-sequence
// values plus mean and median summaries (and per-group summaries with --group-by)
// as a text table or JSON.
#pragma once

#include "arguments.h"
#include "vml/bd_rate_report.h"

namespace vml::cli {

// Runs `bdrate`; returns exit code 0 on success (uncomputable cells print as
// n/a with a warning), 1 if JSON output cannot be written, 2 for usage errors,
// or 4 if input files cannot be read or share no metrics/sequences.
int bdrate(const BdrateArguments& arguments);

// Converts CLI bdrate arguments to core BdRateOptions.
BdRateOptions bd_rate_options(const BdrateArguments& arguments);

}  // namespace vml::cli
