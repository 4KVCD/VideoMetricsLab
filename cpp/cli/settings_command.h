// The `settings` subcommand (PF-18): exports full or machine-scrubbed settings,
// exports weak-segment profiles, or imports either (settings_transfer.h).
#pragma once

#include "arguments.h"
#include "common.h"

namespace vml::cli {

// Runs `settings`; returns 0 on success, 1 on write failure, 2 on unresolved
// profile name conflict without `--on-conflict`, or 4 if the input file is
// unreadable or names a nonexistent profile.
int settings_command(const SettingsArguments& arguments, const ChosenSettings& chosen);

}  // namespace vml::cli
