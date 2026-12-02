// The settings command (PF-18): the settings exported to a file, scrubbed
// of this PC's folders, GPU and window or complete; the weak segment
// profiles alone; or a file of either imported (settings_transfer.h).
#pragma once

#include "arguments.h"
#include "common.h"

namespace vml::cli {

// Runs it; returns the exit code: 0; 1 when a file could not be written; 2
// when an import finds a profile name taken with other rules and
// --on-conflict does not say what to do (UsageError: nothing imported); 4
// when FILE can't be imported, or names a profile there is none of.
int settings_command(const SettingsArguments& arguments, const ChosenSettings& chosen);

}  // namespace vml::cli
