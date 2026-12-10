// This process: its environment, its program, how it ends, and what a crash
// leaves.
#pragma once

#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace vml::platform {

// This program's own file, to start it again (for work done in a process
// of its own).
std::filesystem::path executable_path();

// Makes a crash end this process at once, without the system's dialog
// waiting on the user's screen (Windows), for a process whose crash its
// parent reports.
void crash_quietly();

// From now on, a crash of this process (an access violation, an abort) is
// written to the end of `file` before the process ends: what happened, where
// (module and offset), the thread, and the calling stack, as modules and
// offsets (the Python app's faulthandler). False when the file cannot be
// opened.
bool report_crashes_to(const std::filesystem::path& file);

// Ends this process at once with `exit_code`, without unloading its
// libraries: for a process one of whose threads may hold a driver's locks
// forever, which a normal exit could wait on.
[[noreturn]] void end_process_now(int exit_code);

// This process's id.
int process_id();

// Whether a process with id `pid` is running, as psutil's pid_exists says:
// one that runs but may not be looked at counts, and so does 0.
bool process_running(int pid);

// Closes a handle a library gave this process to pass on, such as the Vulkan
// engine's GPU memory exported for a decoder to import: a HANDLE on Windows,
// a file descriptor elsewhere.
void close_native_handle(void* handle);

// An environment variable's value, or nothing when it is not set.
std::optional<std::string> environment_variable(std::string_view name);
// Sets an environment variable for this process and the programs it starts
// from now on; an empty value removes it. Only while no other thread runs (as
// the process starts, or in a test): elsewhere than on Windows, a change beside
// another thread's program start or getenv may make them read freed memory.
void set_environment_variable(std::string_view name, const std::string& value);

// The environment's variables whose names start with `prefix` (on Windows in
// any case), as NAME=value, sorted.
std::vector<std::string> environment_starting_with(std::string_view prefix);

}  // namespace vml::platform
