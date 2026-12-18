// Current-process utilities: executable path, environment variables, crash reporting, and fast exit.
#pragma once

#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace vml::platform {

// Returns the full path to the currently running executable (used to re-exec
// isolated worker processes).
std::filesystem::path executable_path();

// Suppresses OS crash/error dialogs on Windows so crashing isolated child
// processes terminate immediately and let the parent report the failure.
void crash_quietly();

// Installs crash handlers (SEH + SIGABRT on Windows; SIGSEGV/SIGBUS/SIGILL/
// SIGFPE/SIGABRT on POSIX) that append a stack trace with module+offset entries
// to `file` before terminating. Returns false if `file` cannot be opened.
bool report_crashes_to(const std::filesystem::path& file);

// Immediately terminates the process with `exit_code` without running destructors
// or unloading DLLs (avoids deadlocking on GPU driver locks held by stuck threads).
[[noreturn]] void end_process_now(int exit_code);

// Returns the current OS process ID.
int process_id();

// Returns true if process `pid` exists (matching psutil.pid_exists: returns
// true for pid 0 and for processes that exist even if access is denied).
bool process_running(int pid);

// Closes an OS handle returned by a native library (Win32 HANDLE on Windows,
// file descriptor on POSIX), e.g. exported Vulkan GPU memory handles.
void close_native_handle(void* handle);

// Returns the value of environment variable `name`, or std::nullopt if unset.
std::optional<std::string> environment_variable(std::string_view name);
// Sets environment variable `name` (or unsets it if `value` is empty).
// Must only be called while single-threaded (startup or unit tests): on POSIX,
// mutating the environment concurrently with getenv() or posix_spawn() can race.
void set_environment_variable(std::string_view name, const std::string& value);

// Returns sorted "NAME=value" entries for all environment variables starting
// with `prefix` (case-insensitive on Windows).
std::vector<std::string> environment_starting_with(std::string_view prefix);

}  // namespace vml::platform
