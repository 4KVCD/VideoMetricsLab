// Console I/O, UTF-8 command-line arguments, and Ctrl+C/stdin shutdown hooks for the CLI.
#pragma once

#include <functional>
#include <string>
#include <string_view>
#include <vector>

namespace vml::platform {

enum class Stream { output, error };

// Writes UTF-8 text to stdout or stderr. On Windows, console output uses
// UTF-16 so all Unicode characters render regardless of code page; redirected
// file/pipe output writes UTF-8 with "\n" converted to "\r\n". Returns false
// if not all bytes could be written (e.g. broken pipe or full disk).
bool write_text(Stream stream, std::string_view text);

// Returns true if `stream` is attached to an interactive terminal (supports
// in-place progress line redraws).
bool is_terminal(Stream stream);

// Returns command-line arguments as UTF-8, excluding argv[0]. On Windows, reads
// the wide command line via CommandLineToArgvW so non-ASCII characters survive.
std::vector<std::string> utf8_arguments(int argc, char** argv);

// Registers `handler` to run (on a dedicated/OS thread, once per event) on
// Ctrl+C (SIGINT/SIGHUP/SIGTERM on POSIX; Ctrl+C, Ctrl+Break, and console
// window close on Windows). On Windows console close, blocks the handler thread
// so the process stays alive long enough to finish cleanup (~5 s OS limit).
void on_interrupt(std::function<void()> handler);

// Invokes `handler` once on a detached thread when stdin receives its first
// byte or hits EOF (used by ChildProcess::ask_to_stop() to signal isolated
// child processes). Uses OS-level reads rather than stdio so a blocked read
// does not hold a C-runtime lock at exit. On Windows, clears HANDLE_FLAG_INHERIT
// on stdin so grandchild processes do not inherit it.
void on_standard_input(std::function<void()> handler);

}  // namespace vml::platform
