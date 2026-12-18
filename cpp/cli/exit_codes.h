// Single source of truth for per-command CLI exit codes and precedence rules.
// Appended to `--help`, exported by `describe`, and verified against docs by
// describe_test. Numeric constants live in arguments.h.
#pragma once

#include <span>
#include <string>
#include <string_view>

namespace vml::cli {

struct ExitCodeFact {
    int code;
    std::string_view when;
};

struct CommandExitCodes {
    std::string_view command;
    std::span<const ExitCodeFact> codes;  // Ordered ascending by numeric exit code.
    // Tie-breaking precedence when multiple conditions apply (e.g. "130, then 124, 4, 1, 3"),
    // or empty if only a single non-zero code is possible.
    std::string_view first;
};

// Global pre-command checks evaluated before any subcommand's own precedence
// (exported by `describe` and checked by describe_test).
inline constexpr std::string_view exit_codes_order_before =
    "invalid CLI syntax or arguments (2: unknown option, bad value, or conflicting options), then an unreadable "
    "--settings file (4), then an output path colliding with an input or another output (2)";

// Returns exit code definitions for all commands in top-level help order.
std::span<const CommandExitCodes> exit_codes();

// Returns exit code definitions for `command`; throws std::invalid_argument if unknown.
const CommandExitCodes& exit_codes_of(std::string_view command);

// Formats the "exit codes:" footer appended to `<command> --help`.
std::string exit_codes_help(std::string_view command);

}  // namespace vml::cli
