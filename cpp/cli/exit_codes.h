// Each command's exit codes and when each is given: the one place they are
// said. Each command's help ends with them ("exit codes: ..."), describe
// gives them as JSON, and docs/USER_GUIDE.md's table of them is held to them
// (describe_test). The codes themselves are arguments.h's (exit_ok ...).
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
    std::span<const ExitCodeFact> codes;  // in order of their numbers
    // Which is given where more than one applies, as the code decides it: a
    // ranking ("130, then 124, 4, 1, 3"), or the order it finds them in where
    // it stops at the first; empty where it gives only one.
    std::string_view first;
};

// What every command finds before its own order (CommandExitCodes::first):
// the parse comes before the --settings file is read (main), and the
// output check (output_files_refusal) before the command's own checks.
// describe gives it, and the user guide says it (describe_test).
inline constexpr std::string_view exit_codes_order_before =
    "a command that does not parse (2: an option or value it does not take, or one of its rules broken), then the "
    "--settings file not read, for a command that takes one (4), then an output that names one of its inputs or "
    "another output (2)";

// Every command's, in the top help's order.
std::span<const CommandExitCodes> exit_codes();

// `command`'s; throws std::invalid_argument for a command that is not one.
const CommandExitCodes& exit_codes_of(std::string_view command);

// `command`'s as its help ends with them: "exit codes:", a code a line, then
// that an error it does not expect is 1, and which is given where more than
// one applies.
std::string exit_codes_help(std::string_view command);

}  // namespace vml::cli
