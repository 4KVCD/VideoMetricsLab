// Python argparse-compatible CLI argument parser (internal to vml_cli).
// Supports unambiguous long-option abbreviations, `--option=value`, `-mVALUE`,
// bundled short flags (`-qv`), `--` separator, negative numbers, and matching
// error ordering and messages for script compatibility.
#pragma once

#include <functional>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "rules.h"
#include "vml/python_text.h"

namespace vml::cli::argparse {

// Parse failure (equivalent to Python argparse.ArgumentError); `message` follows "error: ".
struct ArgumentError {
    std::string message;
};

// Early-exit output for `--help` or `--version` (caller prints and exits 0).
struct Printed {
    std::string text;
};

// Argument arity (matching Python argparse `nargs`).
enum class Nargs {
    none,         // Boolean flag (0 values).
    one,          // Single value.
    one_or_more,  // Positional list (`+`).
    command,      // Subcommand name plus all remaining tokens for its parser.
};

// Metadata describing one option or positional argument (also exposed via `describe`).
struct Argument {
    // Option flags (e.g. {"-m", "--metrics"}) or a single positional name.
    std::vector<std::string> names;
    bool positional = false;
    Nargs nargs = Nargs::one;
    bool required = false;
    bool hidden = false;      // Accepted for backward compatibility, omitted from --help.
    bool repeatable = false;  // Accumulates values across repeated occurrences instead of overwriting.
    // Allowed enum values (empty means any string is accepted).
    std::vector<std::string> choices;

    // Display name for error messages (e.g. "-m/--metrics" or "REFERENCE").
    std::string name() const { return join(names, "/"); }
    bool takes_value() const { return !positional && nargs == Nargs::one; }  // Value-taking option (not a flag).
};

struct Action : Argument {
    // Validates, converts, and stores parsed string(s). Throws ArgumentError on invalid input.
    std::function<void(const std::vector<std::string>&)> take;
};

struct Parser {
    std::vector<Action> actions;  // Stored in registration order.
    // Mutually exclusive option pairs, identified by each option's first flag name.
    std::vector<std::pair<std::string, std::string>> exclusive;
    // Option groups requiring at least one member (checked after required args,
    // e.g. "one of the arguments --at --at-file is required").
    std::vector<std::vector<std::string>> one_required;

    const Action* option(const std::string& name) const {
        for (const Action& action : actions) {
            if (!action.positional && action.names.front() == name) {
                return &action;
            }
        }
        return nullptr;
    }
};

// Parses `strings` like Python's parse_known_args(), returning unrecognized
// tokens. Throws ArgumentError on invalid usage or Printed on --help/--version.
std::vector<std::string> parse_known(const Parser& parser, const std::vector<std::string>& strings,
                                     GivenArguments* given = nullptr);

// Scans `strings` for the last value passed to `option` even if other tokens
// fail to parse; returns std::nullopt if `option` was not given.
std::optional<std::string> last_value(const Parser& parser, const std::vector<std::string>& strings,
                                      const std::string& option);

}  // namespace vml::cli::argparse
