// The command line's reading of its strings (arguments.h):
//
// A port of what Python's argparse does with the parsers in
// vmaf_app/cli.py: the same reading of option strings (abbreviations,
// --option=value, -mVALUE, -qv), of arguments ("--", negative numbers),
// the same order of reading and of errors, and the same messages.
// Private to vml_cli.
#pragma once

#include <functional>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "rules.h"

namespace vml::cli::argparse {

// A wrong command line: argparse's ArgumentError. The message is what
// follows "error: ".
struct ArgumentError {
    std::string message;
};

// Help or the version, to be printed (the program then exits with 0).
struct Printed {
    std::string text;
};

// How many strings an action takes (argparse's nargs).
enum class Nargs {
    none,         // a flag
    one,          // a value
    one_or_more,  // a positional's list
    command,      // a command and the strings after it, for its own parser
};

struct Action {
    std::vector<std::string> option_strings;  // empty for a positional
    std::string metavar;                      // a positional's name
    Nargs nargs;
    bool required = false;
    // Converts the action's strings, checks them, and keeps the value.
    // Throws ArgumentError.
    std::function<void(const std::vector<std::string>&)> take;
    bool hidden = false;  // taken, but left out of the usage and the help on purpose
    bool repeatable = false;  // an option given more than once keeps each value (not the last alone)

    // Its name in messages: "-m/--metrics", or "REFERENCE".
    std::string name() const {
        if (option_strings.empty()) {
            return metavar;
        }
        std::string joined;
        for (const std::string& option : option_strings) {
            joined += (joined.empty() ? "" : "/") + option;
        }
        return joined;
    }
};

struct Parser {
    std::vector<Action> actions;  // in the order they were added
    // Pairs of options that cannot be given together, by their first
    // option strings.
    std::vector<std::pair<std::string, std::string>> exclusive;
    // Sets of options of which one must be given, checked after the required
    // arguments ("one of the arguments --at --at-file is required").
    std::vector<std::vector<std::string>> one_required;

    const Action* option(const std::string& name) const {
        for (const Action& action : actions) {
            if (!action.option_strings.empty() && action.option_strings.front() == name) {
                return &action;
            }
        }
        return nullptr;
    }
};

// One reading of an option string (argparse's option tuple): its action
// (nullptr: no such option), the option string it was read as, and an
// argument given in the same string.
struct OptionTuple {
    const Action* action;
    std::string option_string;
    std::optional<std::string> separator;  // "=", "" or none
    std::optional<std::string> explicit_argument;
};

using OptionStrings = std::vector<std::pair<std::string, const Action*>>;  // in the order they were added

// argparse's _parse_optional: how a string is read, as one or more options,
// or nothing for an argument.
std::optional<std::vector<OptionTuple>> parse_optional(const OptionStrings& options, const std::string& text);

// Reads `strings` with `parser`, as argparse's parse_known_args does, and
// returns the strings that are none of its. Throws ArgumentError, and
// Printed (from a help or version action).
std::vector<std::string> parse_known(const Parser& parser, const std::vector<std::string>& strings,
                                     GivenArguments* given = nullptr);

}  // namespace vml::cli::argparse
