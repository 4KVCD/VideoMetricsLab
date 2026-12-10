// The command line's reading of its strings (arguments.h):
//
// Read as Python's argparse reads them, which the scripts people have rely
// on: the same option strings (abbreviations, --option=value, -mVALUE, -qv),
// arguments ("--", negative numbers), order of reading and of errors, and
// messages.
// Private to vml_cli.
#pragma once

#include <functional>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "rules.h"
#include "vml/python_text.h"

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

// What an argument is called and takes: what describe says of it.
struct Argument {
    // Its option strings ("-m", "--metrics"), or a positional's one name.
    std::vector<std::string> names;
    bool positional = false;
    Nargs nargs = Nargs::one;
    bool required = false;
    bool hidden = false;      // taken, but left out of the help on purpose (an old option kept for scripts)
    bool repeatable = false;  // an option given more than once keeps each value (not the last alone)
    // The words it takes: its action refuses any other, naming these; empty for any value.
    std::vector<std::string> choices;

    // Its name in messages: "-m/--metrics", or "REFERENCE".
    std::string name() const { return join(names, "/"); }
    bool takes_value() const { return !positional && nargs == Nargs::one; }  // an option that is not a flag
};

struct Action : Argument {
    // Converts the action's strings, checks them, and keeps the value.
    // Throws ArgumentError.
    std::function<void(const std::vector<std::string>&)> take;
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
            if (!action.positional && action.names.front() == name) {
                return &action;
            }
        }
        return nullptr;
    }
};

// Reads `strings` with `parser`, as argparse's parse_known_args does, and
// returns the strings that are none of its. Throws ArgumentError, and
// Printed (from a help or version action).
std::vector<std::string> parse_known(const Parser& parser, const std::vector<std::string>& strings,
                                     GivenArguments* given = nullptr);

// The value the last `option` among `strings` has, as parse_known reads
// options, even where the rest does not parse; nothing where it has none.
std::optional<std::string> last_value(const Parser& parser, const std::vector<std::string>& strings,
                                      const std::string& option);

}  // namespace vml::cli::argparse
