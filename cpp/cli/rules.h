// The rules each command checks once its parser has read the arguments: an
// option only with another or only with some actions, an option not with
// another or not with an action, a positional required unless an option
// gives it, and how many items an action takes. The one place they are said:
// parse_arguments checks them in this order, and describe gives them as JSON
// (docs/schemas/describe.schema.json). Rules the parser checks itself (the
// options that cannot be given together, those of which one must be) are
// the parser's; checks of a value (--name's fields, an empty --out) stay
// where the value is read.
#pragma once

#include <functional>
#include <map>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace vml::cli {

enum class RuleKind {
    only_with,        // `arguments` given, but none of `options` given and the action is none of `actions`
    not_with,         // `arguments` given with one of `options`, or with the action one of `actions`
    required_unless,  // `arguments` not given, and none of `options` given
    count,            // with the action one of `actions`, the values of `arguments` are fewer than min or more than max
};

struct ArgumentRule {
    RuleKind kind;
    // The arguments it is about, by their first option string or a positional's name.
    std::vector<std::string_view> arguments;
    std::vector<std::string_view> options;  // options (or positionals), by the same names
    std::vector<std::string_view> actions;  // the command's action (saved's, settings')
    // The rule is about this value of the argument alone (--stills-from segments), the last given.
    std::string_view value;
    int min = -1;  // count: the fewest and most values; -1 for no bound
    int max = -1;
    // What the command says after "error: "; "{action}" is the action given.
    std::string_view message;
    // The rule is about the argument's values in which this regular expression (ECMAScript) finds a match, the
    // last given: a lead given as a time ("[:.,]").
    std::string_view value_pattern;
};

// The arguments a command was given: each by its first option string or a
// positional's name, with the values given to it (none for a flag). A
// positional read with no value is not given.
using GivenArguments = std::map<std::string, std::vector<std::string>, std::less<>>;

std::string_view rule_kind_name(RuleKind kind);

// `command`'s rules, in the order they are checked; none for a command that
// has none.
std::span<const ArgumentRule> rules_of(std::string_view command);

// What the first rule of `command`'s that `given` breaks says, or nothing.
// Required positionals missing together are named together, as argparse
// names them ("the following arguments are required: REFERENCE, TEST").
std::optional<std::string> broken_rule(std::string_view command, const GivenArguments& given, std::string_view action);

}  // namespace vml::cli
