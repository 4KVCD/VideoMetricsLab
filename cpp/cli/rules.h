// Declarative post-parse CLI validation rules (shared by parse_arguments() and
// `describe` JSON output). Covers option dependencies, incompatibilities,
// conditional requirements, and per-action positional counts; mutually exclusive
// pairs and one-required groups live on argparse::Parser, while value-level
// checks stay in each option's parser action.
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
    only_with,        // Fails if `arguments` was given without any of `options` or matching `actions`.
    not_with,         // Fails if `arguments` was given together with any of `options` or matching `actions`.
    required_unless,  // Fails if `arguments` is missing and none of `options` was given.
    count,            // Fails if `arguments` value count is outside [min, max] for matching `actions`.
};

struct ArgumentRule {
    RuleKind kind;
    // Target argument(s), identified by first flag name or positional name.
    std::vector<std::string_view> arguments;
    std::vector<std::string_view> options;  // Related option/positional names.
    std::vector<std::string_view> actions;  // Matching subcommand actions (for `saved` and `settings`).
    // Optional exact value match (tested against the last value given, e.g. "--stills-from segments").
    std::string_view value;
    int min = -1;  // Minimum count for RuleKind::count (-1 = unbounded).
    int max = -1;  // Maximum count for RuleKind::count (-1 = unbounded).
    // Error text printed after "error: " ("{action}" is the active action, "{option}" the first related flag given).
    std::string_view message;
    // Optional ECMAScript regex matched against the last value given (e.g. "[:.,]" for time leads).
    std::string_view value_pattern;
};

// A whole metric argument can enable a flag as well as setting the initial selection.
struct FlagAlias {
    const char* argument;
    const char* value;
    const char* flag;
};
inline constexpr FlagAlias metric_picker{"-m", "select", "--interactive"};

// Map from first flag name (or positional name) to the raw values parsed for it.
using GivenArguments = std::map<std::string, std::vector<std::string>, std::less<>>;

std::string_view rule_kind_name(RuleKind kind);

// Returns all post-parse rules for `command` in evaluation order (empty if none).
std::span<const ArgumentRule> rules_of(std::string_view command);

// Evaluates `command`'s rules against `given` and `action`, returning the first
// violation message (combining multiple missing required positionals like
// argparse: "the following arguments are required: REFERENCE, TEST") or std::nullopt.
std::optional<std::string> broken_rule(std::string_view command, const GivenArguments& given, std::string_view action);

}  // namespace vml::cli
