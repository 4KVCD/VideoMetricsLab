#include "argument_parser.h"

#include <algorithm>
#include <cctype>
#include <functional>
#include <map>
#include <set>

#include "rules.h"
#include "vml/append.h"
#include "vml/python_text.h"

namespace vml::cli::argparse {

namespace {

// Candidate interpretation of an option token (Python argparse option tuple).
// `action` is nullptr for unrecognized options.
struct OptionTuple {
    const Action* action;
    std::string option_string;
    std::optional<std::string> separator;  // "=", "", or std::nullopt.
    std::optional<std::string> explicit_argument;
};

using OptionStrings = std::vector<std::pair<std::string, const Action*>>;  // Registration order.

const Action* exact_option(const OptionStrings& options, const std::string& text) {
    for (const auto& [option, action] : options) {
        if (option == text) {
            return action;
        }
    }
    return nullptr;
}

// Mirrors Python argparse._get_option_tuples: matches unambiguous prefixes or
// short options with attached arguments (e.g. `-mvmaf`).
std::vector<OptionTuple> option_tuples(const OptionStrings& options, const std::string& text) {
    std::vector<OptionTuple> found;
    const std::size_t equals = text.find('=');
    const std::string prefix = text.substr(0, equals);
    const std::optional<std::string> separator =
        equals == std::string::npos ? std::nullopt : std::optional<std::string>("=");
    const std::optional<std::string> explicit_argument =
        equals == std::string::npos ? std::nullopt : std::optional(text.substr(equals + 1));
    if (text[1] == '-') {
        // Long options only split at '='.
        for (const auto& [option, action] : options) {
            if (option.starts_with(prefix)) {
                found.push_back({action, option, separator, explicit_argument});
            }
        }
        return found;
    }
    // Short options may attach their value directly (e.g. `-mvmaf`).
    const std::string short_prefix = text.substr(0, 2);
    for (const auto& [option, action] : options) {
        if (option == short_prefix) {
            found.push_back({action, option, "", text.substr(2)});
        } else if (option.starts_with(prefix)) {
            found.push_back({action, option, separator, explicit_argument});
        }
    }
    return found;
}

// Mirrors Python argparse._parse_optional: classifies `text` as candidate
// option tuple(s), or std::nullopt if it is a positional argument value.
std::optional<std::vector<OptionTuple>> parse_optional(const OptionStrings& options, const std::string& text) {
    if (text.empty() || text[0] != '-') {
        return std::nullopt;
    }
    if (const Action* action = exact_option(options, text)) {
        return std::vector<OptionTuple>{{action, text, std::nullopt, std::nullopt}};
    }
    if (text.size() == 1) {
        return std::nullopt;  // Lone "-" is a positional value (e.g. stdout).
    }
    if (const std::size_t equals = text.find('='); equals != std::string::npos) {
        if (const Action* action = exact_option(options, text.substr(0, equals))) {
            return std::vector<OptionTuple>{{action, text.substr(0, equals), "=", text.substr(equals + 1)}};
        }
    }
    if (std::vector<OptionTuple> found = option_tuples(options, text); !found.empty()) {
        return found;
    }
    // Treat negative numbers as positional arguments (no option starts with a digit).
    if (text.size() >= 2 && (std::isdigit(static_cast<unsigned char>(text[1])) ||
                             (text[1] == '.' && text.size() >= 3 && std::isdigit(static_cast<unsigned char>(text[2]))))) {
        return std::nullopt;
    }
    if (text.find(' ') != std::string::npos) {
        return std::nullopt;
    }
    return std::vector<OptionTuple>{{nullptr, text, std::nullopt, std::nullopt}};
}

// Greedily assigns token counts from `pattern` starting at `at` to `positionals`
// (matching argparse regexes: `-*A-*` for one, `-*A[A-]*` for one_or_more,
// `-*A[-AO]*` for command). Returns std::nullopt if no full match exists.
std::optional<std::vector<std::size_t>> match_positionals(const std::vector<const Action*>& positionals,
                                                          std::size_t first, const std::string& pattern,
                                                          std::size_t at) {
    if (first == positionals.size()) {
        return std::vector<std::size_t>{};
    }
    std::size_t end = at;
    while (end < pattern.size() && pattern[end] == '-') {
        ++end;
    }
    if (end >= pattern.size() || pattern[end] != 'A') {
        return std::nullopt;
    }
    ++end;
    const Nargs nargs = positionals[first]->nargs;
    const auto in_tail = [nargs](char c) {
        return c == '-' || (nargs != Nargs::one && c == 'A') || (nargs == Nargs::command && c == 'O');
    };
    std::size_t longest = end;
    while (longest < pattern.size() && in_tail(pattern[longest])) {
        ++longest;
    }
    // Greedy backtracking: take the longest prefix that lets remaining positionals match.
    for (std::size_t stop = longest + 1; stop-- > end;) {
        if (auto rest = match_positionals(positionals, first + 1, pattern, stop)) {
            rest->insert(rest->begin(), stop - at);
            return rest;
        }
    }
    return std::nullopt;
}

// Stateful parser implementing Python argparse._parse_known_args.
class ArgumentReader {
public:
    ArgumentReader(const Parser& parser, const std::vector<std::string>& strings, GivenArguments* given);

    // Parses known arguments and returns unrecognized tokens. Throws ArgumentError or Printed.
    std::vector<std::string> read();

    // Implements last_value() (argument_parser.h).
    std::optional<std::string> last_value(const std::string& option) const;

private:
    void take_action(const Action& action, const std::vector<std::string>& values);
    std::size_t consume_optional(std::size_t start);
    std::size_t consume_positionals(std::size_t start);
    void check_required() const;

    const Parser& parser_;
    const std::vector<std::string>& strings_;
    OptionStrings options_;
    std::vector<const Action*> positionals_;  // Remaining unconsumed positionals.
    // Token classification string: 'O' = option, 'A' = argument, '-' = "--" separator.
    std::string pattern_;
    std::map<std::size_t, std::vector<OptionTuple>> option_at_;
    std::set<const Action*> seen_;
    std::vector<std::string> extras_;
    GivenArguments* given_;  // Optional map recording parsed values by first flag/positional name.
};

ArgumentReader::ArgumentReader(const Parser& parser, const std::vector<std::string>& strings, GivenArguments* given)
    : parser_(parser), strings_(strings), given_(given) {
    for (const Action& action : parser.actions) {
        if (action.positional) {
            positionals_.push_back(&action);
            continue;
        }
        for (const std::string& option : action.names) {
            options_.emplace_back(option, &action);
        }
    }
    for (std::size_t i = 0; i < strings.size(); ++i) {
        if (strings[i] == "--") {
            pattern_ += '-';
            pattern_.append(strings.size() - i - 1, 'A');
            break;
        }
        if (std::optional<std::vector<OptionTuple>> tuples = parse_optional(options_, strings[i])) {
            option_at_[i] = std::move(*tuples);
            pattern_ += 'O';
        } else {
            pattern_ += 'A';
        }
    }
}

std::optional<std::string> ArgumentReader::last_value(const std::string& option) const {
    const Action* const asked = parser_.option(option);
    std::optional<std::string> value;
    for (const auto& [at, tuples] : option_at_) {
        if (tuples.size() != 1 || tuples.front().action != asked) {
            continue;  // Unrelated option or ambiguous prefix.
        }
        value = tuples.front().explicit_argument;
        if (!value && at + 1 < pattern_.size() && pattern_[at + 1] == 'A') {
            value = strings_[at + 1];
        }
    }
    return value;
}

std::vector<std::string> ArgumentReader::read() {
    // Alternate consuming positionals and options until past the last option.
    std::size_t start = 0;
    if (!option_at_.empty()) {
        const std::size_t last_option = option_at_.rbegin()->first;
        while (start <= last_option) {
            std::size_t next_option = start;
            while (next_option <= last_option && !option_at_.contains(next_option)) {
                ++next_option;
            }
            if (start != next_option) {
                const std::size_t end = consume_positionals(start);
                const bool moved = end > start;
                start = end;
                if (moved) {
                    continue;
                }
            }
            if (!option_at_.contains(start)) {
                extras_.insert(extras_.end(), strings_.begin() + start, strings_.begin() + next_option);
                start = next_option;
            }
            start = consume_optional(start);
        }
    }
    const std::size_t stop = consume_positionals(start);
    extras_.insert(extras_.end(), strings_.begin() + stop, strings_.end());
    check_required();
    return std::move(extras_);
}

// Invokes `action` with `values` and enforces mutually exclusive option pairs.
void ArgumentReader::take_action(const Action& action, const std::vector<std::string>& values) {
    seen_.insert(&action);
    action.take(values);
    // Record parsed values under the first name; skip empty positionals.
    if (given_ != nullptr && (!action.positional || !values.empty())) {
        append((*given_)[action.names.front()], values);
    }
    for (const auto& [a, b] : parser_.exclusive) {
        const Action* first = parser_.option(a);
        const Action* second = parser_.option(b);
        if (first == nullptr || second == nullptr) {  // Programming error: invalid exclusive pair.
            throw std::logic_error("exclusive options not by their first spelling: " + a + ", " + b);
        }
        const Action* other = &action == first ? second : &action == second ? first : nullptr;
        if (other != nullptr && seen_.contains(other)) {
            throw ArgumentError{"argument " + action.name() + ": not allowed with argument " + other->name()};
        }
    }
}

// Consumes the option at `start` (including bundled short flags like `-qv`)
// and returns the index of the next unconsumed token.
std::size_t ArgumentReader::consume_optional(std::size_t start) {
    const std::vector<OptionTuple>& tuples = option_at_.at(start);
    if (tuples.size() > 1) {
        std::string matches;
        for (const OptionTuple& tuple : tuples) {
            matches += (matches.empty() ? "" : ", ") + tuple.option_string;
        }
        throw ArgumentError{"ambiguous option: " + strings_[start] + " could match " + matches};
    }
    OptionTuple tuple = tuples.front();
    std::vector<std::pair<const Action*, std::vector<std::string>>> taken;
    std::size_t stop = start + 1;
    while (true) {
        if (tuple.action == nullptr) {
            extras_.push_back(strings_[start]);
            return start + 1;
        }
        const Action& action = *tuple.action;
        if (!tuple.explicit_argument) {
            // Consume the next token as the option's value if it is an argument.
            std::vector<std::string> values;
            if (action.nargs == Nargs::one) {
                if (start + 1 >= pattern_.size() || pattern_[start + 1] != 'A') {
                    throw ArgumentError{"argument " + action.name() + ": expected one argument"};
                }
                values.push_back(strings_[start + 1]);
            }
            stop = start + 1 + values.size();
            taken.emplace_back(&action, std::move(values));
            break;
        }
        const std::string argument = *tuple.explicit_argument;
        if (action.nargs == Nargs::one) {
            taken.emplace_back(&action, std::vector<std::string>{argument});
            break;
        }
        // Unpack bundled short flags (e.g. `-qv` -> `-q -v`).
        if (tuple.option_string[1] == '-' || argument.empty() || (tuple.separator && !tuple.separator->empty()) ||
            argument[0] == '-') {
            throw ArgumentError{"argument " + action.name() + ": ignored explicit argument " + python_string_repr(argument)};
        }
        taken.emplace_back(&action, std::vector<std::string>{});
        const std::string next = std::string("-") + argument[0];
        if (const Action* other = exact_option(options_, next)) {
            const std::string rest = argument.substr(1);
            tuple = {other, next, std::nullopt, std::nullopt};
            if (!rest.empty()) {
                tuple.separator = rest[0] == '=' ? "=" : "";
                tuple.explicit_argument = rest[0] == '=' ? rest.substr(1) : rest;
            }
        } else {
            extras_.push_back("-" + argument);
            break;
        }
    }
    for (const auto& [action, values] : taken) {
        take_action(*action, values);
    }
    return stop;
}

// Consumes the longest leading prefix of remaining positionals that matches
// `pattern_` starting at `start`, returning the next token index.
std::size_t ArgumentReader::consume_positionals(std::size_t start) {
    std::vector<std::size_t> counts;
    for (std::size_t matched = positionals_.size(); matched > 0; --matched) {
        const std::vector<const Action*> some(positionals_.begin(), positionals_.begin() + matched);
        if (std::optional<std::vector<std::size_t>> found = match_positionals(some, 0, pattern_, start)) {
            counts = std::move(*found);
            break;
        }
    }
    for (std::size_t i = 0; i < counts.size(); ++i) {
        std::vector<std::string> values(strings_.begin() + start, strings_.begin() + start + counts[i]);
        // Strip the "--" separator token itself from positional values.
        const std::size_t dash = pattern_.find('-', start);
        if (positionals_[i]->nargs == Nargs::command ? pattern_[start] == '-' : dash < start + counts[i]) {
            values.erase(std::find(values.begin(), values.end(), "--"));
        }
        start += counts[i];
        take_action(*positionals_[i], values);
    }
    positionals_.erase(positionals_.begin(), positionals_.begin() + counts.size());
    return start;
}

// Validates all required arguments and one_required option groups.
void ArgumentReader::check_required() const {
    std::string missing;
    for (const Action& action : parser_.actions) {
        if (action.required && !seen_.contains(&action)) {
            missing += (missing.empty() ? "" : ", ") + action.name();
        }
    }
    if (!missing.empty()) {
        throw ArgumentError{"the following arguments are required: " + missing};
    }
    for (const std::vector<std::string>& set : parser_.one_required) {
        const bool given = std::any_of(set.begin(), set.end(), [this](const std::string& name) {
            const Action* action = parser_.option(name);
            return action != nullptr && seen_.contains(action);
        });
        if (!given) {
            throw ArgumentError{"one of the arguments " + join(set, " ") + " is required"};
        }
    }
}

}  // namespace

std::vector<std::string> parse_known(const Parser& parser, const std::vector<std::string>& strings,
                                     GivenArguments* given) {
    return ArgumentReader(parser, strings, given).read();
}

std::optional<std::string> last_value(const Parser& parser, const std::vector<std::string>& strings,
                                      const std::string& option) {
    return ArgumentReader(parser, strings, nullptr).last_value(option);
}

}  // namespace vml::cli::argparse
