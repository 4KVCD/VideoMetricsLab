#include "rules.h"

#include <algorithm>
#include <regex>
#include <span>
#include <utility>

namespace vml::cli {

namespace {

using Names = std::vector<std::string_view>;

ArgumentRule only_with_options(Names arguments, Names options, std::string_view message) {
    return {RuleKind::only_with, std::move(arguments), std::move(options), {}, {}, -1, -1, message, {}};
}
ArgumentRule only_with_actions(Names arguments, Names actions, std::string_view message) {
    return {RuleKind::only_with, std::move(arguments), {}, std::move(actions), {}, -1, -1, message, {}};
}
ArgumentRule not_with_options(Names arguments, Names options, std::string_view message, std::string_view value = {}) {
    return {RuleKind::not_with, std::move(arguments), std::move(options), {}, value, -1, -1, message, {}};
}
ArgumentRule not_with_actions(Names arguments, Names actions, std::string_view message) {
    return {RuleKind::not_with, std::move(arguments), {}, std::move(actions), {}, -1, -1, message, {}};
}
ArgumentRule required_unless(std::string_view argument, Names options, std::string_view message) {
    return {RuleKind::required_unless, {argument}, std::move(options), {}, {}, -1, -1, message, {}};
}
ArgumentRule count(std::string_view argument, Names actions, int min, int max, std::string_view message) {
    return {RuleKind::count, {argument}, {}, std::move(actions), {}, min, max, message, {}};
}

// Registers options that require `--segments` (the four filter options, optional export paths, and `--fail-on-segments`).
void add_segment_rules(std::vector<ArgumentRule>& rules, bool written, bool fail_on_segments) {
    // Option/message pairs (ArgumentRule::message string_views reference these static literals).
    static constexpr std::pair<std::string_view, std::string_view> shaped[] = {
        {"--segments-all", "argument --segments-all: only with --segments, whose segments it shapes"},
        {"--segments-any", "argument --segments-any: only with --segments, whose segments it shapes"},
        {"--segment-min-frames", "argument --segment-min-frames: only with --segments, whose segments it shapes"},
        {"--segment-merge-frames", "argument --segment-merge-frames: only with --segments, whose segments it shapes"},
        {"--segments-dir", "argument --segments-dir: only with --segments, whose segments it shapes"},
        {"--segments-report", "argument --segments-report: only with --segments, whose segments it shapes"},
    };
    for (const auto& [option, message] : std::span(shaped).first(written ? 6 : 4)) {
        rules.push_back(only_with_options({option}, {"--segments"}, message));
    }
    if (fail_on_segments) {
        rules.push_back(only_with_options({"--fail-on-segments"}, {"--segments"},
                                          "argument --fail-on-segments: only with --segments, whose conditions find "
                                          "the weak segments"));
    }
}

// Registers `--stills-*` dependency rules (require `--stills`, and `--stills-from segments` requires `--segments`).
void add_stills_rules(std::vector<ArgumentRule>& rules) {
    rules.push_back(only_with_options({"--stills-from"}, {"--stills"},
                                      "argument --stills-from: only with --stills, whose stills it picks"));
    rules.push_back(only_with_options({"--stills-count"}, {"--stills"},
                                      "argument --stills-count: only with --stills, whose stills it picks"));
    ArgumentRule segments = only_with_options({"--stills-from"}, {"--segments"},
                                              "argument --stills-from: segments only with --segments, whose segments "
                                              "it takes");
    segments.value = "segments";
    rules.push_back(std::move(segments));
}

// Builds a `not_with` rule triggered when a lead value is given as a timestamp (contains `:`, `.`, or `,`).
ArgumentRule lead_as_time(Names arguments, Names options, std::string_view message) {
    ArgumentRule rule = not_with_options(std::move(arguments), std::move(options), message);
    rule.value_pattern = "[:.,]";
    return rule;
}

std::vector<ArgumentRule> compare_rules() {
    std::vector<ArgumentRule> rules{
        not_with_options({"--list"}, {"REFERENCE"},
                         "argument --list: not allowed with REFERENCE and TEST: its list gives the videos"),
        required_unless("REFERENCE", {"--batch", "--list"}, "the following arguments are required: REFERENCE"),
        // `--resolution-test` compares the reference against itself, so TEST is optional.
        required_unless("TEST", {"--batch", "--list", "--resolution-test"},
                        "the following arguments are required: TEST"),
        not_with_options({"--batch"}, {"REFERENCE"},
                         "argument --batch: not allowed with REFERENCE and TEST: its list gives the videos"),
        not_with_options({"--difference"}, {"--batch"}, "argument --difference: not allowed with argument --batch"),
    };
    add_segment_rules(rules, true, true);
    rules.push_back(only_with_options({"--require-evaluated"}, {"--require", "--fail-on-segments"},
                                      "argument --require-evaluated: only with --require or --fail-on-segments"));
    add_stills_rules(rules);
    constexpr std::string_view another_offset =
        "A start offset given as a time cannot go with another start offset: it says where the "
        "test video starts, and lining them up finds both offsets.";
    rules.push_back(lead_as_time({"--source-offset"}, {"--test-offset"}, another_offset));
    rules.push_back(lead_as_time({"--test-offset"}, {"--source-offset"}, another_offset));
    rules.push_back(lead_as_time({"--source-offset", "--test-offset"}, {"--duration", "--range", "--frames"},
                                 "A start offset given as a time cannot go with a range: it says where the test video "
                                 "starts, and lining them up sets the range. Give the offset in frames to score a "
                                 "range of your own."));
    rules.push_back(not_with_options({"--source-offset", "--test-offset"}, {"--resolution-test"},
                                     "--source-offset and --test-offset cannot be given with --resolution-test: a "
                                     "resolution test has one video, the reference."));
    rules.push_back(not_with_options({"--black-bars"}, {"--source-crop", "--test-crop"},
                                     "--black-bars cannot be given with --source-crop or --test-crop: the crops given "
                                     "are cut, and no black bars are detected."));
    rules.push_back(not_with_options(
        {"--plan"},
        {"--csv", "--frames-json", "--score-summary", "--run-dir", "--json", "--segments-dir", "--segments-report",
         "--stills", "--save-list", "--scores-csv", "--log-file", "--notify", "--controls", "--rank", "--detailed",
         "--benchmark"},
        "--plan cannot write outputs, send notifications or run scoring controls and reports (remove {option})"));
    const Names keyboard{"--controls", metric_picker.flag};
    rules.push_back(not_with_options({"--cancel-on-stdin-eof"}, keyboard,
                                     "argument {option}: keyboard input conflicts with --cancel-on-stdin-eof"));
    rules.push_back(not_with_options({"-q"}, keyboard, "argument {option}: keyboard input conflicts with --quiet"));
    rules.push_back(not_with_options({"--progress"}, keyboard,
                                     "argument {option}: keyboard input conflicts with --progress jsonl", "jsonl"));
    rules.push_back(not_with_options({"--json"}, keyboard,
                                     "argument {option}: keyboard input conflicts with --json -", "-"));
    rules.push_back(not_with_options({"--json"}, {"--rank", "--benchmark", "--detailed"},
                                     "text reports cannot share stdout with --json - (remove {option})", "-"));
    return rules;
}

std::vector<ArgumentRule> align_rules() {
    return {not_with_options({"--source-offset"}, {"--test-offset"},
                             "--source-offset and --test-offset cannot both be given: each says where the other video "
                             "starts.")};
}

std::vector<ArgumentRule> saved_rules() {
    // Score-export options valid only for `saved show` (`saved audit` also accepts `--csv`).
    const Names scores{"--frames-json", "--score-summary",   "--run-dir",      "--worst",
                       "--segments",    "--segments-report", "--segments-dir", "--stills"};
    std::vector<ArgumentRule> rules{
        count("ITEM", {"list"}, 0, 0, "list takes no ITEM (--filter narrows it)"),
        count("ITEM", {"rebuild"}, 0, 0, "rebuild takes no ITEM: it reads every saved comparison"),
        count("ITEM", {"relocate"}, 2, 2, "relocate needs two ITEMs: the folder FROM and the folder TO"),
        only_with_actions({"--dry-run"}, {"relocate"}, "argument --dry-run: only with relocate"),
        count("ITEM", {"audit"}, 0, 0, "audit takes no ITEM: it reads every saved comparison"),
        only_with_actions({"--report", "-m"}, {"audit"}, "arguments --report and --metrics: only with audit"),
        not_with_actions(scores, {"audit"}, "audit takes --report, --metrics, --filter, --json and --csv only"),
        count("ITEM", {"show", "delete"}, 1, -1,
              "{action} needs at least one ITEM: a saved comparison's ID (saved list gives them)"),
        only_with_actions({"--filter"}, {"list", "audit"}, "argument --filter: only with list and audit"),
        only_with_actions({"--csv"}, {"show", "audit"}, "the scores' options (--csv, --segments...) are show's"),
        only_with_actions(scores, {"show"}, "the scores' options (--csv, --segments...) are show's"),
        only_with_actions({"--json"}, {"list", "show", "relocate", "audit"},
                          "argument --json: only with list, show, relocate and audit"),
    };
    add_segment_rules(rules, true, false);
    add_stills_rules(rules);
    return rules;
}

std::vector<ArgumentRule> report_rules() {
    std::vector<ArgumentRule> rules;
    add_segment_rules(rules, true, false);
    add_stills_rules(rules);
    return rules;
}

std::vector<ArgumentRule> diff_rules() {
    std::vector<ArgumentRule> rules;
    add_segment_rules(rules, false, false);
    return rules;
}

std::vector<ArgumentRule> bitrate_rules() {
    return {only_with_options({"--no-adjust-start"}, {"--csv"},
                              "argument --no-adjust-start: only with --csv, whose times it sets")};
}

std::vector<ArgumentRule> settings_rules() {
    return {
        count("FILE", {"export", "import"}, -1, 1, "{action} takes one FILE"),
        only_with_actions({"--complete"}, {"export"}, "argument --complete: only with export"),
        only_with_actions({"--profiles-only"}, {"import"}, "argument --profiles-only: only with import"),
        only_with_actions({"--on-conflict"}, {"import"}, "argument --on-conflict: only with import"),
        not_with_actions({"--no-settings"}, {"import"},
                         "argument --no-settings: not with import, which writes the settings"),
    };
}

struct CommandRules {
    std::string_view command;
    std::vector<ArgumentRule> rules;
};

const std::vector<CommandRules>& all() {
    static const std::vector<CommandRules> table{
        {"compare", compare_rules()},   {"bitrate", bitrate_rules()}, {"saved", saved_rules()},
        {"report", report_rules()},     {"diff", diff_rules()},       {"align", align_rules()},
        {"settings", settings_rules()},
    };
    return table;
}

bool given_any(const GivenArguments& given, const Names& names) {
    return std::any_of(names.begin(), names.end(), [&given](std::string_view name) { return given.contains(name); });
}

bool action_in(std::string_view action, const Names& actions) {
    return std::find(actions.begin(), actions.end(), action) != actions.end();
}

// Returns true if any argument in `rule.arguments` was provided (matching `value` / `value_pattern` on its last occurrence).
bool subject_given(const ArgumentRule& rule, const GivenArguments& given) {
    for (const std::string_view name : rule.arguments) {
        const auto found = given.find(name);
        if (found == given.end()) {
            continue;
        }
        // Repeated options use their last provided value.
        const std::string* last = found->second.empty() ? nullptr : &found->second.back();
        const bool value = rule.value.empty() || (last != nullptr && *last == rule.value);
        const bool pattern = rule.value_pattern.empty() ||
                             (last != nullptr && std::regex_search(*last, std::regex(std::string(rule.value_pattern))));
        if (value && pattern) {
            return true;
        }
    }
    return false;
}

bool breaks(const ArgumentRule& rule, const GivenArguments& given, std::string_view action) {
    switch (rule.kind) {
    case RuleKind::only_with:
        return subject_given(rule, given) && !given_any(given, rule.options) && !action_in(action, rule.actions);
    case RuleKind::not_with:
        return subject_given(rule, given) && (given_any(given, rule.options) || action_in(action, rule.actions));
    case RuleKind::required_unless:
        return !given_any(given, rule.arguments) && !given_any(given, rule.options);
    case RuleKind::count: {
        if (!action_in(action, rule.actions)) {
            return false;
        }
        const auto found = given.find(rule.arguments.front());
        const int values = found == given.end() ? 0 : static_cast<int>(found->second.size());
        return (rule.min >= 0 && values < rule.min) || (rule.max >= 0 && values > rule.max);
    }
    }
    return false;
}

}  // namespace

std::string_view rule_kind_name(RuleKind kind) {
    switch (kind) {
    case RuleKind::only_with:
        return "only_with";
    case RuleKind::not_with:
        return "not_with";
    case RuleKind::required_unless:
        return "required_unless";
    case RuleKind::count:
        return "count";
    }
    return "";
}

std::span<const ArgumentRule> rules_of(std::string_view command) {
    for (const CommandRules& each : all()) {
        if (each.command == command) {
            return each.rules;
        }
    }
    return {};
}

std::optional<std::string> broken_rule(std::string_view command, const GivenArguments& given, std::string_view action) {
    const std::span<const ArgumentRule> rules = rules_of(command);
    for (const ArgumentRule& rule : rules) {
        if (!breaks(rule, given, action)) {
            continue;
        }
        if (rule.kind == RuleKind::required_unless) {
            std::string missing;
            for (const ArgumentRule& other : rules) {
                if (other.kind == RuleKind::required_unless && breaks(other, given, action)) {
                    missing += (missing.empty() ? "" : ", ") + std::string(other.arguments.front());
                }
            }
            return "the following arguments are required: " + missing;
        }
        std::string message(rule.message);
        if (const std::size_t at = message.find("{action}"); at != std::string::npos) {
            message.replace(at, 8, action);
        }
        if (const auto at = message.find("{option}"); at != std::string::npos) {
            for (const auto option : rule.options) {
                if (given.contains(option)) {
                    message.replace(at, 8, option);
                    break;
                }
            }
        }
        return message;
    }
    return std::nullopt;
}

}  // namespace vml::cli
