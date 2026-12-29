#include "vml/quality_gates.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "vml/metrics.h"
#include "vml/number_format.h"
#include "vml/python_text.h"
#include "vml/results_summary.h"

namespace vml {

namespace {

using Json = nlohmann::ordered_json;

constexpr const char* no_weak_segments = "no weak segments";

// Looks up `statistic` on `summary`, falling back to `per_second` for CVVDP.
std::optional<double> statistic_of(const Json& summary, const std::string& statistic) {
    if (summary.contains(statistic)) {
        return summary_number(summary.at(statistic));
    }
    if (summary.contains("per_second") && summary.at("per_second").contains(statistic)) {
        return summary_number(summary.at("per_second").at(statistic));
    }
    return std::nullopt;
}

// Returns the best available reason why `metric` was not scored for `video`.
std::string why_not_scored(const GateVideo& video, const std::string& metric) {
    for (const auto& [key, reason] : video.failures) {
        if (key == metric) {
            return reason;
        }
    }
    if (!video.error.empty()) {
        return video.error;
    }
    return "it was not scored";
}

}  // namespace

bool GateRule::met(double score) const {
    if (std::isnan(score)) {
        return false;
    }
    return comparison == ">="   ? score >= value
           : comparison == ">"  ? score > value
           : comparison == "<=" ? score <= value
                                : score < value;
}

std::string GateRule::text() const {
    return metric + (statistic == "score" ? "" : "." + statistic) + comparison + format_general(value, 12);
}

std::vector<GateRule> read_gate_rules(const std::string& text) {
    std::vector<GateRule> rules;
    for (const std::string& part : comma_parts(ascii_lower(text))) {
        const std::size_t at = part.find_first_of("<>");
        const std::string shape = "write METRIC>=VALUE or METRIC.STATISTIC>=VALUE (>=, >, <= or <), such as vmaf>=95";
        if (at == std::string::npos || at == 0) {
            throw std::invalid_argument("invalid rule " + python_string_repr(part) + ": " + shape);
        }
        GateRule rule;
        const bool or_equal = at + 1 < part.size() && part[at + 1] == '=';
        rule.comparison = std::string(1, part[at]) + (or_equal ? "=" : "");
        const std::optional<double> value = python_float(part.substr(at + rule.comparison.size()));
        if (!value || !std::isfinite(*value)) {
            throw std::invalid_argument("invalid rule " + python_string_repr(part) + ": " + shape);
        }
        rule.value = *value;
        const std::string named(python_strip(part.substr(0, at)));
        const std::size_t dot = named.find('.');
        rule.metric = named.substr(0, dot);
        rule.statistic = dot == std::string::npos ? "score" : named.substr(dot + 1);
        if (find_metric(rule.metric) == nullptr) {
            throw std::invalid_argument("unknown metric " + rule.metric + "; choose from: " + metric_keys_text());
        }
        const std::vector<std::string>& statistics = summary_statistics();
        if (std::find(statistics.begin(), statistics.end(), rule.statistic) == statistics.end()) {
            throw std::invalid_argument("unknown statistic " + rule.statistic + " (" + rule.metric +
                                        "); choose from: " + join(statistics, ", "));
        }
        rules.push_back(std::move(rule));
    }
    if (rules.empty()) {
        throw std::invalid_argument("no rule given: write METRIC>=VALUE, such as vmaf>=95");
    }
    return rules;
}

std::vector<GateCheck> gate_checks(const GateVideo& video, const std::map<std::string, Json>& summary,
                                   const std::vector<GateRule>& rules, const SegmentEvaluation* segments,
                                   bool require_evaluated) {
    std::vector<GateCheck> checks;
    for (const GateRule& rule : rules) {
        GateCheck& check = checks.emplace_back();
        check.rule = rule.text();
        check.metric = rule.metric;
        check.statistic = rule.statistic;
        const auto not_applicable = std::find_if(video.not_applicable.begin(), video.not_applicable.end(),
                                                 [&rule](const auto& item) { return item.first == rule.metric; });
        if (not_applicable != video.not_applicable.end()) {
            check.why = not_applicable->second.why;
            if (require_evaluated) check.passed = false;
            continue;
        }
        const auto found = summary.find(rule.metric);
        if (found == summary.end() || !found->second.contains("score") || found->second.at("score").is_null()) {
            check.passed = false;
            check.why = why_not_scored(video, rule.metric);
            continue;
        }
        check.value = statistic_of(found->second, rule.statistic);
        if (!check.value) {
            check.passed = false;
            check.why = rule.metric + " has no " + rule.statistic + " here";
            continue;
        }
        check.passed = rule.met(*check.value);
    }
    if (segments != nullptr) {
        GateCheck& check = checks.emplace_back();
        check.rule = no_weak_segments;
        check.coverage = segments->coverage;
        const auto& coverage = *check.coverage;
        if (video.result == nullptr) {
            check.passed = false;
            check.why = video.error.empty() ? "it was not scored" : video.error;
        } else if (coverage.frames_evaluated == 0) {
            check.why = "no scored frames for the requested conditions";
            if (require_evaluated) check.passed = false;
        } else {
            check.value = static_cast<double>(segments->segments.size());
            check.passed = segments->segments.empty() && (!require_evaluated || coverage.left_out.empty());
        }
        if (!coverage.left_out.empty()) {
            if (!check.why.empty()) check.why += ". ";
            check.why += "Not evaluated: " + join(condition_texts(coverage.left_out), ", ");
        }
    }
    return checks;
}

bool gate_passed(const std::vector<GateCheck>& checks) {
    return std::none_of(checks.begin(), checks.end(),
                        [](const GateCheck& check) { return check.passed.has_value() && !*check.passed; });
}

std::string_view gate_evaluation(const std::vector<GateCheck>& checks) {
    bool measured = false;
    bool skipped = false;
    for (const auto& check : checks) {
        if (check.value) measured = true;
        if (!check.value || (check.coverage && !check.coverage->left_out.empty())) skipped = true;
    }
    return !measured ? "none" : skipped ? "partial" : "complete";
}

Json gate_json(const std::vector<GateCheck>& checks) {
    Json listed = Json::array();
    for (const GateCheck& check : checks) {
        Json entry{{"rule", check.rule}};
        if (!check.metric.empty()) {
            entry["metric"] = check.metric;
            entry["statistic"] = check.statistic;
        }
        if (!check.display.empty()) entry["display"] = check.display;
        if (check.coverage) add_segment_coverage(entry, *check.coverage);
        entry["value"] = check.value ? json_number(*check.value) : Json(nullptr);
        entry["passed"] = check.passed ? Json(*check.passed) : Json(nullptr);
        if (!check.why.empty()) {
            entry["why"] = check.why;
        }
        listed.push_back(std::move(entry));
    }
    return Json{{"passed", gate_passed(checks)}, {"evaluation", gate_evaluation(checks)}, {"checks", std::move(listed)}};
}

}  // namespace vml
