#include "vml/encoding_loop.h"

#include <algorithm>
#include <cmath>
#include <map>
#include <numeric>
#include <optional>
#include <utility>

#include "vml/append.h"
#include "vml/bd_rate.h"
#include "vml/metrics.h"
#include "vml/number_format.h"
#include "vml/platform/system.h"
#include "vml/python_text.h"
#include "vml/results_summary.h"
#include "vml/text_table.h"

namespace vml {

namespace {

using Json = nlohmann::ordered_json;

Json number_or_null(const std::optional<double>& value) { return value ? Json(*value) : Json(nullptr); }

// Single encode point on the RD curve.
struct TargetPoint {
    double setting = 0;
    double kbps = 0;
    double score = 0;
};

// Maps BdRateGap to its stable JSON `why_code`.
const char* gap_code(BdRateGap gap) {
    switch (gap) {
        case BdRateGap::too_few_points:
            return "too_few_encodes";
        case BdRateGap::tied_scores:
            return "tied_scores";
        default:
            return "bad_number";
    }
}

struct TargetSequence {
    std::string name;
    std::vector<TargetPoint> points;
};

Json point_json(const TargetPoint& point) {
    return Json{{"setting", point.setting}, {"kbps", point.kbps}, {"score", point.score}};
}

}  // namespace

TargetAnswers target_answers(const TargetQuestion& question, const RateTable& table) {
    TargetAnswers answers;
    const bool by_rate = question.by == "kbps";
    std::map<std::string, TargetSequence> sequences;
    std::map<std::string, std::size_t> unscored;
    std::map<std::string, std::size_t> unset;
    for (const RateTable::Encode& encode : table.encodes) {
        if (question.sequence && encode.sequence != *question.sequence) {
            continue;
        }
        TargetSequence& sequence = sequences[encode.sequence];
        sequence.name = encode.sequence;
        const auto score = encode.scores.find(question.metric);
        if (score == encode.scores.end() || !score->second) {
            ++unscored[encode.sequence];
            continue;
        }
        std::optional<double> setting = encode.kbps;
        if (!by_rate) {
            const auto cell = encode.text.find(question.by);
            setting = cell == encode.text.end() ? std::nullopt : python_float(cell->second);
            if (!setting) {
                ++unset[encode.sequence];
                continue;
            }
        }
        sequence.points.push_back({*setting, encode.kbps, *score->second});
    }
    for (const auto& [name, count] : unscored) {
        answers.warnings.push_back(name + ": " + std::to_string(count) + " encode(s) without a " + question.metric +
                                   " " + question.stat + " left out");
    }
    for (const auto& [name, count] : unset) {
        answers.warnings.push_back(name + ": " + std::to_string(count) + " encode(s) without a number in " +
                                   question.by + " left out");
    }
    const MetricDefinition& metric = metric_definition(question.metric);
    const int decimals = by_rate ? 1 : 2;
    const auto point_text = [&](const TargetPoint& point) {
        return format_fixed(point.setting, decimals) + " (" + metric.format_value(point.score) + ")";
    };
    Json entries = Json::array();
    std::vector<std::vector<std::string>> rows{{"sequence", question.by, "encodes", "from"}};
    for (auto& [name, sequence] : sequences) {
        std::vector<SettingPoint> curve;
        for (const TargetPoint& point : sequence.points) {
            curve.push_back({point.setting, point.score});
        }
        const TargetResult result = setting_for_score(curve, question.value, by_rate);
        answers.all_answered = answers.all_answered && result.setting.has_value();
        Json entry{{"sequence", name},
                   {"encodes", sequence.points.size()},
                   {"setting", number_or_null(result.setting)},
                   {"extrapolated", result.extrapolated}};
        std::string from;
        if (result.bracket) {
            const TargetPoint& low = sequence.points[result.bracket->first];
            const TargetPoint& high = sequence.points[result.bracket->second];
            entry["bracket"] = Json::array({point_json(low), point_json(high)});
            from = result.bracket->first == result.bracket->second ? "an encode's"
                   : result.extrapolated ? "extrapolated from " + point_text(low) + " and " + point_text(high)
                                         : point_text(low) + " to " + point_text(high);
        } else {
            entry["bracket"] = nullptr;
            from = bd_rate_gap_text(result.gap);
        }
        entry["why"] = result.setting ? Json(nullptr) : Json(bd_rate_gap_text(result.gap));
        entry["why_code"] = result.setting ? Json(nullptr) : Json(gap_code(result.gap));
        entries.push_back(std::move(entry));
        rows.push_back({name, result.setting ? format_fixed(*result.setting, decimals) : "n/a",
                        std::to_string(sequence.points.size()), from});
    }
    answers.document = document_head(target_format);
    answers.document["method"] = "pchip";
    answers.document["files"] = question.scores;
    answers.document["metric"] = question.metric;
    answers.document["stat"] = question.stat;
    answers.document["value"] = question.value;
    answers.document["by"] = question.by;
    answers.document["sequences"] = std::move(entries);
    answers.document["warnings"] = answers.warnings;
    std::vector<std::string> lines{"Where " + std::string(metric.short_label) + " " +
                                   (question.stat == "score" ? "" : question.stat + " ") + "reaches " +
                                   format_general(question.value) + ", by " + question.by + ":"};
    add_table(lines, rows, true);
    for (const std::string& line : lines) {
        answers.text += line + "\n";
    }
    answers.sequences = sequences.size();
    return answers;
}

std::vector<std::string> result_metrics(const ComparisonResult& result) {
    std::vector<std::string> keys;
    for (const MetricDefinition& metric : metrics()) {
        if (result.has_metric(std::string(metric.key))) {
            keys.emplace_back(metric.key);
        }
    }
    return keys;
}

bool same_reference(const ComparisonResult& old_result, const ComparisonResult& new_result) {
    return platform::name_as_compared(platform::path_text(old_result.source.lexically_normal())) ==
           platform::name_as_compared(platform::path_text(new_result.source.lexically_normal()));
}

SegmentMatch match_segments(const std::vector<WeakSegment>& old_segments,
                            const std::vector<WeakSegment>& new_segments) {
    // Group overlapping old/new segments via union-find (indices 0..old-1, then old..old+new-1).
    const std::size_t count = old_segments.size() + new_segments.size();
    std::vector<std::size_t> parent(count);
    std::iota(parent.begin(), parent.end(), std::size_t{0});
    const auto root = [&parent](std::size_t at) {
        while (parent[at] != at) {
            at = parent[at] = parent[parent[at]];
        }
        return at;
    };
    for (std::size_t o = 0; o < old_segments.size(); ++o) {
        for (std::size_t n = 0; n < new_segments.size(); ++n) {
            if (old_segments[o].first_frame <= new_segments[n].last_frame &&
                new_segments[n].first_frame <= old_segments[o].last_frame) {
                parent[root(old_segments.size() + n)] = root(o);
            }
        }
    }
    SegmentMatch match;
    std::map<std::size_t, SegmentMatch::Remaining> groups;  // Root -> group, ordered by first appearance.
    std::vector<std::size_t> order;
    for (std::size_t at = 0; at < count; ++at) {
        const std::size_t group = root(at);
        if (!groups.contains(group)) {
            order.push_back(group);
        }
        SegmentMatch::Remaining& members = groups[group];
        if (at < old_segments.size()) {
            members.old_segments.push_back(at);
        } else {
            members.new_segments.push_back(at - old_segments.size());
        }
    }
    for (const std::size_t group : order) {
        SegmentMatch::Remaining& members = groups[group];
        if (members.new_segments.empty()) {
            append(match.fixed, members.old_segments);
        } else if (members.old_segments.empty()) {
            append(match.appeared, members.new_segments);
        } else {
            match.remaining.push_back(std::move(members));
        }
    }
    std::ranges::sort(match.fixed);
    std::ranges::sort(match.appeared);
    return match;
}

namespace {

Json run_json(const ComparisonResult& result, const std::string& item) {
    return Json{{"item", item},
                {"reference", platform::path_text(result.source)},
                {"test", platform::path_text(result.distorted)},
                {"frames", result.compared_frame_count},
                {"fps", result.fps}};
}

// Summary deltas use each run's own population. Count actual shared sample
// positions separately, including disjoint ranges with equal sample counts.
Json sample_counts(const ComparisonResult& before, const ComparisonResult& after, const std::string& key) {
    const auto a = score_samples(before.metric_results, key).value_or(ScoreSamples{});
    const auto b = score_samples(after.metric_results, key).value_or(ScoreSamples{});
    std::size_t shared = 0;
    std::size_t j = 0;
    for (const int frame : a.frame) {
        while (j < b.frame.size() && b.frame[j] < frame) {
            ++j;
        }
        if (j < b.frame.size() && b.frame[j] == frame) {
            ++shared;
            ++j;
        }
    }
    return Json{{"old", a.frame.size()}, {"new", b.frame.size()}, {"shared", shared}};
}

// A missing observation cannot establish that a dip disappeared or appeared.
// Retain the indices into each run's original list, even for unverified dips.
Json unverified(std::vector<std::size_t>& indices, const std::vector<WeakSegment>& segments,
                const ComparisonResult& from, const ComparisonResult& other, const SegmentRules& rules) {
    Json unknown = Json::array();
    std::erase_if(indices, [&](std::size_t index) {
        const WeakSegment& segment = segments[index];
        for (const auto& condition : rules.conditions) {
            const auto a = score_samples(from.metric_results, condition.key);
            const auto b = score_samples(other.metric_results, condition.key);
            if (!a || !b || b->frame.empty() || b->frame.front() > segment.first_frame ||
                (b->per_second ? last_compared_frame(other) : b->frame.back()) < segment.last_frame) {
                unknown.push_back(index);
                return true;
            }
            const auto first = std::ranges::lower_bound(a->frame, segment.first_frame);
            const auto last = std::ranges::upper_bound(a->frame, segment.last_frame);
            const auto start = std::ranges::lower_bound(b->frame, segment.first_frame);
            const auto end = std::ranges::upper_bound(b->frame, segment.last_frame);
            if (!std::includes(start, end, first, last)) {
                unknown.push_back(index);
                return true;
            }
        }
        return false;
    });
    return unknown;
}

// Extracts a numeric statistic from a metric summary JSON, if present.
std::optional<double> stat_of(const std::optional<Json>& summary, const std::string& stat) {
    return summary && summary->contains(stat) ? summary_number(summary->at(stat)) : std::nullopt;
}

std::optional<double> change_of(const std::optional<double>& old_value, const std::optional<double>& new_value) {
    if (!old_value || !new_value || !std::isfinite(*old_value) || !std::isfinite(*new_value)) {
        return std::nullopt;
    }
    return *new_value - *old_value;
}

}  // namespace

Json diff_json(const ComparisonResult& old_result, const std::string& old_item, const ComparisonResult& new_result,
               const std::string& new_item, const SegmentRules& rules) {
    Json document = document_head(diff_format);
    document["old"] = run_json(old_result, old_item);
    document["new"] = run_json(new_result, new_item);
    document["same_reference"] = same_reference(old_result, new_result);
    const std::vector<std::string> old_keys = result_metrics(old_result);
    const std::vector<std::string> new_keys = result_metrics(new_result);
    Json scores = Json::object();
    Json only_old = Json::array();
    Json only_new = Json::array();
    for (const MetricDefinition& metric : metrics()) {
        const std::string key(metric.key);
        const bool in_old = std::ranges::count(old_keys, key) > 0;
        const bool in_new = std::ranges::count(new_keys, key) > 0;
        if (in_old != in_new) {
            (in_old ? only_old : only_new).push_back(key);
        }
        if (!in_old || !in_new) {
            continue;
        }
        const std::optional<Json> old_summary = metric_summary(old_result, key);
        const std::optional<Json> new_summary = metric_summary(new_result, key);
        Json stats = Json::object();
        for (const std::string& stat : summary_statistics()) {
            const std::optional<double> old_value = stat_of(old_summary, stat);
            const std::optional<double> new_value = stat_of(new_summary, stat);
            if (old_value || new_value) {
                stats[stat] = Json{{"old", json_number(old_value)},
                                   {"new", json_number(new_value)},
                                   {"change", json_number(change_of(old_value, new_value))}};
            }
        }
        scores[key] = Json{{"better", metric.direction == MetricDirection::lower_is_better ? "lower" : "higher"},
                           {"samples", sample_counts(old_result, new_result, key)},
                           {"stats", std::move(stats)}};
    }
    document["metrics"] = std::move(scores);
    document["only_old"] = std::move(only_old);
    document["only_new"] = std::move(only_new);
    if (rules.conditions.empty()) {
        document["segments"] = nullptr;
        return document;
    }
    std::vector<WeakCondition> old_left_out;
    std::vector<WeakCondition> new_left_out;
    const SegmentRules old_rules = scored_rules(old_result.metric_results, rules, &old_left_out);
    const SegmentRules new_rules = scored_rules(new_result.metric_results, rules, &new_left_out);
    // Evaluate each run using only conditions for metrics it actually has.
    const std::vector<WeakSegment> old_segments = weak_segments(old_result, old_rules);
    const std::vector<WeakSegment> new_segments = weak_segments(new_result, new_rules);
    SegmentMatch match = match_segments(old_segments, new_segments);
    const Json old_unknown = unverified(match.fixed, old_segments, old_result, new_result, rules);
    const Json new_unknown = unverified(match.appeared, new_segments, new_result, old_result, rules);
    Json remaining = Json::array();
    for (const SegmentMatch::Remaining& group : match.remaining) {
        remaining.push_back(Json{{"old", group.old_segments}, {"new", group.new_segments}});
    }
    document["segments"] = Json{{"old", segments_json(old_segments, old_rules, old_left_out)},
                                {"new", segments_json(new_segments, new_rules, new_left_out)},
                                {"unverified_old", old_unknown},
                                {"unverified_new", new_unknown},
                                {"fixed", match.fixed},
                                {"remaining", std::move(remaining)},
                                {"appeared", match.appeared}};
    return document;
}

}  // namespace vml
