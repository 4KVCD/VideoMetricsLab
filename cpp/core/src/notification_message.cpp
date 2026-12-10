#include "vml/notification_message.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "notification_parts.h"
#include "vml/metrics.h"
#include "vml/results.h"
#include "vml/stats.h"

namespace vml {

namespace notification_parts {

// What statistic each field suffix is.
std::optional<double> statistic(const ScoreStats& stats, std::string_view name) {
    if (stats.count == 0) {
        return std::nullopt;
    }
    if (name == "mean") {
        return stats.mean;
    }
    if (name == "min") {
        return stats.minimum;
    }
    if (name == "max") {
        return stats.maximum;
    }
    if (name == "median") {
        return stats.median;
    }
    if (name == "worst_10") {
        return stats.worst_10_percent;
    }
    if (name == "worst_5") {
        return stats.worst_5_percent;
    }
    if (name == "worst_1") {
        return stats.worst_1_percent;
    }
    if (name == "worst_0_1") {
        return stats.worst_0_1_percent;
    }
    return std::nullopt;
}

}  // namespace notification_parts

using namespace notification_parts;

namespace {

bool is_statistic(std::string_view name) {
    const auto& names = notification_statistics();
    return std::find(names.begin(), names.end(), name) != names.end();
}

// A metric's score as the app shows it, with its unit.
std::string shown(const MetricDefinition& metric, std::optional<double> value) {
    std::string text = metric.format_value(value);
    if (value && std::isfinite(*value)) {
        text += metric.value_suffix;
    }
    return text;
}

// Each metric's `name` statistic: "VMAF v0.6.1 95.21 · PSNR 44.10 dB".
std::string scores_line(const NotifiedVideo& video, std::string_view name) {
    std::string line;
    for (const auto& [key, stats] : video.metrics) {
        const MetricDefinition* metric = find_metric(key);
        if (metric == nullptr) {
            continue;
        }
        if (!line.empty()) {
            line += " · ";
        }
        line += std::string(metric->short_label) + " " + shown(*metric, statistic(stats, name));
    }
    return line;
}

std::string duration_text(double seconds) {
    const long long total = std::max(0LL, std::llround(seconds));
    char text[32];
    std::snprintf(text, sizeof text, "%lld:%02lld:%02lld", total / 3600, total / 60 % 60, total % 60);
    return text;
}

std::string videos_text(const NotifiedRun& run, std::string_view video_line) {
    std::vector<std::string> lines;
    bool several_lines = false;
    for (const NotifiedVideo& video : run.videos) {
        std::string line = render_notification(video_line, run, video_line, &video);
        if (line.empty()) {
            continue;
        }
        several_lines = several_lines || line.find('\n') != std::string::npos;
        lines.push_back(std::move(line));
    }
    std::string text;
    for (const std::string& line : lines) {
        if (!text.empty()) {
            text += several_lines ? "\n\n" : "\n";
        }
        text += line;
    }
    return text;
}

}  // namespace

std::vector<std::pair<std::string, ScoreStats>> notified_metrics(const ComparisonResult& result,
                                                                 const std::vector<std::string>& order) {
    std::vector<std::pair<std::string, ScoreStats>> metrics;
    for (const MetricDefinition* ordered : ordered_metrics(order)) {
        const MetricDefinition& metric = *ordered;
        const std::string key(metric.key);
        if (const FrameMetricResult* frames = result.metric_results.frame(key)) {
            const std::vector<double> values(frames->values.begin(), frames->values.end());
            metrics.emplace_back(key, compute_stats(values, {}, metric.aggregation, metric.direction));
        } else if (const SequenceMetricResult* sequence = result.metric_results.sequence(key)) {
            ScoreStats stats;
            if (sequence->has_timeline()) {
                const std::vector<double> values(sequence->values.begin(), sequence->values.end());
                stats = compute_stats(values, {}, metric.aggregation, metric.direction);
            }
            if (stats.count == 0) {
                stats.count = 1;
                stats.minimum = stats.maximum = stats.median = sequence->score;
                stats.worst_10_percent = stats.worst_5_percent = stats.worst_1_percent =
                    stats.worst_0_1_percent = sequence->score;
            }
            stats.mean = sequence->score;
            metrics.emplace_back(key, stats);
        }
    }
    return metrics;
}

const std::vector<std::string_view>& notification_statistics() {
    static const std::vector<std::string_view> names{"mean",     "min",     "max",     "median",
                                                     "worst_10", "worst_5", "worst_1", "worst_0_1"};
    return names;
}

std::optional<std::string> notification_field(std::string_view field, const NotifiedRun& run,
                                              const NotifiedVideo* video, std::string_view video_line) {
    if (video != nullptr) {
        if (field == "name") {
            return video->name;
        }
        if (field == "status" || field == "result") {  // {result}: its old name, in templates saved with it
            return video->result;
        }
        if (field == "frames") {
            return std::to_string(video->frames);
        }
        const std::size_t dot = field.find('.');
        const std::string_view head = field.substr(0, dot);
        const std::string_view stat = dot == std::string_view::npos ? "mean" : field.substr(dot + 1);
        if (head == "scores" && is_statistic(stat)) {
            return video->scored ? scores_line(*video, stat) : video->result;
        }
        if (const MetricDefinition* metric = find_metric(head); metric != nullptr && is_statistic(stat)) {
            for (const auto& [key, stats] : video->metrics) {
                if (key == head) {
                    return shown(*metric, statistic(stats, stat));
                }
            }
            return metric->format_value(std::nullopt);
        }
    }
    if (field == "outcome") {
        return run.outcome_text;
    }
    if (field == "duration") {
        return duration_text(run.seconds);
    }
    if (field == "reference") {
        return run.reference;
    }
    if (field == "finished") {
        return run.finished_at;
    }
    if (field == "app") {
        return run.app;
    }
    if (field == "video_count") {
        return std::to_string(run.videos.size());
    }
    if (field == "scored_count") {
        return std::to_string(
            std::count_if(run.videos.begin(), run.videos.end(), [](const NotifiedVideo& v) { return v.scored; }));
    }
    if (field == "failed_count") {
        return std::to_string(
            std::count_if(run.videos.begin(), run.videos.end(), [](const NotifiedVideo& v) { return v.failed; }));
    }
    if (field == "videos" && video == nullptr) {
        return videos_text(run, video_line);
    }
    return std::nullopt;
}

std::string render_notification(std::string_view text, const NotifiedRun& run, std::string_view video_line,
                                const NotifiedVideo* video) {
    std::string out;
    std::size_t at = 0;
    while (at < text.size()) {
        const std::size_t open = text.find('{', at);
        if (open == std::string_view::npos) {
            out += text.substr(at);
            break;
        }
        out += text.substr(at, open - at);
        const std::size_t close = text.find('}', open + 1);
        const std::size_t next_open = text.find('{', open + 1);
        if (close == std::string_view::npos || next_open < close) {
            out += '{';
            at = open + 1;
            continue;
        }
        const std::string_view field = text.substr(open + 1, close - open - 1);
        if (const std::optional<std::string> value = notification_field(field, run, video, video_line)) {
            out += *value;
        } else {
            out += text.substr(open, close - open + 1);
        }
        at = close + 1;
    }
    return out;
}

RunOutcome run_outcome(bool cancelled, bool any_failed) {
    return cancelled ? RunOutcome::cancelled : any_failed ? RunOutcome::finished_with_failures : RunOutcome::finished;
}

}  // namespace vml
