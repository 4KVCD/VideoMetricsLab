// Run-completion notification data model and `{field}` template rendering.
#pragma once

#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "vml/stats.h"

namespace vml {

struct ComparisonResult;

// Overall completion status of a run.
enum class RunOutcome { finished, finished_with_failures, cancelled };

// Maps run flags to RunOutcome (cancelled > finished_with_failures > finished).
RunOutcome run_outcome(bool cancelled, bool any_failed);

// Per-video summary passed to notification templates.
struct NotifiedVideo {
    std::string name;    // filename without directory
    std::string result;  // localized status text (e.g. "Scored", "Failed: ...")
    bool scored = false;
    long long frames = 0;  // frames compared
    // Scored metrics in display order with their summary statistics.
    std::vector<std::pair<std::string, ScoreStats>> metrics;
    // True if the video failed (excludes scored, cancelled, or unstarted videos).
    bool failed = false;
};

// Whole-run summary passed to notification templates (text fields are already localized).
struct NotifiedRun {
    RunOutcome outcome = RunOutcome::finished;
    std::string outcome_text;  // localized outcome label (e.g. "Finished")
    double seconds = 0.0;      // active run duration excluding pauses
    std::string reference;     // reference filename
    std::string finished_at;   // localized completion timestamp
    std::string app;           // e.g. "VideoMetricsLab 3.2"
    std::vector<NotifiedVideo> videos;
};

// Default language-neutral notification templates composed purely of placeholders.
inline constexpr std::string_view standard_notification_title = "{app}: {outcome}";
inline constexpr std::string_view standard_notification_message = "{reference}\n{duration}\n\n{videos}";
inline constexpr std::string_view standard_notification_video_line = "{name}\n{scores}";

// Extracts per-metric ScoreStats from `result` in `order` (or default order).
std::vector<std::pair<std::string, ScoreStats>> notified_metrics(const ComparisonResult& result,
                                                                 const std::vector<std::string>& order = {});

// Supported `.STAT` suffixes for metric placeholders (e.g., `{vmaf.min}`; bare `{vmaf}` = mean).
const std::vector<std::string_view>& notification_statistics();

// Resolves a single placeholder name against `run` and optional `video`
// (returns std::nullopt for unknown names, leaving `{name}` literal):
// - Run: outcome, duration, reference, finished, app, video_count, scored_count, failed_count, videos.
// - Video: name, status (alias: result), frames, scores, scores.STAT, KEY, KEY.STAT.
std::optional<std::string> notification_field(std::string_view field, const NotifiedRun& run,
                                              const NotifiedVideo* video, std::string_view video_line);

// Expands all recognized `{field}` placeholders in `text` (leaving unknown ones intact).
std::string render_notification(std::string_view text, const NotifiedRun& run, std::string_view video_line,
                                const NotifiedVideo* video = nullptr);

}  // namespace vml
