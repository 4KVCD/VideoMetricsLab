// The message of a run's end (notifications.h): the run as it is told, and the
// templates of fields its words are filled in from.
#pragma once

#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "vml/stats.h"

namespace vml {

struct ComparisonResult;

// How a run ended.
enum class RunOutcome { finished, finished_with_failures, cancelled };

// How a run ended: cancelled; with failures where a video or a metric of it
// failed; else finished.
RunOutcome run_outcome(bool cancelled, bool any_failed);

// A test video of a run, as its message tells it.
struct NotifiedVideo {
    std::string name;    // its file name, without the folder
    std::string result;  // how it ended, as the window says it ("Scored", "Failed: ...")
    bool scored = false;
    long long frames = 0;  // frames compared
    // Each metric scored, by key in the app's order, with its statistics.
    std::vector<std::pair<std::string, ScoreStats>> metrics;
    // It failed ({failed_count}): not one scored, cancelled, or that a
    // cancelled run never started.
    bool failed = false;
};

// A run, as its message tells it. The words are the window's, in its
// language: the fields only put them in place.
struct NotifiedRun {
    RunOutcome outcome = RunOutcome::finished;
    std::string outcome_text;  // "Finished", in the window's language
    double seconds = 0.0;      // its length, pauses left out
    std::string reference;     // the reference's file name
    std::string finished_at;   // the local time it ended, as the window shows times
    std::string app;           // "VideoMetricsLab 2.7"
    std::vector<NotifiedVideo> videos;
};

// The Standard message, also the settings' default: how the run ended, its
// length, and each test video's name with its metrics' mean scores. Words
// come from fields only, so it suits every language.
inline constexpr std::string_view standard_notification_title = "{app}: {outcome}";
inline constexpr std::string_view standard_notification_message = "{reference}\n{duration}\n\n{videos}";
inline constexpr std::string_view standard_notification_video_line = "{name}\n{scores}";

// Each metric's statistics, in the order `order` gives (ordered_metrics:
// Settings::metric_order, empty for the standard order), from a video's
// result: a frame metric's of its frames; a whole-video score's (CVVDP) mean
// is the score, the rest from its timeline where it has one.
std::vector<std::pair<std::string, ScoreStats>> notified_metrics(const ComparisonResult& result,
                                                                 const std::vector<std::string>& order = {});

// The statistics fields have after a metric's key ("{vmaf.min}"); the key
// alone ("{vmaf}") is the mean.
const std::vector<std::string_view>& notification_statistics();

// A field's value: `run`'s, or with `video`, that video's (and the run's
// fields too). Nothing for a field there is none of, which is left as it
// was typed.
//
// Run: outcome, duration (h:mm:ss), reference, finished, app, video_count,
// scored_count, failed_count, videos (each video's line, `video_line` filled
// in, one after another; a blank line between lines of several lines).
// Video: name, status (how it ended; also by its old name, result),
// frames, scores (each metric's mean: "VMAF v0.6.1 95.21 · PSNR 44.10
// dB"; for a video not scored, its status),
// scores.STAT (each metric's STAT), KEY and KEY.STAT (a metric's; a dash
// where the video has none of it).
std::optional<std::string> notification_field(std::string_view field, const NotifiedRun& run,
                                              const NotifiedVideo* video, std::string_view video_line);

// `text` with each {field} filled in (notification_field); an unknown
// field, or a brace that opens none, is left as it is.
std::string render_notification(std::string_view text, const NotifiedRun& run, std::string_view video_line,
                                const NotifiedVideo* video = nullptr);

}  // namespace vml
