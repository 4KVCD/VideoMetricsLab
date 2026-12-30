// Background media probing and saved-score lookups for MainWindow. Both operations are too slow for
// the GUI thread: ffprobe startup (~70 ms+), FFmpeg film-grain inspection (50–400 ms), and reading
// multi-MB saved-score files would freeze the UI when adding multiple videos.
#pragma once

#include <QString>
#include <QStringList>

#include <filesystem>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "background_tasks.h"
#include "vml/analysis_request.h"
#include "vml/cancel.h"
#include "vml/cvvdp.h"
#include "vml/platform/paths.h"
#include "vml/results.h"
#include "vml/video.h"
#include "vml/video_reader.h"

namespace vml::app {

// Result of probing one video file: populated `info`, or an error message if probing failed.
struct Probed {
    QString path;
    std::optional<VideoInfo> info;
    QString error;
    std::optional<platform::FileStamp> stamp = {};
};

// Estimated video bitrate sampled from a slice of packets (applied via VideoInfo::take_bit_rate).
struct RateEstimated {
    VideoInfo estimate;
};

// GUI-thread callbacks invoked as background video probing progresses. Any callback may be omitted
// (`= {}` satisfies Clang -Wextra for designated initializers).
struct ReadAnswers {
    // Called as each video finishes probing.
    std::function<void(Probed&&)> probed = {};
    // Called once all videos have been probed (or cancelled), before optional bitrate sampling runs,
    // so saved-score lookups and UI updates do not wait for rate estimation.
    std::function<void()> lane_probed = {};
    // Called for each video lacking a container bitrate (StreamScan::every_codec only; skipped if
    // the file changed on disk or probing was cancelled).
    std::function<void(const RateEstimated& estimated)> rate_estimated = {};
    // Final callback after probing and any rate estimation finish.
    std::function<void()> finished = {};
    bool reference = false;
};

// Probes `paths` concurrently on `reader` using `rules`, posting `answers` to the GUI thread via `post`.
// Cancelling the returned handle aborts active ffprobe/FFmpeg calls; `lane_probed` and `finished` still fire.
std::shared_ptr<VideoReads> read_videos(const QStringList& paths, VideoReader& reader, ReadRules rules,
                                        const BackgroundTasks::Post& post, ReadAnswers answers);

// UI-thread owner of all outstanding probes, including the bitrate work
// that can outlive the visible "Reading" indicator.
class ReadBatches {
public:
    using Start = std::function<std::shared_ptr<VideoReads>(ReadAnswers)>;
    // A reference read replaces its predecessor. Its retired lane still reports completion
    // to the window, but cannot publish video metadata or update the new selection.
    int start(const QStringList& paths, ReadAnswers answers, std::function<void()> progressed, Start launch,
              std::function<void()> retired_reference = {});
    bool empty() const { return batches_.empty(); }
    bool reading() const;
    long long unread_count() const;
    QString pending_reference() const;
    bool awaiting_reference() const;
    bool pending(const QString& path) const;
    void cancel_reference();
    void cancel_all();

private:
    friend class CantStartTest;
    friend class WindowAskingTest;
    struct Batch {
        std::shared_ptr<VideoReads> reads;
        bool lane_taken = false;
        std::set<QString> unread;
    };
    std::map<int, Batch> batches_;
    std::optional<int> reference_;
    int next_ = 0;
};

// Saved-score lookup parameters for one table row: comparison identity path, primary request,
// supplemental displayable metrics, and metrics excluded from cross-recipe reuse.
struct SavedScoresQuery {
    std::filesystem::path path;  // Table row, including any synthetic variant suffix.
    std::filesystem::path identity;
    AnalysisRequest request;  // Both made with ModelFile::stamp. The lookup reads a custom model's file.
    std::vector<MetricRequestSpec> supplemental;
    std::set<std::string> not_from_other_recipes;
    CvvdpSettings cvvdp{};  // The display can be supplemental and therefore absent from the primary token.
};

// Saved scores found for a row, paired with the request's lookup token (metric_cache.h).
struct SavedScoresFound {
    std::filesystem::path path;
    ComparisonResult result;
    std::string token;
};

// Saved CVVDP scores for other displays, paired with the display at lookup time.
struct OtherDisplaysFound {
    std::filesystem::path path;
    OtherCvvdpScores scores;
    CvvdpSettings queried;
    std::string token;
    double backfilled_rate = 0;
};

// Keep table order for primary lookups and discovery order for remux checks.
struct SavedScoresLookup {
    std::filesystem::path base;
    std::filesystem::path source;
    bool whole_streams = false;
    std::vector<SavedScoresQuery> rows;
};

// GUI-thread callbacks invoked during a background saved-score lookup.
struct LookupAnswers {
    // Called only when saved scores are found for a row (cache misses are silent).
    std::function<void(SavedScoresFound&& found)> saved_found = {};
    // Called for every row whose lookup includes CVVDP so an empty result clears stale entries.
    std::function<void(OtherDisplaysFound&& found)> other_displays_found = {};
    // Called when a row's test video or reference might match a saved remux and needs full-stream hashing.
    std::function<void(const std::filesystem::path& path)> stream_check_wanted = {};
    // Called just before full-stream hashing begins for `path` (when `whole_streams` is true).
    std::function<void(const std::filesystem::path& path)> stream_check_started = {};
};

// Runs `lookup` on a worker thread (via BackgroundTasks::run), posting `answers` via `post`.
// Cancellation stops before the next row and aborts active stream hashing, letting the current lookup finish.
void look_up_saved_scores(const SavedScoresLookup& lookup, const LookupAnswers& answers,
                          const BackgroundTasks::Post& post, const CancelToken& cancel);

}  // namespace vml::app
