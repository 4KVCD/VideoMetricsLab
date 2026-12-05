// The window's reads off its thread (the Python app's
// vmaf_app/ui/probe_worker.py): newly added videos, read on the process's
// VideoReader (video_reader.h), and their saved scores, looked up as a task
// (background_tasks.h). Both are slow enough to be felt: ffprobe is a process
// to start, about 70 ms for a small file and more for a large one on a slow
// disk, then for an H.264, HEVC, VVC or AV1 video FFmpeg reads its first
// frames for film grain (50-400 ms), and a feature-length video's saved
// scores are several MB to read. Eight videos done on the window's thread
// would freeze it for a second or more.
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
#include "vml/results.h"
#include "vml/video.h"
#include "vml/video_reader.h"

namespace vml::app {

// One video read: its information, or why it could not be read.
struct Probed {
    QString path;
    std::optional<VideoInfo> info;
    QString error;
};

// A video's rate, from a stretch of its packets (sampled_video_rate): the
// details it was read with, of which only the rate is to be taken
// (VideoInfo::take_bit_rate).
struct RateEstimated {
    VideoInfo estimate;
};

// What a read of videos tells the window, on its thread; any may be empty
// (each `= {}`, so a designated initializer may leave it out under Clang's
// -Wextra).
struct ReadAnswers {
    // Each video, as it is read.
    std::function<void(const Probed& probed)> probed = {};
    // Every video has been read (also once cancelled): what waits for the
    // videos (the saved scores' lookup, "Reading..." taken down) need not
    // wait for their rates.
    std::function<void()> lane_probed = {};
    // Then each video that states no rate of its own (only with
    // StreamScan::every_codec; none for a file changed since it was read,
    // none once cancelled).
    std::function<void(const RateEstimated& estimated)> rate_estimated = {};
    // The read's last answer.
    std::function<void()> finished = {};
};

// Reads `paths` on `reader` as `rules` say (the tools find_tool finds; with
// no FFmpeg, their first frames are left unread), several at once, with no
// thread of its own: the reader's threads post `answers` with `post`, in the
// order above. Cancelling the reads returned ends the ffprobe or FFmpeg
// reading a video; `lane_probed` and `finished` still come.
std::shared_ptr<VideoReads> read_videos(const QStringList& paths, VideoReader& reader, ReadRules rules,
                                        const BackgroundTasks::Post& post, ReadAnswers answers);

// What to look up for a row in the saved scores: the file its comparison is
// filed under (RowData::identity_path), its request, and every other score
// it can show (displayable_metric_specs), and the metrics never to take from
// another recipe's saved scores (RowData::forgotten_metrics).
struct SavedScoresQuery {
    std::filesystem::path identity;
    AnalysisRequest request;
    std::vector<MetricRequestSpec> supplemental;
    std::set<std::string> not_from_other_recipes;
};

// The saved scores found for a row, with the token of the request they were
// found for (metric_cache.h's lookup_token).
struct SavedScoresFound {
    QString path;
    ComparisonResult result;
    std::string token;
};

// CVVDP's scores saved for a row's comparison with other displays, and the
// CVVDP parameters of the request they were looked up for.
struct OtherDisplaysFound {
    QString path;
    std::vector<std::pair<CvvdpSettings, double>> scores;
    nlohmann::json parameters;
};

// A lookup of saved scores: the rows `paths`, in turn, as `queries` asks for
// each, under `base`, compared with the reference `source`. Without
// `whole_streams`, no test video's whole stream is read (a row that only its
// whole stream could tell for a remux of a saved encode is said to be one:
// stream_check_wanted); with it, such streams are read (stream_check_started
// first).
struct SavedScoresLookup {
    QStringList paths;
    std::filesystem::path base;
    std::filesystem::path source;
    std::map<QString, SavedScoresQuery> queries;
    bool whole_streams = false;
};

// What a lookup tells the window, on its thread; any may be empty (each
// `= {}`, as in ReadAnswers).
struct LookupAnswers {
    // Only for a row that has saved scores: a miss is the usual case.
    std::function<void(const SavedScoresFound& found)> saved_found = {};
    // For every row whose lookup includes CVVDP, so that none found clears
    // what was found before.
    std::function<void(const OtherDisplaysFound& found)> other_displays_found = {};
    // A row whose test video, or reference, may be a saved comparison's
    // remuxed: only reading its whole stream tells (a lookup without
    // whole_streams).
    std::function<void(const QString& path)> stream_check_wanted = {};
    // A file's whole stream is being read for a row (a lookup with
    // whole_streams): `path` the file's, the row's test video or its reference.
    std::function<void(const QString& path)> stream_check_started = {};
};

// The lookup, as a task's work (BackgroundTasks::run): `answers` posted with
// `post`. Cancelled, it stops before the next row, ending a stream read
// under way; the row being looked up is let finish.
void look_up_saved_scores(const SavedScoresLookup& lookup, const LookupAnswers& answers,
                          const BackgroundTasks::Post& post, const CancelToken& cancel);

}  // namespace vml::app
