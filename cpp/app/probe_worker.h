// Reads newly added videos (on the process's VideoReader, video_reader.h),
// and looks up their saved scores, off the window's thread (the Python
// app's vmaf_app/ui/probe_worker.py). Both are slow
// enough to be felt: ffprobe is a process to start, about 70 ms for a small
// file and more for a large one on a slow disk, then for an H.264, HEVC, VVC
// or AV1 video FFmpeg reads its first frames for film grain (50-400 ms), and
// a feature-length video's saved scores are several MB to read. Eight videos
// done on the window's thread would freeze it for a second or more.
#pragma once

#include <QMetaType>
#include <QString>
#include <QStringList>
#include <QThread>

#include <atomic>
#include <filesystem>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <string>
#include <utility>
#include <vector>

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

// A video's rate, from a stretch of its packets (sampled_video_rate): the
// details it was read with, of which only the rate is to be taken
// (VideoInfo::take_bit_rate).
struct RateEstimated {
    VideoInfo estimate;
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

// Reads the videos (several at once, each said as it is read), or looks up
// each one's saved scores in turn, and says what it found for each.
class ProbeWorker : public QThread {
    Q_OBJECT

public:
    // Reads the videos on `reader` as `rules` say (the tools find_tool
    // finds; with no FFmpeg, their first frames are left unread).
    ProbeWorker(QStringList paths, VideoReader& reader, ReadRules rules, QObject* parent = nullptr);
    // Looks up the saved scores of the rows `paths` (as `queries` asks for
    // each) under `base`, compared with the reference `source`. Without
    // `whole_streams`, no test video's whole stream is read (a row that only
    // its whole stream could tell for a remux of a saved encode is said to
    // be one: stream_check_wanted); with it, such streams are read
    // (stream_check_started first).
    // (`whole_streams` is a type of its own: a QObject pointer, the parent,
    // would turn into a bool without a word.)
    enum class WholeStreams { no, yes };
    ProbeWorker(QStringList paths, std::filesystem::path base, std::filesystem::path source,
                std::map<QString, SavedScoresQuery> queries, QObject* parent = nullptr,
                WholeStreams whole_streams = WholeStreams::no);

    // Stops, ending the ffprobe or FFmpeg reading a video; a lookup under way
    // is let finish.
    void cancel();

    // Marked by the window as it takes lane_probed, which comes after every
    // video's probed: from then on the worker only samples rates, which
    // nothing waits for. The window's thread only.
    void set_lane_taken() { lane_taken_ = true; }
    bool lane_taken() const { return lane_taken_; }

signals:
    void probed(const vml::app::Probed& probed);
    // Only for a row that has saved scores: a miss is the usual case.
    void saved_found(const vml::app::SavedScoresFound& found);
    // For every row whose lookup includes CVVDP, so that none found clears
    // what was found before.
    void other_displays_found(const vml::app::OtherDisplaysFound& found);
    // A row whose test video began as a saved comparison's did, with the
    // same reference and settings: only reading its whole stream tells
    // whether it is that encode remuxed (a lookup without whole_streams).
    void stream_check_wanted(const QString& path);
    // A row's whole test stream is being read (a lookup with whole_streams).
    void stream_check_started(const QString& path);
    // Every video has been read: what waits for the videos (the saved scores'
    // lookup, "Reading..." taken down) need not wait for their rates.
    void lane_probed();
    // After lane_probed, for each video that states no rate of its own (only
    // with StreamScan::every_codec; none for a file changed since it was read,
    // none once cancelled).
    void rate_estimated(const vml::app::RateEstimated& estimated);
    void finished_all();

protected:
    void run() override;

private:
    void read_all();
    void look_up(const QString& path);

    bool whole_streams_ = false;

    QStringList paths_;
    // The reader's, when it reads videos.
    VideoReader* reader_ = nullptr;
    ReadRules rules_;
    std::mutex reads_mutex_;
    std::shared_ptr<VideoReads> reads_;  // while they are read
    // The lookup's, when it looks up saved scores.
    std::filesystem::path base_;
    std::filesystem::path source_;
    std::map<QString, SavedScoresQuery> queries_;
    bool looks_up_ = false;
    std::atomic<bool> cancelled_ = false;
    bool lane_taken_ = false;
    CancelToken cancel_;
};

}  // namespace vml::app

Q_DECLARE_METATYPE(vml::app::Probed)
Q_DECLARE_METATYPE(vml::app::RateEstimated)
Q_DECLARE_METATYPE(vml::app::SavedScoresFound)
Q_DECLARE_METATYPE(vml::app::OtherDisplaysFound)
