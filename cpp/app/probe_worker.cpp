#include "probe_worker.h"

#include <exception>
#include <filesystem>
#include <utility>
#include <vector>

#include "vml/metric_cache.h"
#include "vml/platform/system.h"

namespace vml::app {

namespace {

void register_types() {
    qRegisterMetaType<vml::app::Probed>();
    qRegisterMetaType<vml::app::RateEstimated>();
    qRegisterMetaType<vml::app::SavedScoresFound>();
    qRegisterMetaType<vml::app::OtherDisplaysFound>();
}

}  // namespace

ProbeWorker::ProbeWorker(QStringList paths, VideoReader& reader, ReadRules rules, QObject* parent)
    : QThread(parent), paths_(std::move(paths)), reader_(&reader), rules_(std::move(rules)) {
    register_types();
}

ProbeWorker::ProbeWorker(QStringList paths, std::filesystem::path base, std::filesystem::path source,
                         std::map<QString, SavedScoresQuery> queries, QObject* parent, WholeStreams whole_streams)
    : QThread(parent),
      paths_(std::move(paths)),
      base_(std::move(base)),
      source_(std::move(source)),
      queries_(std::move(queries)),
      looks_up_(true) {
    whole_streams_ = whole_streams == WholeStreams::yes;
    register_types();
}

void ProbeWorker::cancel() {
    cancelled_ = true;
    cancel_.cancel();
    const std::lock_guard lock(reads_mutex_);
    if (reads_) {
        reads_->cancel();
    }
}

void ProbeWorker::run() {
    if (looks_up_) {
        for (const QString& path : paths_) {
            if (cancelled_) {
                break;
            }
            look_up(path);
        }
    } else {
        read_all();
    }
    emit finished_all();
}

void ProbeWorker::read_all() {
    std::vector<std::filesystem::path> files;
    files.reserve(static_cast<std::size_t>(paths_.size()));
    for (const QString& path : paths_) {
        files.push_back(platform::path_from_text(path.toStdString()));
    }
    // Told on the reader's threads, so queued to the window's in the order
    // the reader tells them: each video, then lane_probed, then the rates.
    VideoReads::Listener listener;
    listener.read = [this](std::size_t index, const VideoRead& read) {
        emit probed({paths_[static_cast<qsizetype>(index)], read.info,
                     read.info ? QString() : QString::fromStdString(read.error())});
    };
    listener.all_read = [this] { emit lane_probed(); };
    listener.sampled = [this](std::size_t, const VideoInfo& estimate) { emit rate_estimated({estimate}); };
    std::shared_ptr<VideoReads> reads;
    {
        // Under the lock that cancel() takes: a cancel before this point is
        // seen here, and one after it finds the reads to end.
        const std::lock_guard lock(reads_mutex_);
        if (!cancelled_) {
            reads_ = reads = reader_->read(std::move(files), rules_, std::move(listener));
        }
    }
    if (!reads) {
        emit lane_probed();  // cancelled before a video was read: nothing to say about any
        return;
    }
    reads->wait();
    const std::lock_guard lock(reads_mutex_);
    reads_.reset();
}

void ProbeWorker::look_up(const QString& path) {
    try {
        const SavedScoresQuery& query = queries_.at(path);
        const AnalysisRequest& request = query.request;
        // The token first: a file replaced during a long read gives another,
        // and the window refuses the scores found under the old one.
        const std::string token = lookup_token(source_, query.identity, request);
        // A remux's test stream read to know it by stops with the lookup; a
        // whole one is read only where this lookup is for that.
        const StreamReads stream_reads(cancel_, whole_streams_,
                                       [this, &path](const std::filesystem::path&) { emit stream_check_started(path); });
        take_whole_stream_wanted();  // none of an earlier row's
        if (auto found = load_result(base_, source_, query.identity, request.recipe, request.metrics,
                                     request.perceptual_backends, query.supplemental, query.not_from_other_recipes)) {
            emit saved_found({path, std::move(found->first), token});
        }
        if (auto others = other_cvvdp_scores(base_, source_, query.identity, request.recipe, request.metrics,
                                             query.supplemental, query.not_from_other_recipes)) {
            emit other_displays_found({path, std::move(others->scores), std::move(others->parameters)});
        }
        if (take_whole_stream_wanted() && !cancelled_) {
            emit stream_check_wanted(path);
        }
    } catch (const std::exception&) {
        // A damaged saved file must not end the lookup, leaving the videos
        // after this one without their saved scores.
    }
}

}  // namespace vml::app
