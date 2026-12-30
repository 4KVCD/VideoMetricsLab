#include "window_reads.h"

#include <algorithm>
#include <exception>
#include <filesystem>
#include <utility>
#include <vector>

#include "resolved_paths.h"
#include "vml/metric_cache.h"
#include "vml/platform/system.h"

namespace vml::app {

int ReadBatches::start(const QStringList& paths, ReadAnswers answers, std::function<void()> progressed,
                       Start launch, std::function<void()> retired_reference) {
    const int id = next_++;
    const bool reference = static_cast<bool>(retired_reference);
    const auto current = [this, reference, id] { return !reference || reference_ == id; };
    answers.probed = [this, id, current, progressed, then = std::move(answers.probed)](Probed&& probed) {
        const auto batch = batches_.find(id);
        if (batch == batches_.end() || batch->second.lane_taken || !current()) return;
        const bool pending = batch->second.unread.erase(probed.path) != 0;
        if (!pending && reference_ == id) return;
        if (then) then(std::move(probed));
        progressed();
    };
    answers.lane_probed = [this, id, current, progressed, then = std::move(answers.lane_probed),
                           retired = std::move(retired_reference)] {
        const auto batch = batches_.find(id);
        if (batch == batches_.end() || std::exchange(batch->second.lane_taken, true)) return;
        batch->second.unread.clear();
        if (!current()) retired();
        else if (then) then();
        progressed();
    };
    answers.rate_estimated = [this, id, current, then = std::move(answers.rate_estimated)](const RateEstimated& rate) {
        if (then && current() && batches_.contains(id)) then(rate);
    };
    answers.finished = [this, id, then = std::move(answers.finished)] {
        if (reference_ == id) reference_.reset();
        if (batches_.erase(id) && then) then();
    };
    Batch state;
    state.unread.insert(paths.begin(), paths.end());
    answers.reference = reference;
    if (reference) cancel_reference();
    batches_.emplace(id, std::move(state));
    if (reference) reference_ = id;
    try {
        auto handle = launch(std::move(answers));
        // A synchronous callback may already have finished or selected another reference.
        if (auto batch = batches_.find(id); batch != batches_.end()) {
            if (current()) batch->second.reads = std::move(handle);
            else if (handle) handle->cancel();
        }
    } catch (...) {
        batches_.erase(id);
        if (!current()) return id;  // A failed, superseded launch cannot reset a newer selection.
        if (reference) reference_.reset();
        throw;
    }
    return id;
}

bool ReadBatches::reading() const {
    return std::ranges::any_of(batches_, [](const auto& item) { return !item.second.lane_taken; });
}

long long ReadBatches::unread_count() const {
    long long count = 0;
    for (const auto& [id, batch] : batches_) count += static_cast<long long>(batch.unread.size());
    return count;
}

QString ReadBatches::pending_reference() const {
    if (!reference_) return {};
    const auto& unread = batches_.at(*reference_).unread;
    return unread.empty() ? QString() : *unread.begin();
}

bool ReadBatches::awaiting_reference() const {
    return reference_ && !batches_.at(*reference_).lane_taken;
}

bool ReadBatches::pending(const QString& path) const {
    return std::ranges::any_of(batches_, [&](const auto& item) { return item.second.unread.contains(path); });
}

void ReadBatches::cancel_reference() {
    // Invalidate before cancellation. Keep the batch until its final callback, even during close.
    const auto old = std::exchange(reference_, std::nullopt);
    if (!old) return;
    const auto batch = batches_.find(*old);
    if (batch != batches_.end()) {
        batch->second.unread.clear();
        if (batch->second.reads) batch->second.reads->cancel();
    }
}

void ReadBatches::cancel_all() {
    reference_.reset();
    for (auto& [id, batch] : batches_) if (batch.reads) batch.reads->cancel();
}

std::shared_ptr<VideoReads> read_videos(const QStringList& paths, VideoReader& reader, ReadRules rules,
                                        const BackgroundTasks::Post& post, ReadAnswers answers) {
    std::vector<std::filesystem::path> files;
    files.reserve(static_cast<std::size_t>(paths.size()));
    for (const QString& path : paths) {
        files.push_back(platform::path_from_text(path.toStdString()));
    }
    // Callbacks arrive on reader threads in stage order (each video -> lane_probed -> rates -> finished)
    // and are marshalled onto the UI thread via `post`.
    const auto told = std::make_shared<const ReadAnswers>(std::move(answers));
    VideoReads::Listener listener;
    listener.read = [post, told, paths](std::size_t index, const VideoRead& read) {
        // Pre-resolve canonical paths off the UI thread so later UI lookups hit the cache instead of slow shares.
        resolved_path(read.path);
        if (told->probed) {
            post([told, probed = Probed{paths[static_cast<qsizetype>(index)], read.info,
                                        read.info ? QString() : QString::fromStdString(read.error()),
                                        told->reference && read.info ? platform::file_stamp(read.path) : std::nullopt}]() mutable {
                told->probed(std::move(probed));
            });
        }
    };
    if (told->lane_probed) {
        listener.all_read = [post, told] { post([told] { told->lane_probed(); }); };
    }
    if (told->rate_estimated) {
        listener.sampled = [post, told](std::size_t, const VideoInfo& estimate) {
            post([told, estimated = RateEstimated{estimate}] { told->rate_estimated(estimated); });
        };
    }
    if (told->finished) {
        listener.done = [post, told] { post([told] { told->finished(); }); };
    }
    return reader.read(std::move(files), std::move(rules), std::move(listener));
}

namespace {

// One row's lookup (look_up_saved_scores). Each call posted holds a copy of
// its answer: it runs once the task may have gone.
void look_up_row(const SavedScoresLookup& lookup, const SavedScoresQuery& query, CustomModels& models,
                 const LookupAnswers& answers, const BackgroundTasks::Post& post, const CancelToken& cancel) {
    const auto& path = query.path;
    // The token first: a file replaced during a long read gives another,
    // and the window refuses the scores found under the old one.
    std::string token = lookup_token(lookup.source, query.identity, query.request);
    AnalysisRequest request = query.request;
    std::vector<MetricRequestSpec> supplemental = query.supplemental;
    models.add_contents(request.metrics);
    models.add_contents(supplemental);
    // A remux's stream read to know it by stops with the lookup; a whole one
    // is read only where this lookup is for that, and named: the row's test
    // video, or its reference.
    StreamReads stream_reads{cancel, lookup.whole_streams, [&](const std::filesystem::path& file) {
        if (answers.stream_check_started) {
            post([call = answers.stream_check_started, read = file] { call(read); });
        }
    }};
    double backfilled_rate = 0;
    const auto deliver = [&](CachedComparison&& result) {
        if (!answers.saved_found) return;
        if (!(request.recipe.test_rate > 0)) backfilled_rate = result.first.distorted_info.fps;
        post([call = answers.saved_found, found = SavedScoresFound{path, std::move(result.first), token}]() mutable {
            call(std::move(found));
        });
    };
    if (auto others = lookup_with_displays(lookup.base, lookup.source, query.identity, request, supplemental,
                                           query.not_from_other_recipes, &stream_reads, deliver);
        others && answers.other_displays_found) {
        post([call = answers.other_displays_found,
              found = OtherDisplaysFound{path, std::move(*others), query.cvvdp, std::move(token),
                                         backfilled_rate}]() mutable {
            call(std::move(found));
        });
    }
    if (stream_reads.whole_wanted && !cancel.cancelled() && answers.stream_check_wanted) {
        post([call = answers.stream_check_wanted, path] { call(path); });
    }
}

}  // namespace

void look_up_saved_scores(const SavedScoresLookup& lookup, const LookupAnswers& answers,
                          const BackgroundTasks::Post& post, const CancelToken& cancel) {
    CustomModels models;
    for (const auto& query : lookup.rows) {
        if (cancel.cancelled()) {
            return;
        }
        try {
            look_up_row(lookup, query, models, answers, post, cancel);
        } catch (const std::exception&) {
            // A damaged saved file must not end the lookup, leaving the videos
            // after this one without their saved scores.
        }
    }
}

}  // namespace vml::app
