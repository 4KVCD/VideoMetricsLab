#include "window_reads.h"

#include <algorithm>
#include <exception>
#include <filesystem>
#include <utility>
#include <vector>

#include "resolved_paths.h"
#include "vml/metric_cache.h"
#include "vml/platform/system.h"
#include "window_helpers.h"

namespace vml::app {

int ReadBatches::start(const QStringList& paths, ReadAnswers answers, std::function<void()> progressed,
                       Start launch) {
    const int id = next_++;
    Batch state;
    state.unread.insert(paths.begin(), paths.end());
    answers.probed = [this, id, progressed, then = std::move(answers.probed)](const Probed& probed) {
        const auto batch = batches_.find(id);
        if (batch == batches_.end() || batch->second.lane_taken) return;
        batch->second.unread.erase(probed.path);
        if (then) then(probed);
        progressed();
    };
    answers.lane_probed = [this, id, progressed, then = std::move(answers.lane_probed)] {
        const auto batch = batches_.find(id);
        if (batch == batches_.end() || batch->second.lane_taken) return;
        batch->second.lane_taken = true;
        batch->second.unread.clear();
        if (then) then();
        progressed();
    };
    answers.rate_estimated = [this, id, then = std::move(answers.rate_estimated)](const RateEstimated& rate) {
        if (then && batches_.contains(id)) then(rate);
    };
    answers.finished = [this, id, then = std::move(answers.finished)] {
        if (batches_.erase(id) && then) then();
    };
    batches_.emplace(id, std::move(state));
    try {
        auto handle = launch(std::move(answers));
        if (auto batch = batches_.find(id); batch != batches_.end()) batch->second.reads = std::move(handle);
    } catch (...) {
        batches_.erase(id);
        throw;
    }
    return id;
}

bool ReadBatches::reading() const {
    return std::ranges::any_of(batches_, [](const auto& item) { return !item.second.lane_taken; });
}

bool ReadBatches::reading(std::optional<int> id) const {
    const auto batch = id ? batches_.find(*id) : batches_.end();
    return batch != batches_.end() && !batch->second.lane_taken;
}

bool ReadBatches::pending(const QString& path) const {
    return std::ranges::any_of(batches_, [&](const auto& item) { return item.second.unread.contains(path); });
}

void ReadBatches::cancel(std::optional<int> id) {
    const auto batch = id ? batches_.find(*id) : batches_.end();
    if (batch != batches_.end() && batch->second.reads) batch->second.reads->cancel();
}

void ReadBatches::cancel_all() {
    for (auto& [id, batch] : batches_) if (batch.reads) batch.reads->cancel();
}

std::shared_ptr<VideoReads> read_videos(const QStringList& paths, VideoReader& reader, ReadRules rules,
                                        const BackgroundTasks::Post& post, ReadAnswers answers) {
    std::vector<std::filesystem::path> files;
    files.reserve(static_cast<std::size_t>(paths.size()));
    for (const QString& path : paths) {
        files.push_back(platform::path_from_text(path.toStdString()));
    }
    // Told on the reader's threads, each call ended before the next stage
    // starts: posted in that order, each video, then lane_probed, then the
    // rates, then finished. The answers are called on the window's thread
    // only; the reader's threads merely hold them.
    const auto told = std::make_shared<const ReadAnswers>(std::move(answers));
    VideoReads::Listener listener;
    listener.read = [post, told, paths, files](std::size_t index, const VideoRead& read) {
        // Its path resolved here, off the window's thread: the window's keys
        // for it (resolved_paths.h) are then found, not read from a share
        // that may be slow to answer.
        resolved_path(files[index]);
        if (told->probed) {
            post([told, probed = Probed{paths[static_cast<qsizetype>(index)], read.info,
                                        read.info ? QString() : QString::fromStdString(read.error())}] {
                told->probed(probed);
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
void look_up_row(const SavedScoresLookup& lookup, const QString& path, const LookupAnswers& answers,
                 const BackgroundTasks::Post& post, const CancelToken& cancel) {
    const SavedScoresQuery& query = lookup.queries.at(path);
    const AnalysisRequest& request = query.request;
    // The token first: a file replaced during a long read gives another,
    // and the window refuses the scores found under the old one.
    const std::string token = lookup_token(lookup.source, query.identity, request);
    // A remux's stream read to know it by stops with the lookup; a whole one
    // is read only where this lookup is for that, and named: the row's test
    // video, or its reference.
    StreamReads stream_reads{cancel, lookup.whole_streams, [&](const std::filesystem::path& file) {
        if (answers.stream_check_started) {
            post([call = answers.stream_check_started, read = text_of(file)] { call(read); });
        }
    }};
    if (auto found = load_result(lookup.base, lookup.source, query.identity, request.recipe, request.metrics,
                                 request.metric_backends, query.supplemental, query.not_from_other_recipes,
                                 &stream_reads);
        found && answers.saved_found) {
        post([call = answers.saved_found, found = SavedScoresFound{path, std::move(found->first), token}] {
            call(found);
        });
    }
    if (auto others = other_cvvdp_scores(lookup.base, lookup.source, query.identity, request.recipe, request.metrics,
                                         query.supplemental, query.not_from_other_recipes, &stream_reads);
        others && answers.other_displays_found) {
        post([call = answers.other_displays_found,
              found = OtherDisplaysFound{path, std::move(others->scores), std::move(others->parameters)}] {
            call(found);
        });
    }
    if (stream_reads.whole_wanted && !cancel.cancelled() && answers.stream_check_wanted) {
        post([call = answers.stream_check_wanted, path] { call(path); });
    }
}

}  // namespace

void look_up_saved_scores(const SavedScoresLookup& lookup, const LookupAnswers& answers,
                          const BackgroundTasks::Post& post, const CancelToken& cancel) {
    for (const QString& path : lookup.paths) {
        if (cancel.cancelled()) {
            return;
        }
        try {
            look_up_row(lookup, path, answers, post, cancel);
        } catch (const std::exception&) {
            // A damaged saved file must not end the lookup, leaving the videos
            // after this one without their saved scores.
        }
    }
}

}  // namespace vml::app
