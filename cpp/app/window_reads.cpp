#include "window_reads.h"

#include <exception>
#include <filesystem>
#include <utility>
#include <vector>

#include "resolved_paths.h"
#include "vml/metric_cache.h"
#include "vml/platform/system.h"
#include "window_helpers.h"

namespace vml::app {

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
    const StreamReads stream_reads(cancel, lookup.whole_streams, [&](const std::filesystem::path& file) {
        if (answers.stream_check_started) {
            post([call = answers.stream_check_started, read = text_of(file)] { call(read); });
        }
    });
    take_whole_stream_wanted();  // none of an earlier row's
    if (auto found = load_result(lookup.base, lookup.source, query.identity, request.recipe, request.metrics,
                                 request.perceptual_backends, query.supplemental, query.not_from_other_recipes);
        found && answers.saved_found) {
        post([call = answers.saved_found, found = SavedScoresFound{path, std::move(found->first), token}] {
            call(found);
        });
    }
    if (auto others = other_cvvdp_scores(lookup.base, lookup.source, query.identity, request.recipe, request.metrics,
                                         query.supplemental, query.not_from_other_recipes);
        others && answers.other_displays_found) {
        post([call = answers.other_displays_found,
              found = OtherDisplaysFound{path, std::move(others->scores), std::move(others->parameters)}] {
            call(found);
        });
    }
    if (take_whole_stream_wanted() && !cancel.cancelled() && answers.stream_check_wanted) {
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
