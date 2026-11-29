// A run of a comparison's planned jobs, by one set of rules for the window
// and the command line: the GPU decoders trusted again, saved scores made
// with other black bars planned anew, each later video's black bars and each
// saved reference's fingerprint found ahead while the first videos run, the
// jobs run (job_runner.h) with each video on a cancel token of its own
// (stopped alone by --video-timeout), the frames of a run cut short counted,
// and each result saved as it comes on the Session's write queue.
#pragma once

#include <cstddef>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <variant>
#include <vector>

#include "vml/analysis_request.h"
#include "vml/cancel.h"
#include "vml/ffmpeg_run.h"
#include "vml/ffmpeg_tools.h"
#include "vml/job_runner.h"
#include "vml/run_record.h"

namespace vml {

class Session;

// Where and how a video's scores are saved (store_result in metric_cache.h).
struct SaveTarget {
    std::filesystem::path folder;  // the saved scores' folder
    // The test video's own file: a remux's media file, whose size and time
    // notice a file replaced.
    std::filesystem::path test;
    ComparisonRecipe recipe;
    std::string label;
    std::vector<MetricRequestSpec> metrics;
};

// A job, and where its scores are saved: none for a run that saves nothing
// (--no-save), a raw stream's reference or a raw YUV file, which the saved
// scores cannot know again.
struct RunJob {
    VmafJob job;
    std::optional<SaveTarget> save;
};

struct RunRequest {
    std::vector<RunJob> jobs;
    RunEnvironment environment;  // run_environment
    // Each video's GPU metrics in one pass (Settings > GPU metrics).
    bool gpu_metrics_together = false;
    // A video whose run scored fewer frame pairs than its length holds has
    // its files' frames counted where they state them, and with this by
    // reading those that do not (frame_pairing.h).
    bool read_whole_files = false;
    // --video-timeout: the seconds each video may run, its pauses not
    // counted; then it is stopped alone. None: no limit.
    std::optional<double> video_timeout;
};

// What a run tells (run_comparisons), each with its job's index in the
// request.
namespace run_events {

struct JobStarted {
    std::size_t job = 0;
};
// The state of each of the video's tasks, whenever one changes.
struct JobProgress {
    std::size_t job = 0;
    std::vector<TaskSnapshot> tasks;
};
struct JobScores {
    enum class Kind {
        so_far,        // one of its tasks finished while another runs: kept if the rest is lost
        finished,      // its result (a cancelled run's too, with the metrics that finished)
        partly_failed  // some of its tasks failed, the finished metrics are the result
    };
    std::size_t job = 0;
    Kind kind = Kind::finished;
    std::shared_ptr<const ComparisonResult> result;
    // partly_failed: what failed, the end of the tool's error output, each
    // failed metric with why.
    std::string message;
    std::string stderr_tail;
    MetricFailures failures;
    bool timed_out = false;  // its run was stopped by --video-timeout (JobTimedOut)
};
struct JobFailed {
    std::size_t job = 0;
    std::string message;
    std::string stderr_tail;
    bool timed_out = false;
};
// How the video's run went (run_record.h): just before its last JobScores
// or JobFailed, or the only end of a video a cancel stopped before it had a
// result.
struct JobFacts {
    std::size_t job = 0;
    std::shared_ptr<const RunFacts> facts;
};
// --video-timeout fell due: the video is stopped now; its later events say
// timed_out.
struct JobTimedOut {
    std::size_t job = 0;
};
// A JobScores of the job was saved, in the saved scores' comparison folder
// `folder`, or could not be (why).
struct ScoresSaved {
    std::size_t job = 0;
    std::filesystem::path folder;
};
struct SaveFailed {
    std::size_t job = 0;
    std::string error;
};
// The run was cancelled: once, however many videos it stopped.
struct RunCancelled {};

}  // namespace run_events

using RunEvent = std::variant<run_events::JobStarted, run_events::JobProgress, run_events::JobScores,
                              run_events::JobFailed, run_events::JobFacts, run_events::JobTimedOut,
                              run_events::ScoresSaved, run_events::SaveFailed, run_events::RunCancelled>;

// Told each event. Called from several threads at once: the lanes' (one for
// the CPU's tasks, one for the GPU's), the --video-timeout watch's
// (JobTimedOut), the write queue's (ScoresSaved, SaveFailed) and the caller's
// (a JobFailed for every job not ended when the run itself fails).
using RunEventSink = std::function<void(RunEvent)>;

// Runs `request`'s jobs and returns once they have ended (or the run was
// cancelled) and the results they saved are written. What each job tells,
// in order: JobStarted, then JobProgress and JobScores(so_far) as its tasks
// go, then JobFacts, then one end:
// - JobScores(finished or partly_failed), followed by its ScoresSaved or
//   SaveFailed where it is saved (as is every JobScores);
// - JobFailed: it failed, or --video-timeout stopped it before it had any
//   result (JobTimedOut came first: the watch says it before it stops the
//   job, so every later event of the job says timed_out);
// - nothing more: a cancel stopped it before it had a result (the run tells
//   RunCancelled).
// A job a cancelled run never started tells JobFacts alone. When the run
// itself fails (a lane's error), every job not ended gets a JobFailed with
// why, a job never started that alone.
void run_comparisons(Session& session, RunRequest request, const RunEventSink& on_event, const CancelToken& cancel);

// What the run needs to know about this PC, with the tools `tools` found:
// which GPU decoders this FFmpeg and these GPUs have is only asked when a
// video of `jobs` may be decoded on the GPU (remembered: the plan asked
// already).
RunEnvironment run_environment(const ToolsStatus& tools, const std::vector<VmafJob>& jobs);

}  // namespace vml
