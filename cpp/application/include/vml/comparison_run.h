// A run of a comparison's planned jobs, by one set of rules for the window
// and the command line: the GPU decoders trusted again, saved scores made
// with other black bars planned anew, each later video's black bars and each
// saved reference's fingerprint found ahead while the first videos run, the
// jobs run (job_runner.h) with each video on a cancel token of its own
// (stopped alone by --video-timeout), the frames of a run cut short counted,
// and each result saved as it comes on the Session's write queue. The
// command line runs it on its own thread (run_comparisons), the window on
// one of the run's (ComparisonRun).
#pragma once

#include <cstddef>
#include <filesystem>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <variant>
#include <vector>

#include "vml/analysis_request.h"
#include "vml/cancel.h"
#include "vml/ffmpeg_run.h"
#include "vml/ffmpeg_tools.h"
#include "vml/job_runner.h"
#include "vml/run_record.h"
#include "vml/settings.h"
#include "vml/video.h"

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

// A result answered by saved scores alone whose frames are not counted
// (frame_pairing.h: frames_short set, to_count()), and where it is saved
// again once they are: none for a run that saves nothing.
struct SavedRun {
    std::shared_ptr<const ComparisonResult> result;
    std::optional<SaveTarget> save;
};

// A run faked for the developers' tools (the window's dev_tools.h): each
// video's tasks count frames until the run is cancelled (endless) or fail at
// once (failing), so that the window shows a run's states without one.
// Nothing is read, scored or saved, and FFmpeg is not asked for.
enum class FakeRun : int { none, endless, failing };

struct RunRequest {
    std::vector<RunJob> jobs;
    RunEnvironment environment;  // run_environment
    // Each video's Vship metrics in one task and pass (the command line's --vship-pass one).
    bool gpu_metrics_together = false;
    // Twice the GPU work in a pass (Settings > GPU metrics' "Calculate more GPU metrics at the same time"). On a
    // small integrated GPU (known_small_integrated_gpu) neither applies: one metric at a time.
    bool more_gpu_metrics_at_once = false;
    // A video whose run scored fewer frame pairs than its length holds has
    // its files' frames counted where they state them, and with this by
    // reading those that do not (frame_pairing.h).
    bool read_whole_files = false;
    // The saved results' folder whose saved bitrate (bitrate_store.h) a test
    // video's packets are taken from, for the bitrate of a part of it scored
    // (KI-31: RunEvents::part_bit_rate). Where none are saved, the part's
    // packets alone are read. Empty: none are taken.
    std::filesystem::path saved_bitrate_folder;
    bool read_saved_bitrate = true;
    // --video-timeout: the seconds each video may run, its pauses not
    // counted; then it is stopped alone. None: no limit.
    std::optional<double> video_timeout;
    FakeRun fake = FakeRun::none;
    // Counted after the jobs, and saved again where counted (SavedCounted).
    std::vector<SavedRun> saved;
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
// Scores of a JobScores(so_far) that count no more, as their task is made again (RunEvents::scores_withdrawn);
// deleted where they were saved.
struct ScoresWithdrawn {
    std::size_t job = 0;
    std::vector<std::string> metrics;
};
struct JobFailed {
    std::size_t job = 0;
    std::string message;
    std::string stderr_tail;
    bool timed_out = false;
    FailureCause cause = FailureCause::other;  // what the error that failed it says by its type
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
    // Not a save: scores that count no more (ScoresWithdrawn), which `error` names, are still saved. Told once the
    // run's saves are written, as one of them may have replaced the file
    bool deleting = false;
};
// The run was cancelled: once, however many videos it stopped.
struct RunCancelled {};
// The frames of `count` of the request's saved runs are counted now, its
// jobs having ended: once, before any SavedCounted.
struct CountingSaved {
    std::size_t count = 0;
};
// The frames of the request's saved run `saved` were counted: its
// frames_short is now `counts`.
// A saved run's frames counted, or the bitrate of the part of its test
// video its scores are of read (KI-31), or both: what changed.
struct SavedCounted {
    std::size_t saved = 0;
    std::optional<FramesShort> counts;
    std::optional<long long> scored_bit_rate;
};

}  // namespace run_events

using RunEvent =
    std::variant<run_events::JobStarted, run_events::JobProgress, run_events::JobScores, run_events::ScoresWithdrawn,
                 run_events::JobFailed, run_events::JobFacts, run_events::JobTimedOut, run_events::ScoresSaved,
                 run_events::SaveFailed, run_events::RunCancelled, run_events::CountingSaved, run_events::SavedCounted>;

// Told each event. Called from several threads at once: the lanes' (one for
// the CPU's tasks, one for the GPU's), the --video-timeout watch's
// (JobTimedOut), the write queue's (ScoresSaved, SaveFailed) and the caller's
// (a JobFailed for every job not ended when the run itself fails, and the
// SaveFailed of wrong scores still saved).
using RunEventSink = std::function<void(RunEvent)>;

// Runs `request`'s jobs and returns once they have ended (or the run was
// cancelled) and the results they saved are written. What each job tells,
// in order: JobStarted, then JobProgress, JobScores(so_far) and
// ScoresWithdrawn as its tasks go, then JobFacts, then one end:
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
// Then, from the calling thread, the saved runs: CountingSaved, then a
// SavedCounted for each whose frames could be counted (one whose files
// cannot be read stays uncounted), each saved again where it is saved; a
// failed save is logged, not told (the next run counts again). A pause holds
// the counting between videos; a cancel ends it (RunCancelled); none is
// counted after a cancel or a failure of the jobs.
void run_comparisons(Session& session, RunRequest request, const RunEventSink& on_event, const CancelToken& cancel);

// What the run needs to know about this PC, with the tools `tools` found:
// which GPU decoders this FFmpeg and these GPUs have is only asked when a
// video of `jobs` may be decoded on the GPU (remembered: the plan asked
// already).
RunEnvironment run_environment(const ToolsStatus& tools, const std::vector<RunJob>& jobs);

// The bit rates sampled while a run goes on (a video's packets read after
// its details were), each file's latest: every result the run tells and
// saves from then on takes those of its videos (VideoInfo::take_bit_rate),
// as the window shows them. Thread-safe.
class SampledRates {
public:
    // `estimate`: a video's details, with the rate sampled for its file.
    void add(const VideoInfo& estimate);
    void apply(ComparisonResult& result) const;

private:
    mutable std::mutex mutex_;
    std::vector<VideoInfo> estimates_;
};

// run_comparisons on a thread of its own, for a caller that goes on
// meanwhile (the window). The FFmpeg its settings find is checked first
// (check_tools), and the run's environment found with it (run_environment;
// the request's is not read); an FFmpeg that cannot be used fails every
// job, saying why. A fake run (FakeRun) checks nothing.
class ComparisonRun {
public:
    // Starts the run of `request`. `on_event` is told what run_comparisons
    // tells, from its threads; then `on_end`, once, from the run's own
    // thread: the run has ended and its saves are written.
    ComparisonRun(Session& session, const Settings& settings, RunRequest request, RunEventSink on_event,
                  std::function<void()> on_end);
    ComparisonRun(const ComparisonRun&) = delete;
    ComparisonRun& operator=(const ComparisonRun&) = delete;
    // Waits for the run (cancel first not to wait for its videos).
    ~ComparisonRun();

    // From any thread, at any time; each said in the log.
    void cancel();
    void pause();
    void resume();
    // A bit rate sampled since the run started (SampledRates::add).
    void rate_sampled(const VideoInfo& estimate);
    // Waits until the run has ended (after `on_end`).
    void wait();

    // The FFmpeg the run used and its version, empty where it could not be
    // used or the run was faked: once `on_end` has been told.
    const RunEnvironment& environment() const { return environment_; }

private:
    void run(Session& session, const Settings& settings, RunRequest request);

    const RunEventSink on_event_;
    const std::function<void()> on_end_;
    CancelToken cancel_;
    SampledRates rates_;
    RunEnvironment environment_;  // set on the run's thread before any job runs
    std::thread thread_;          // last: started once the rest is made
};

}  // namespace vml
