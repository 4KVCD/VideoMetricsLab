// What a run (job_runner.h) reports as it goes, and the two functions it is given
// that calculate a task: the app's, or the tests' stand-ins.
#pragma once

#include <cstddef>
#include <functional>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "vml/cancel.h"
#include "vml/ffmpeg_run.h"
#include "vml/frame_pairing.h"
#include "vml/options.h"
#include "vml/perceptual.h"
#include "vml/results.h"
#include "vml/run_errors.h"
#include "vml/run_record.h"
#include "vml/video_state.h"
#include "vml/video.h"
#include "vml/vmaf_job.h"
#include "vml/vship_run.h"

namespace vml {

// The metrics that failed in a video whose other metrics finished: each
// metric's key with why it failed.
using MetricFailures = std::vector<std::pair<std::string, std::string>>;

// The events a run reports, each on the thread of the lane it happens on.
// The index is the job's in the list. An event left empty is not reported.
//
// Every event is sent with the video's lock held (JobRun's mutex), but
// `cancelled` when the whole run ends (the two "Not an event" questions at
// the end are asked without it). So a receiver must be quick, the video's
// other tasks wait for it, and must not call back into the run. The lock
// also keeps a video's events in order across its tasks' threads: a
// result_updated (a result so far) comes before the job_finished of the
// whole video, so a receiver that saves each never saves a partial result
// over the full one. Sending the events after unlocking would need another
// guard of that order.
struct RunEvents {
    std::function<void(std::size_t index)> job_started;
    // What the video does, whole, after each change of it (video_state.h).
    std::function<void(std::size_t index, const VideoState& state)> video_state;
    // The video's result. Also sent, with the metrics that had finished, for
    // a video a cancel stopped after some of them finished.
    std::function<void(std::size_t index, const ComparisonResult& result)> job_finished;
    // Why the video failed, and the end of the tool's error output.
    // `cause`: what the error that failed it says by its type (run_errors.h).
    std::function<void(std::size_t index, const std::string& message, const std::string& stderr_tail,
                       FailureCause cause)>
        job_failed;
    // Some of the video's tasks failed and the others finished: the finished
    // metrics are the result.
    std::function<void(std::size_t index, const ComparisonResult& result, const std::string& message,
                       const std::string& stderr_tail, const MetricFailures& failures)>
        job_partially_failed;
    // The video's result so far, sent when one of its tasks finishes while
    // another still runs, so that it is kept if the rest is lost.
    std::function<void(std::size_t index, const ComparisonResult& result)> result_updated;
    // Scores a result so far had that count no more: their task is made again, as its videos' pictures may have been
    // wrong. They come again with its new ones, or never where the run is cancelled first.
    std::function<void(std::size_t index, const MetricResultSet& scores)> scores_withdrawn;
    // The run was cancelled. Sent once, however many videos it stopped.
    std::function<void()> cancelled;
    // How the video's run went (run_record.h): its settings, how each metric
    // came out, and each pass's decoders and times. Sent once for every
    // video, just before its result or failure, and for a video a cancel
    // stopped before it had any result, which gets no other event.
    std::function<void(std::size_t index, const RunFacts& facts)> job_facts;
    // Not an event: this PC's seconds a frame for a pass of those metrics in those places, of a video of so many
    // pixels, as it has timed one (speed_history.h), or none. Asked with the run's lock held: it must not wait.
    std::function<std::optional<double>(const PassState& pass, long long pixels)> recorded_speed;
    // Not an event: counts a video's frames (frame_pairing.h), asked as a
    // video ends only when its run of the whole videos scored fewer frame
    // pairs than their lengths hold, to tell whether their frames were paired
    // out of step. Left empty, the result says only that they may have been
    // (FramesShort, uncounted).
    FrameCounter count_frames;
    // Not an event: the bits per second of the test video's frames [first,
    // end) (its own numbers), from its packets (scored_part.h's
    // part_bit_rate), asked as a video ends whose scores are of a part of it
    // (scored_test_frames), so that BD-rate can rate them (KI-31). Nothing
    // where they cannot be read; left empty, such scores have no rate.
    std::function<std::optional<long long>(const VideoInfo& test, long long first, long long end,
                                           const CancelToken& cancel)>
        part_bit_rate;
};

// Calculates one task: `options` are the job's, with only the task's
// metrics turned on. run_vmaf in the app; a stand-in in the tests.
using TaskRunner = std::function<ComparisonResult(const VmafJob& job, const VmafOptions& options,
                                                  const ProgressCallback& on_progress,
                                                  const StatusCallback& on_status, const CancelToken& cancel)>;

// Calculates one perceptual task's metrics (`keys`) for a video, reporting
// through `hooks`, the GPU's metrics in one pass when `together`:
// run_perceptual_task in the app; a stand-in in the tests.
using PerceptualRunner = std::function<PerceptualTaskOutput(const VmafJob& job, const std::vector<std::string>& keys,
                                                            bool together, const PerceptualHooks& hooks,
                                                            const CancelToken& cancel)>;

}  // namespace vml
