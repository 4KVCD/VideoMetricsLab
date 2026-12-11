// One video of a run: its tasks, which the scheduler's lanes run (scheduler.h), their
// progress, and the result they make together. Private to vml_core.
#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <exception>
#include <mutex>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "state_writer.h"
#include "vml/cancel.h"
#include "vml/device.h"
#include "vml/ffmpeg_run.h"
#include "vml/gpu_share.h"
#include "vml/hardware_decoding.h"
#include "vml/options.h"
#include "vml/pass_clock.h"
#include "vml/perceptual.h"
#include "vml/results.h"
#include "vml/run_record.h"
#include "vml/task_kinds.h"
#include "vml/task_plan.h"
#include "vml/task_snapshot.h"
#include "vml/vmaf_job.h"

namespace vml::job_parts {

class Scheduler;

// What each of a video's tasks waits for, none for those a lane has taken. The greater `number` is the later.
struct TaskWaits {
    unsigned long long number = 0;
    std::vector<std::optional<TaskWait>> tasks;
};

// Whether a task ended because it was cancelled.
bool is_cancel(const std::exception_ptr& error);

// One video: its tasks, which the scheduler's CPU and GPU lanes run, their
// progress, and the result they make together (the Python app's JobRun).
class JobRun {
public:
    JobRun(Scheduler& scheduler, std::size_t index, const VmafJob& job);

    std::size_t index() const { return index_; }
    std::size_t task_count() const { return tasks_.size(); }
    // The queue the task waits in.
    Device pool_of(std::size_t task) const {
        const MetricTask& planned = plan_[task];
        return planned.on_gpu() || planned.engine_lane ? Device::gpu : Device::cpu;
    }
    bool heavy_cpu(std::size_t task) const { return plan_[task].heavy_cpu; }

    // The video's name in the log: "Video 2 'label'".
    std::string name() const { return "Video " + std::to_string(index_ + 1) + " '" + job_.label + "'"; }
    // The video's files, what will be calculated and how, for the log.
    std::string describe() const;

    // Starts the video when a lane takes its first task: decides its share
    // of the cores and sends job_started. False when the run was cancelled
    // first. Only the first call does anything; later calls return its
    // answer.
    bool begin();

    // What its tasks wait for now, as the scheduler has worked it out. Not called with the scheduler's lock held: it
    // takes the video's, which the video holds while it tells its receivers.
    void take_waits(const TaskWaits& waits);

    // Runs one task. True when it was the video's last task to end.
    bool run_task(std::size_t task);

    // The finished tasks that are to be made again since it was last asked (make_wrong_tasks_again): they go back to
    // their queues.
    std::vector<std::size_t> take_again();

    // Reports the video's result once all of its tasks have ended, or why it
    // failed. In a cancelled run, the tasks that had finished are still its
    // result: a video's GPU metrics are often done long before its CPU
    // metrics, and cancelling must not throw them away.
    void finish();

    bool finalized() const;
    bool has_results() const;

    // What task `task` takes of a GPU pass (MetricTask::gpu_cost).
    const GpuCost& gpu_cost(std::size_t task) const { return plan_[task].gpu_cost; }

private:
    // How far a task is: frames done, frames expected, frames per second.
    struct Counts {
        long long current = 0;
        long long total = 0;
        double fps = 0.0;
    };

    // One task as it runs.
    struct TaskState {
        // Once it has finished: FFmpeg's or VMAF's result, or a perceptual
        // task's output.
        std::optional<ComparisonResult> result;
        std::optional<PerceptualTaskOutput> perceptual;
        std::exception_ptr error;  // once it has failed or was cancelled
        std::optional<Counts> progress;
        long long counted = 0;  // its scorer's count over the passes that go on counting from each other
        // The task's metrics the CPU is calculating since the GPU failed;
        // its progress figures are then theirs.
        std::vector<std::string> cpu_keys;
        // Those of its CPU scorers' metrics the GPU calculates (metrics_on_gpu).
        std::vector<std::string> gpu_keys;
        // Every metric a scorer has said the place of (metrics_on_gpu), on the GPU or not.
        std::vector<std::string> placed_keys;
        // The metrics of each of its passes (Vship's: planned at the start,
        // then updated as each starts), and the pass under way: its number,
        // how many there are, and the progress count it started at.
        std::optional<std::vector<std::vector<std::string>>> passes;
        std::optional<std::array<long long, 3>> phase;
        std::optional<TaskWait> wait;  // while no lane has taken it
        // Whether the pass under way has counted a frame (TaskSnapshot's), and until then why metrics start again.
        bool pass_counts = false;
        long long expected = 0;  // the frames last expected (TaskSnapshot's)
        Restart restart = Restart::none;
        std::vector<std::string> restarting;
        std::vector<std::string> to_cpu;
        // What its latest status says it does, and how far that is; its latest fallback (TaskSnapshot's).
        Activity activity = Activity::none;
        std::optional<StepProgress> activity_progress;
        std::optional<FallbackNote> note;
        std::optional<HardwareDecoding> decode;  // the last decode plan a status named
        SoftwareDecodingWhy plan_why;            // why the run's last plan left videos in software (decoding_why)
        bool on_vvdec_vulkan = false;            // its VVC videos are decoded on the GPU (a vvdec_used status)
        bool ffmpeg_gpu_decoding = false;        // FFmpeg decoded a video on the GPU, unchecked, for scores it has
        // Known to come from right pictures though the GPU's decoding was found wrong: decoded on the CPU
        // (gpu_decoding_off), or it has ended since
        bool right_pictures = false;
        // Its passes' times: those that ended, and the one under way.
        std::vector<PassTiming> timings;
        PassClock pass_clock;
        bool pass_gave_scores = false;  // whether the one under way has told its scores (report_pass)

        bool finished() const { return result.has_value() || perceptual.has_value(); }
    };

    // A task's name in the log: "GPU metrics (SSIMULACRA2, CVVDP)".
    std::string task_name(std::size_t task) const;
    // A task's metrics as the log and the run line show them: those scored in
    // its own place, and those the CPU scores beside them.
    std::pair<std::vector<std::string>, std::vector<std::string>> shown_keys(std::size_t task) const;
    // Whether the task's run may put VMAF's family (CAMBI, CIEDE2000, MS-SSIM, VMAF U and V, HDR VMAF's features) on
    // the GPU: the run's choice, except in a CPU task the planner gave VMAF, NEG or v1 (plan_tasks), or one
    // split from it (vmaf_on_cpu), which stays on the CPU. The run's own placement (models_on_gpu), seeing
    // only this task's metrics, might otherwise move them to the GPU. A CPU task without them keeps the
    // choice: HDR VMAF's features go to the GPU with it (hdr_plan).
    bool vmaf_family_on_gpu(std::size_t task) const;
    // Whether the video's frames may have been paired out of step
    // (frame_pairing.h), as it ends: seen from its result at no cost, and
    // counted (RunEvents::count_frames, which may read whole files) without
    // mutex_ held. A cancelled run checks nothing: the saved result's verdict.
    std::optional<FramesShort> check_frame_pairing();
    std::optional<long long> rate_of_the_part();
    ComparisonResult execute_task(std::size_t task);
    PerceptualTaskOutput execute_perceptual(std::size_t task);
    // For one of Vship's tasks, the error of another of them that found a video ending early
    // (ComparisonCutShortError): this one would decode the videos as far to find the same.
    std::exception_ptr cut_short_before(std::size_t task) const;
    void report_progress(std::size_t task, long long current, long long total, double fps);
    void report_status(std::size_t task, const RunStatus& status);
    // Keeps the scores of a GPU pass that finished while its task still runs,
    // and sends the video's result so far.
    void report_pass(std::size_t task, const PerceptualTaskOutput& output);
    // Forgets them, and withdraws them from the result so far: the task is made again from its start.
    void drop_pass_scores(std::size_t task);
    // With mutex_ held, once the GPU's video decoding was found wrong: the tasks that have ended, also those that
    // failed after a pass, whose scores may come from wrong pictures, as FFmpeg decoded them on the GPU, or whose
    // black bars are not those of `ended`, found since from the CPU's.
    std::vector<std::size_t> made_from_wrong_pictures(std::optional<std::size_t> ended) const;
    // With mutex_ held, as task `ended` ends: has those made again (take_again), their videos decoded on the CPU.
    // Whether there are any.
    bool make_wrong_tasks_again(std::size_t ended);
    // With mutex_ held: task `task`, which has ended, as if it had not begun, its scores withdrawn.
    void forget_task(std::size_t task);
    // With mutex_ held: the scores `own`, forgotten just now, are withdrawn (RunEvents::scores_withdrawn), with those
    // made from them, which `before`, the result so far with them, had.
    void withdraw(MetricResultSet own, const std::optional<ComparisonResult>& before);
    // With mutex_ held: what task `task`, or its finished passes, scored.
    MetricResultSet scores_of(std::size_t task) const;
    // The state of a task that has not begun.
    TaskState fresh_state(std::size_t task) const;
    // Records a GPU pass as it starts: the metrics it scores, and the task's
    // progress count then, from which the pass's own is counted.
    void report_pass_start(std::size_t task, int number, int count, const std::vector<std::string>& keys);
    // From now on the task's progress figures are the CPU's, for `keys`.
    void report_cpu(std::size_t task, const std::vector<std::string>& keys);
    // The rest are called with mutex_ held.
    std::vector<TaskSnapshot> snapshots() const;
    // Whether task `task`, under way, may still score its metric `key`.
    bool may_still_score(std::size_t task, const std::string& key) const;
    // The metrics still to do of the video's tasks `tasks`.
    std::vector<std::string> metrics_left(const std::vector<std::size_t>& tasks) const;
    std::optional<HardwareDecoding> shown_decoding(const TaskState& state) const;
    SoftwareDecodingWhy decode_why(const TaskState& state, const std::optional<HardwareDecoding>& shown) const;
    // Task `task`'s snapshot for its metrics `keys`, as a task of `kind` shown in `lane`.
    TaskSnapshot snapshot_of(std::size_t task, TaskKind kind, Device lane, const std::vector<std::string>& keys) const;
    void send_snapshots() const;
    void send_state() const;
    // Changes what the video is said to do. A fault in that is logged, once, and never ends a run.
    void tell_state(const std::function<void(StateWriter& video)>& change);
    // The video's state has ended as `end`. What no lane came to do is canceled.
    void end_state(VideoEnd end);
    // Without mutex_ held: the video is at `step` of what follows its passes.
    void does(VideoStep step);
    // How metric `key` of task `task`, which has ended, came out.
    MetricEnd metric_end(std::size_t task, const std::string& key) const;
    // With mutex_ held: where `status` says that what failed on the GPU runs there once more, alone, or goes to the
    // CPU, the pass under way ends with what it counted. The next one's time and speed are its own.
    void begin_another_attempt(std::size_t task, const RunStatus& status);
    // With mutex_ held: the pass under way ends without scores, and what the task calculates begins once more, from 0.
    void begin_anew(std::size_t task);
    // With mutex_ held: a pass of `keys` begins: the one that begin_anew or the task's start opened, or the next one,
    // whose frames go on counting from the last one's or begin at 0 (`counts_anew`).
    void name_pass(std::size_t task, const std::vector<std::string>& keys, bool counts_anew);
    // Why the task failed, and the end of the tool's error output.
    std::pair<std::string, std::string> why_failed(std::size_t task) const;
    // Whether the task, or one of its finished passes, scored `key`.
    bool scored(std::size_t task, const std::string& key) const;
    std::optional<PerceptualTaskOutput> perceptual_so_far() const;
    std::optional<ComparisonResult> merged() const;
    bool saved_scores_fit() const;
    bool task_calculates(const std::string& key) const;
    void send_result_so_far() const;
    // A pass of `task` begins with `keys`, its frames counted on from TaskState::counted.
    void open_pass(std::size_t task, const std::vector<std::string>& keys);
    // The pass under way, if any, ends as `end`, or as done where it has given scores. `frames`, where given, is how
    // many it compared (a finished task's result's).
    void close_pass(std::size_t task, const std::string& end, std::optional<long long> frames = std::nullopt);
    // Sends the video's facts, once: each metric's outcome from `result`
    // and the metrics that failed (`failed`, each with why).
    void send_facts(const std::optional<ComparisonResult>& result, const PerceptualFailures& failed);

    // finish's steps, in the order it calls them (mutex_ held).
    // The failed tasks to report, in the order they failed: all but those the run's cancel stopped.
    std::vector<std::size_t> failures_to_report(bool cancelled) const;
    // The metrics that failed while the rest of their task finished (in `perceptual`, Vship's so far, or a task's
    // result), or that the video's saved scores, made with other black bars, leave unmade.
    PerceptualFailures metric_failures(const std::optional<PerceptualTaskOutput>& perceptual) const;
    // The video's result with the frames' pairing and the part's bitrate; none where the run was cancelled before
    // any of its tasks finished (`perceptual_scored`: a Vship pass has).
    std::optional<ComparisonResult> result_of(bool cancelled, bool perceptual_scored,
                                              const std::optional<FramesShort>& frames_short,
                                              std::optional<long long> part_rate) const;
    void log_pairing(const FramesShort& frames_short) const;
    // Adds the YUV metrics that `result` lacks and nothing failed: their parts were not scored on the same frames.
    void add_unmade_yuv_failures(const ComparisonResult& result, const std::vector<std::size_t>& failed,
                                 PerceptualFailures& failed_metrics) const;
    // Whether one of the `failed` tasks was planned to calculate what `planned` says.
    template <typename Predicate>
    bool any_task_failed(const std::vector<std::size_t>& failed, Predicate planned) const {
        return std::any_of(failed.begin(), failed.end(), [&](std::size_t task) { return planned(plan_[task]); });
    }
    // Where failures_by_metric puts the metrics of the failed tasks: after `failed_metrics` (the facts' order) or
    // before them (job_partially_failed's).
    enum class FailureOrder { metrics_first, tasks_first };
    // Each failed metric once with why: `failed_metrics` and the metrics of the `failed` tasks. A metric in both
    // keeps the reason of `failed_metrics` (in its task's place, tasks_first); of one in two failed tasks, the
    // later task's.
    PerceptualFailures failures_by_metric(const PerceptualFailures& failed_metrics,
                                          const std::vector<std::size_t>& failed, FailureOrder order) const;
    // The tasks' own results are not needed once the video's is made: a long list would otherwise hold every
    // video's scores twice.
    void release_task_results();
    // Sends job_finished, job_partially_failed or job_failed (or the run's cancel), and logs it.
    void report_outcome(const std::optional<ComparisonResult>& result, const std::vector<std::size_t>& failed,
                        const PerceptualFailures& failed_metrics, bool cancelled) const;
    void report_no_result(const std::vector<std::size_t>& failed, bool cancelled) const;
    void report_partial(const ComparisonResult& result, const std::string& metrics,
                        const std::vector<std::size_t>& failed, const PerceptualFailures& failed_metrics) const;

    Scheduler& scheduler_;
    const std::size_t index_;
    const VmafJob& job_;
    // Its tasks as the scheduler runs them (arranged_tasks): the job's, with each Vship metric in a task of its
    // own unless they run in one pass, and each GPU task's cost of a pass.
    const std::vector<MetricTask> plan_;
    // What its tasks run on: a child of the run's token (Scheduler::job_cancels),
    // stopped with the run or alone (JobScheduler::cancel_job). Its own
    // decisions (cancelled or failed, its facts) are the run's token's.
    const CancelToken& cancel_;
    VmafOptions options_;  // the job's, with its share of the cores (set by begin)
    // Guards what follows. The tasks report from their own threads, and the
    // events are sent with it held: a snapshot built first but sent last
    // would leave the line showing an older state, and a result so far sent
    // after the finished result would replace it.
    mutable std::mutex mutex_;
    std::vector<TaskState> tasks_;
    // What the video does, in terms of its passes, written by the same reports as tasks_.
    StateWriter video_;
    bool state_fault_logged_ = false;
    // The scores of the GPU passes of Vship's task that have finished while
    // the task still runs.
    std::vector<std::pair<std::size_t, PerceptualTaskOutput>> pass_outputs_;
    std::vector<std::size_t> failed_;  // the tasks that failed, in the order they did
    std::size_t finished_tasks_ = 0;
    std::vector<std::size_t> again_;  // take_again's
    bool begun_ = false;
    bool claimed_ = false;    // begin's answer
    bool finalized_ = false;  // whether its result or failure has been sent
    bool facts_sent_ = false;
    unsigned long long waits_number_ = 0;  // of the waits it has (take_waits)
    // When it started (begin): the run's clock, its paused time then, and in UTC.
    double began_ = 0.0;
    double paused_before_ = 0.0;
    std::string started_utc_;

public:
    // Ends the state, as `end`, of a video that a cancel, or an event's
    // receiver that failed, stopped before it had a result, and sends its
    // facts, unless they were sent (Scheduler::run, once the lanes have
    // ended).
    void report_stopped(VideoEnd end);
};

}  // namespace vml::job_parts
