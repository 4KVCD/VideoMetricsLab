// Per-video run state coordinating scheduler tasks, progress reporting, and result merging (private to vml_core).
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
#include "video_progress.h"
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
#include "vml/vmaf_job.h"

namespace vml::job_parts {

class Scheduler;

// Snapshot of why each unstarted task of a video is waiting (higher `number` is newer).
struct TaskWaits {
    unsigned long long number = 0;
    std::vector<std::optional<TaskWait>> tasks;
};

// Manages execution, progress, retries, and result assembly for a single video comparison job.
class JobRun {
public:
    JobRun(Scheduler& scheduler, std::size_t index, const VmafJob& job);

    std::size_t index() const { return index_; }
    std::size_t task_count() const { return tasks_.size(); }
    // Scheduler queue (CPU or GPU) that owns `task`.
    Device pool_of(std::size_t task) const {
        const MetricTask& planned = plan_[task];
        return planned.on_gpu() || planned.engine_lane ? Device::gpu : Device::cpu;
    }
    bool heavy_cpu(std::size_t task) const { return plan_[task].heavy_cpu; }
    // True if `task` is held in standby (queued later via take_again() only if needed).
    bool stands_by(std::size_t task) const { return plan_[task].stands_by(); }

    // Log prefix for this video (e.g. "Video 2 'label'").
    std::string name() const { return "Video " + std::to_string(index_ + 1) + " '" + job_.label + "'"; }
    // Multi-line summary of input files, planned tasks, and settings for logging.
    std::string describe() const;

    // Marks the video started on its first task and fires job_started; returns false if already cancelled.
    bool begin();

    // Applies a newer TaskWaits snapshot (must be called without the scheduler mutex held).
    void take_waits(const TaskWaits& waits);

    // Executes `task` and returns true if it was the video's last task; `gpu_room_mb` is available VRAM if on GPU.
    bool run_task(std::size_t task, std::optional<int> gpu_room_mb = std::nullopt);

    // Drains tasks scheduled to re-run (make_wrong_tasks_again) or promoted from standby (queue_vships_passes).
    std::vector<std::size_t> take_again();

    // Finalizes the video once all tasks end (retaining completed tasks' scores even when cancelled).
    void finish();

    bool finalized() const;
    bool has_results() const;

    // GPU scheduling cost for `task`.
    const GpuCost& gpu_cost(std::size_t task) const { return plan_[task].gpu_cost; }

private:
    // Runtime state for a single task.
    struct TaskState {
        // Completed result (either non-perceptual or perceptual).
        std::optional<ComparisonResult> result;
        std::optional<PerceptualTaskOutput> perceptual;
        std::exception_ptr error;  // Set on failure or cancellation.
        long long counted = 0;     // Cumulative frames reported across continuous passes.
        bool counts = false;       // True once at least one progress tick arrived since start/reset.
        bool named = false;        // True once a named pass started (name_pass).
        bool on_cpu = false;       // True after GPU fallback to CPU.
        // Subset of CPU-scorer metrics executing on GPU (from metrics_on_gpu status).
        std::vector<std::string> gpu_keys;
        // Metrics whose device placement has been explicitly reported.
        std::vector<std::string> placed_keys;
        std::optional<HardwareDecoding> decode;  // Last reported hardware-decoding plan.
        SoftwareDecodingWhy plan_why;            // Reasons streams stayed on CPU (decoding_why).
        bool on_vvdec_vulkan = false;            // True while VVC streams use vvdec-vulkan.
        bool ffmpeg_gpu_decoding = false;        // True if FFmpeg used unchecked GPU decoding for these scores.
        // True when scores are known to come from valid CPU-decoded frames after GPU decode was distrusted.
        bool right_pictures = false;
        // Completed pass timings and clock for the active pass.
        std::vector<PassTiming> timings;
        PassClock pass_clock;
        bool pass_gave_scores = false;  // True if the active pass emitted partial scores (report_pass).

        bool finished() const { return result.has_value() || perceptual.has_value(); }
    };

    // Human-readable task name for logs (e.g. "GPU metrics (SSIMULACRA2, CVVDP)").
    std::string task_name(std::size_t task) const;
    // Splits a task's metrics into primary metrics and co-scheduled CPU metrics for logging.
    std::pair<std::vector<std::string>, std::vector<std::string>> shown_keys(std::size_t task) const;
    // True if `task` may place VMAF-family metrics on GPU (false for tasks explicitly assigned CPU VMAF).
    bool vmaf_family_on_gpu(std::size_t task) const;
    // Checks for frame-pairing shortfalls without holding `mutex_` (skipped when cancelled).
    std::optional<FramesShort> check_frame_pairing();
    std::optional<long long> rate_of_the_part();
    ComparisonResult execute_task(std::size_t task);
    PerceptualTaskOutput execute_perceptual(std::size_t task);
    // Returns an earlier perceptual task's ComparisonCutShortError so sibling perceptual tasks fail fast.
    std::exception_ptr cut_short_before(std::size_t task) const;
    void report_progress(std::size_t task, long long current, long long total, double fps);
    void report_status(std::size_t task, const RunStatus& status);
    // Records an intermediate GPU pass output and emits updated partial results.
    void report_pass(std::size_t task, const PerceptualTaskOutput& output);
    // Discards and withdraws intermediate pass scores before restarting `task`.
    void drop_pass_scores(std::size_t task);
    // Returns tasks whose scores may be tainted by distrusted GPU decoding or mismatched black bars (mutex_ held).
    std::vector<std::size_t> made_from_wrong_pictures(std::optional<std::size_t> ended) const;
    // Resets and queues tainted tasks for CPU re-execution; returns true if any were queued (mutex_ held).
    bool make_wrong_tasks_again(std::size_t ended);
    // Resets `task` to unstarted and withdraws its scores (mutex_ held).
    void forget_task(std::size_t task);
    // Withdraws `own` scores (plus any derived metrics from `before`) and notifies listeners (mutex_ held).
    void withdraw(MetricResultSet own, const std::optional<ComparisonResult>& before);
    // Collects all scores currently produced by `task` or its passes (mutex_ held).
    MetricResultSet scores_of(std::size_t task) const;
    // Moves uncomputed co-scheduled Vship metrics from `task` to their standby passes (mutex_ held).
    void leave_to_vships_passes(std::size_t task, ComparisonResult* output, const std::string& why, Restart restart);
    // Splits largest co-scheduled Vship metrics to standby passes until `task` fits in `room_mb` (mutex_ held).
    void leave_what_does_not_fit(std::size_t task, int room_mb);
    // Transfers `keys` from VMAF `task` to standby task `own` and logs `why` (mutex_ held).
    void leave_to(std::size_t task, std::size_t own, const std::vector<std::string>& keys, const std::string& why,
                  Restart restart);
    // Queues non-empty standby Vship tasks after VMAF's pass frees VRAM and decoder slots (mutex_ held).
    void queue_vships_passes();
    // Records the start of a numbered perceptual GPU pass.
    void report_pass_start(std::size_t task, int number, int count, const std::vector<std::string>& keys);
    // Switches progress tracking for `keys` to CPU.
    void report_cpu(std::size_t task, const std::vector<std::string>& keys);
    // The following methods require `mutex_` to be held unless noted.
    std::optional<HardwareDecoding> shown_decoding(const TaskState& state) const;
    SoftwareDecodingWhy decode_why(const TaskState& state, const std::optional<HardwareDecoding>& shown) const;
    // Pushes the full VideoState snapshot to RunEvents::video_state.
    void send_state();
    // Applies a mutation to `video_`, logging any StateWriter error once without aborting the run.
    void tell_state(const std::function<void(StateWriter& video)>& change);
    // Marks any remaining unstarted tasks cancelled and finalizes `video_` with `end`.
    void end_state(VideoEnd end);
    // Updates the post-pass VideoStep (acquires `mutex_`).
    void does(VideoStep step);
    // Returns the terminal MetricEnd for `key` in finished `task`.
    MetricEnd metric_end(std::size_t task, const std::string& key) const;
    // Closes the current pass clock and starts a fresh attempt on GPU retry-alone or CPU fallback.
    void begin_another_attempt(std::size_t task, const RunStatus& status);
    // Closes the current pass as failed and resets counters for a full restart.
    void begin_anew(std::size_t task);
    // Opens a named pass for `keys`, optionally resetting the cumulative frame counter.
    void name_pass(std::size_t task, const std::vector<std::string>& keys, bool counts_anew);
    // Returns {message, stderr_tail} for a failed task.
    std::pair<std::string, std::string> why_failed(std::size_t task) const;
    // True if `task` or any of its passes produced a score for `key`.
    bool scored(std::size_t task, const std::string& key) const;
    std::optional<PerceptualTaskOutput> perceptual_so_far() const;
    std::optional<ComparisonResult> merged() const;
    bool saved_scores_fit() const;
    bool task_calculates(const std::string& key) const;
    void send_result_so_far() const;
    // Starts PassClock for `keys` continuing from TaskState::counted.
    void open_pass(std::size_t task, const std::vector<std::string>& keys);
    // Closes the active pass clock and records a PassTiming entry.
    void close_pass(std::size_t task, const std::string& end, std::optional<long long> frames = std::nullopt);
    // Emits RunEvents::job_facts once with final per-metric outcomes and pass timings.
    void send_facts(const std::optional<ComparisonResult>& result, const PerceptualFailures& failed);

    // Helpers for finish() (mutex_ held).
    // Returns failed task indices excluding those stopped by run-wide cancellation.
    std::vector<std::size_t> failures_to_report(bool cancelled) const;
    // Collects per-metric failures from completed tasks and mismatched cached scores.
    PerceptualFailures metric_failures(const std::optional<PerceptualTaskOutput>& perceptual) const;
    // Builds the final ComparisonResult with pairing and part-bitrate metadata, or nullopt if cancelled with no scores.
    std::optional<ComparisonResult> result_of(bool cancelled, bool perceptual_scored,
                                              const std::optional<FramesShort>& frames_short,
                                              std::optional<long long> part_rate) const;
    void log_pairing(const FramesShort& frames_short) const;
    // Records failures for YUV metrics that could not be combined due to mismatched frame sets.
    void add_unmade_yuv_failures(const ComparisonResult& result, const std::vector<std::size_t>& failed,
                                 PerceptualFailures& failed_metrics) const;
    // True if any task in `failed` satisfies `planned`.
    template <typename Predicate>
    bool any_task_failed(const std::vector<std::size_t>& failed, Predicate planned) const {
        return std::any_of(failed.begin(), failed.end(), [&](std::size_t task) { return planned(plan_[task]); });
    }
    // Controls whether per-metric failures precede or follow task-level failures in failures_by_metric().
    enum class FailureOrder { metrics_first, tasks_first };
    // Merges per-metric and failed-task reasons into one entry per failed metric.
    PerceptualFailures failures_by_metric(const PerceptualFailures& failed_metrics,
                                          const std::vector<std::size_t>& failed, FailureOrder order) const;
    // Releases per-task results after merging so long queues do not hold scores twice.
    void release_task_results();
    // Logs the final outcome and fires job_finished, job_partially_failed, job_failed, or cancelled.
    void report_outcome(const std::optional<ComparisonResult>& result, const std::vector<std::size_t>& failed,
                        const PerceptualFailures& failed_metrics, bool cancelled) const;
    void report_no_result(const std::vector<std::size_t>& failed, bool cancelled) const;
    void report_partial(const ComparisonResult& result, const std::string& metrics,
                        const std::vector<std::size_t>& failed, const PerceptualFailures& failed_metrics) const;

    Scheduler& scheduler_;
    const std::size_t index_;
    const VmafJob& job_;
    // Arranged task plan (mutated under `mutex_` only when leave_to() splits Vship metrics off VMAF).
    std::vector<MetricTask> plan_;
    // Per-job child CancelToken (stopped by run-wide cancel or JobScheduler::cancel_job).
    const CancelToken& cancel_;
    VmafOptions options_;  // Job options initialized in begin().
    // Guards all mutable fields below and serializes outbound callbacks so newer states cannot be overtaken.
    mutable std::mutex mutex_;
    std::vector<TaskState> tasks_;
    // Structured pass-level UI state synchronized with `tasks_`.
    StateWriter video_;
    bool state_fault_logged_ = false;
    VideoProgress progress_;
    // Completed GPU perceptual pass outputs while their parent task is still running.
    std::vector<std::pair<std::size_t, PerceptualTaskOutput>> pass_outputs_;
    std::vector<std::size_t> failed_;  // Failed task indices in failure order.
    std::size_t finished_tasks_ = 0;
    std::vector<std::size_t> again_;  // Pending tasks for take_again().
    bool begun_ = false;
    bool claimed_ = false;    // Result of begin().
    bool finalized_ = false;  // True once finish() has run.
    bool facts_sent_ = false;
    unsigned long long waits_number_ = 0;  // Sequence number of the last applied TaskWaits.
    // Start timestamps recorded in begin() (run clock, prior paused seconds, UTC string).
    double began_ = 0.0;
    double paused_before_ = 0.0;
    std::string started_utc_;

public:
    // Finalizes UI state and facts for a video stopped before finish() (called after lanes join).
    void report_stopped(VideoEnd end);
};

}  // namespace vml::job_parts
