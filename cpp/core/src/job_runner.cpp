#include "vml/bd_rate_report.h"
#include "vml/job_runner.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <exception>
#include <future>
#include <memory>
#include <mutex>
#include <set>
#include <thread>

#include "vml/app_log.h"
#include "vml/append.h"
#include "vml/chroma_vmaf.h"
#include "vml/crop_detect.h"
#include "vml/ffmpeg_run.h"
#include "vml/geometry.h"
#include "vml/gpu_cpu_metrics.h"
#include "vml/gpu_decoders.h"
#include "vml/gpu_frames.h"
#include "vml/gpu_vmaf.h"
#include "vml/hardware_decoding.h"
#include "vml/isolated.h"
#include "vml/libvmaf.h"
#include "vml/libvmaf_cpu.h"
#include "vml/metrics.h"
#include "vml/number_format.h"
#include "vml/perceptual.h"
#include "vml/platform/system.h"
#include "vml/python_text.h"
#include "vml/result_json.h"
#include "vml/size_changes.h"
#include "vml/time_format.h"
#include "vml/vmaf_v1_gpu.h"
#include "vml/vship.h"

namespace vml {

namespace {

// Whether a run cutting `source_crop` and `distorted_crop` from `source` and
// `distorted` scores the picture `saved` was scored on: the same boxes, or
// none and a box of the whole frame, which every route cuts as none.
bool cuts_as_saved(const ComparisonResult& saved, const VideoInfo& source, const VideoInfo& distorted,
                   const std::optional<CropBox>& source_crop, const std::optional<CropBox>& distorted_crop) {
    const auto same_box = [](const std::optional<CropBox>& first, const std::optional<CropBox>& second,
                             const VideoInfo& info) {
        const auto [width, height] = info.frame_size();
        const auto cuts_nothing = [&](const std::optional<CropBox>& box) { return !box || box->is_noop(width, height); };
        return first == second || (cuts_nothing(first) && cuts_nothing(second));
    };
    return same_box(saved.source_crop, source_crop, source) && same_box(saved.distorted_crop, distorted_crop, distorted);
}

// Why a saved score is not kept beside a run's new scores (JobRun::saved_scores_fit).
constexpr const char* saved_with_other_black_bars =
    "Its saved score was made with other black bars: it is calculated again on the next run.";

bool contains(const std::vector<std::string>& keys, std::string_view key) {
    return std::find(keys.begin(), keys.end(), key) != keys.end();
}

// `key` as the video's metrics (`asked`) name it: a plane not asked for
// itself, which plan_tasks calculates with its metric, by its metric (VMAF
// YUV for its U and V).
std::string name_as_asked(const std::string& key, const std::vector<std::string>& asked) {
    const MetricDefinition* metric = find_metric(key);
    return metric != nullptr && metric->is_plane() && !contains(asked, key) ? std::string(metric->plane_of) : key;
}

// A task's `keys` as the video's metrics (`asked`) name them (name_as_asked),
// each once.
std::vector<std::string> as_asked(const std::vector<std::string>& keys, const std::vector<std::string>& asked) {
    std::vector<std::string> named;
    for (const std::string& key : keys) {
        const std::string name = name_as_asked(key, asked);
        if (!contains(named, name)) {
            named.push_back(name);
        }
    }
    return named;
}

// VMAF YUV (MSU's YUV-VMAF 6:1:1), (6 VMAF + U + V) / 8 of each frame, and
// its Y, VMAF's score, where `asked` asks for them and `results` has what
// they are made from but not them (a saved one stands). Its Y is made with
// it, as its U and V are kept, to be saved with it (with_planes). Nothing
// where VMAF and its U and V were not scored on the same frames: finish()
// says why.
void make_vmaf_yuv(MetricResultSet& results, const std::vector<std::string>& asked) {
    const FrameMetricResult* vmaf = results.frame("vmaf");
    const FrameMetricResult* u = results.frame(vmaf_u_key);
    const FrameMetricResult* v = results.frame(vmaf_v_key);
    bool made = false;
    if (contains(asked, "vmaf_yuv") && !results.has("vmaf_yuv") && vmaf && u && v && u->frame == vmaf->frame &&
        v->frame == vmaf->frame) {
        // The planes' provenance: VMAF's model, scored by the app's libvmaf.
        FrameMetricResult yuv{"vmaf_yuv", vmaf->frame, vmaf->time, {}, u->provenance, u->av1_grain_dav1d};
        yuv.values.reserve(vmaf->values.size());
        for (std::size_t frame = 0; frame < vmaf->values.size(); ++frame) {
            const double sum = 6.0 * vmaf->values[frame] + u->values[frame] + v->values[frame];
            yuv.values.push_back(static_cast<float>(to_6_decimals(sum / 8.0)));
        }
        results.add(std::move(yuv));
        made = true;
    }
    if ((made || contains(asked, "vmaf_yuv_y")) && !results.has("vmaf_yuv_y") && vmaf) {
        FrameMetricResult y = *vmaf;
        y.key = "vmaf_yuv_y";
        results.add(std::move(y));
    }
}

// A 6:1:1 metric of the CPU's libvmaf and its planes' keys (made_of_exact_planes).
struct PlanesMetric {
    std::string_view key, y, u, v;
};
constexpr std::array<PlanesMetric, 3> planes_metrics{{{"psnr_yuv", "psnr_yuv_y", "psnr_yuv_u", "psnr_yuv_v"},
                                                      {"psnr_yuv_mse", "psnr_yuv_y", "psnr_yuv_u", "psnr_yuv_v"},
                                                      {"ssim_yuv", "ssim_yuv_y", "ssim_yuv_u", "ssim_yuv_v"}}};

bool has_exact(const FrameMetricResult* result) {
    return result != nullptr && !result->exact.empty() && result->exact.size() == result->values.size();
}

// The Y plane `y` with its scores as calculated (FrameMetricResult::exact),
// under its own key or as the plain metric it is (saved_as: PSNR's for
// PSNR YUV's Y), if `results` has it so.
const FrameMetricResult* exact_luma(const MetricResultSet& results, std::string_view y) {
    for (const std::string_view key : {y, saved_as(y)}) {
        if (const FrameMetricResult* plane = results.frame(std::string(key)); has_exact(plane)) {
            return plane;
        }
    }
    return nullptr;
}

// PSNR YUV, PSNR YUV (MSE) and SSIM YUV where `asked` asks for them and
// `results` has their Y, U and V with their scores as calculated but not
// them: a run that had the Y saved calculates the U and V alone
// (plan_tasks). Each frame's score is yuv_score's, the sum and rounding of
// the run of all three planes, so it is that run's score; the Y is added
// under its plane's key too, as that run gives it. Nothing where the three
// were not scored on the same frames: finish() says why.
void make_611(MetricResultSet& results, const std::vector<std::string>& asked) {
    for (const PlanesMetric& metric : planes_metrics) {
        const std::string key(metric.key);
        const FrameMetricResult* y = exact_luma(results, metric.y);
        const FrameMetricResult* u = results.frame(std::string(metric.u));
        const FrameMetricResult* v = results.frame(std::string(metric.v));
        if (!contains(asked, key) || results.has(key) || y == nullptr || !has_exact(u) || !has_exact(v) ||
            u->frame != y->frame || v->frame != y->frame) {
            continue;
        }
        // The planes' provenance: the app's libvmaf, as it scores all three.
        FrameMetricResult made{key, y->frame, y->time, {}, u->provenance, u->av1_grain_dav1d};
        made.values.reserve(y->exact.size());
        for (std::size_t frame = 0; frame < y->exact.size(); ++frame) {
            made.values.push_back(static_cast<float>(yuv_score(key, y->exact[frame], u->exact[frame], v->exact[frame])));
        }
        if (!results.has(std::string(metric.y))) {
            FrameMetricResult plane = *y;
            plane.key = std::string(metric.y);
            results.add(std::move(plane));
        }
        results.add(std::move(made));
    }
}

// A task's result with each metric on the frames the video's request covers
// (the Python app's as_requested). FFmpeg's metrics cover every
// n_subsample-th frame when libvmaf calculates any of them, and XPSNR alone
// covers every frame. XPSNR in one FFmpeg run with libvmaf's metrics is
// reported for the frames libvmaf's log has. Scored apart from them, beside
// VMAF on the GPU, it comes back for every frame, and kept that way it would
// fall off the shared frames, out of the table and the CSV.
void conform(ComparisonResult& result, const VmafJob& job) {
    const bool libvmaf = std::any_of(job.metric_keys.begin(), job.metric_keys.end(), [](const std::string& key) {
        return key != "xpsnr" && metric_definition(key).ffmpeg_binding;
    });
    const int step = libvmaf ? job.options.n_subsample : 1;
    if (step <= 1) {
        return;
    }
    MetricResultSet conformed;
    for (const std::string& key : result.metric_results.keys()) {
        if (const FrameMetricResult* frame = result.metric_results.frame(key)) {
            conformed.add(sampled_every(*frame, step));
        } else {
            conformed.add(*result.metric_results.sequence(key));
        }
    }
    result.metric_results = std::move(conformed);
}

// Why a task failed, and the end of the tool's error output.
std::pair<std::string, std::string> failure_of(const std::exception_ptr& error) {
    try {
        std::rethrow_exception(error);
    } catch (const VmafRunError& failure) {
        return {failure.what(), failure.stderr_tail()};
    } catch (const PerceptualRunError& failure) {
        return {failure.what(), failure.stderr_tail()};
    } catch (const std::exception& failure) {
        return {failure.what(), ""};
    } catch (...) {
        return {"an unknown error", ""};
    }
}

bool is_cancel(const std::exception_ptr& error) {
    try {
        std::rethrow_exception(error);
    } catch (const Cancelled&) {
        return true;
    } catch (...) {
        return false;
    }
}

bool has_failure(const PerceptualFailures& failures, const std::string& key) {
    return vml::failure_of(failures, key) != nullptr;  // perceptual.h's, which failure_of above hides
}

const app_log::Logger logger("vml.job_runner");

// A video's format, for the log: "3840x2160 23.976 fps vvc yuv420p10le HDR
// PQ, 1:45:36".
std::string media_text(const VideoInfo& info) {
    const std::string hdr = info.color_transfer == "smpte2084"      ? " HDR PQ"
                            : info.color_transfer == "arib-std-b67" ? " HDR HLG"
                                                                    : "";
    return std::to_string(info.width) + "x" + std::to_string(info.height) + " " + format_fixed(info.fps, 3) +
           " fps " + info.codec_name + " " + info.pix_fmt + hdr + ", " + format_hms(info.duration);
}

// The end of the tool's error output, for the log.
std::string stderr_note(const std::string& tail) { return tail.empty() ? "" : "\nLast output:\n" + tail; }

// How long since `started`, for the log: "0:01:05".
std::string took_since(std::chrono::steady_clock::time_point started) {
    return format_hms(std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count());
}

// A place's slot in the scheduler's arrays of one entry per place (Scheduler::queues_, busy_).
constexpr std::size_t slot_of(Place place) { return place == Place::gpu ? 1 : 0; }

// A task's metrics but those scored beside them (MetricTask::cpu_beside).
std::vector<std::string> own_keys(const MetricTask& task) {
    std::vector<std::string> keys;
    for (const std::string& key : task.metric_keys) {
        if (!contains(task.cpu_beside, key)) {
            keys.push_back(key);
        }
    }
    return keys;
}

class Scheduler;

std::optional<std::pair<int, int>> planned_size(const VideoInfo& source, const VideoInfo& test,
                                                const VmafOptions& options);

// A job's tasks as the scheduler runs them (arrange_gpu_tasks), costed at the size compared at where it is known
// before the run, else the source's.
std::vector<MetricTask> arranged_tasks(const VmafJob& job, bool gpu_metrics_together, int gpu_capacity) {
    std::optional<std::pair<int, int>> size;
    try {
        size = planned_size(job.source_info, job.distorted_info, job.options);
    } catch (const std::exception&) {
        // Not known before the run (its run says why): the source's size
    }
    return arrange_gpu_tasks(job.tasks, gpu_metrics_together, gpu_capacity,
                             size ? size->first : job.source_info.width, size ? size->second : job.source_info.height);
}

// One video: its tasks, which the scheduler's CPU and GPU lanes run, their
// progress, and the result they make together (the Python app's JobRun).
class JobRun {
public:
    JobRun(Scheduler& scheduler, std::size_t index, const VmafJob& job);

    std::size_t index() const { return index_; }
    std::size_t task_count() const { return tasks_.size(); }
    // The queue the task waits in.
    Place pool_of(std::size_t task) const {
        const MetricTask& planned = plan_[task];
        return planned.on_gpu() || planned.engine_lane ? Place::gpu : Place::cpu;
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

    // Runs one task. True when it was the video's last task to end.
    bool run_task(std::size_t task);

    // Reports the video's result once all of its tasks have ended, or why it
    // failed. In a cancelled run, the tasks that had finished are still its
    // result: a video's GPU metrics are often done long before its CPU
    // metrics, and cancelling must not throw them away.
    void finish();

    bool finalized() const;
    bool has_results() const;

    // Changed under the scheduler's lock: whether the video is in progress,
    // and which of its tasks a lane has taken.
    bool started = false;
    std::vector<bool> admitted;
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
        std::optional<Place> waiting_for;  // while it waits
        RunStatus step;           // its latest status
        std::optional<HardwareDecoding> decode;  // the last decode plan a status named
        SoftwareDecodingWhy plan_why;            // why the run's last plan left videos in software (decoding_why)
        bool on_vvdec_vulkan = false;            // its VVC videos are decoded on the GPU (a vvdec_used status)
        // Its passes' times: those that ended, and the one under way (while
        // `open`): its metrics, and the run's clock, paused time and the
        // task's progress count at its start.
        std::vector<PassTiming> timings;
        bool open = false;
        std::vector<std::string> pass_keys;
        double pass_began = 0.0;
        double pass_paused_before = 0.0;
        long long pass_frames_before = 0;
        // The run's clock, paused time and the task's progress count at its first progress report
        std::optional<double> pass_first_frame;
        double pass_paused_at_first_frame = 0.0;
        long long pass_count_at_first_frame = 0;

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
    void report_progress(std::size_t task, long long current, long long total, double fps);
    void report_status(std::size_t task, const RunStatus& status);
    // Keeps the scores of a GPU pass that finished while its task still runs,
    // and sends the video's result so far.
    void report_pass(std::size_t task, const PerceptualTaskOutput& output);
    // Records a GPU pass as it starts: the metrics it scores, and the task's
    // progress count then, from which the pass's own is counted.
    void report_pass_start(std::size_t task, int number, int count, const std::vector<std::string>& keys);
    // From now on the task's progress figures are the CPU's, for `keys`.
    void report_cpu(std::size_t task, const std::vector<std::string>& keys);
    // The rest are called with mutex_ held.
    std::vector<TaskSnapshot> snapshots() const;
    std::optional<HardwareDecoding> shown_decoding(const TaskState& state) const;
    SoftwareDecodingWhy decode_why(const TaskState& state, const std::optional<HardwareDecoding>& shown) const;
    // Task `task`'s snapshot for its metrics `keys`, as a task of `kind` shown in `lane`.
    TaskSnapshot snapshot_of(std::size_t task, TaskKind kind, Place lane, const std::vector<std::string>& keys) const;
    void send_snapshots() const;
    std::optional<PerceptualTaskOutput> perceptual_so_far() const;
    std::optional<ComparisonResult> merged() const;
    bool saved_scores_fit() const;
    bool task_calculates(const std::string& key) const;
    void send_result_so_far() const;
    // A pass of `task` begins with `keys`; the one under way ends as `end`.
    void open_pass(std::size_t task, const std::vector<std::string>& keys);
    // `frames`, where given, is how many it compared (a finished task's result's).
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
    // Its tasks as the scheduler runs them (arranged_tasks): the job's, with Vship's metrics each in a task of its
    // own where they may run side by side, and each GPU task's cost of a pass.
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
    // The scores of the GPU passes of Vship's task that have finished while
    // the task still runs.
    std::vector<std::pair<std::size_t, PerceptualTaskOutput>> pass_outputs_;
    std::vector<std::size_t> failed_;  // the tasks that failed, in the order they did
    std::size_t finished_tasks_ = 0;
    bool begun_ = false;
    bool claimed_ = false;    // begin's answer
    bool finalized_ = false;  // whether its result or failure has been sent
    bool facts_sent_ = false;
    // When it started (begin): the run's clock, its paused time then, and in UTC.
    double began_ = 0.0;
    double paused_before_ = 0.0;
    std::string started_utc_;

public:
    // Sends the facts of a video a cancel stopped before it had a result,
    // its metrics cancelled, unless they were sent (Scheduler::run, once the
    // lanes have ended).
    void report_stopped();
};

// `count` children of `cancel`, one for each job.
std::vector<CancelToken> job_tokens(const CancelToken& cancel, std::size_t count) {
    std::vector<CancelToken> tokens;
    tokens.reserve(count);
    for (std::size_t index = 0; index < count; ++index) {
        tokens.push_back(cancel.child());
    }
    return tokens;
}

// Runs a list of videos' tasks in the CPU's and the GPU's queues (the
// Python app's JobScheduler).
class Scheduler {
public:
    Scheduler(const std::vector<VmafJob>& jobs, const RunEvents& events, const TaskRunner& runner,
              const PerceptualRunner& perceptual, bool gpu_metrics_together, int gpu_capacity,
              const CancelToken& cancel)
        : events(events),
          runner(runner),
          perceptual_runner(perceptual),
          gpu_metrics_together(gpu_metrics_together),
          gpu_capacity(gpu_capacity),
          cancel(cancel),
          job_cancels(job_tokens(cancel, jobs.size())),
          jobs_(jobs) {}

    void run();

    // Which of a video's tasks lanes have taken.
    std::vector<bool> admitted(const JobRun& run) {
        const std::lock_guard lock(mutex_);
        return run.admitted;
    }

    // Sends `cancelled` once: it means the run stopped, and when several
    // videos are running they all stop together.
    void report_cancelled_once() {
        if (!cancellation_reported_.exchange(true) && events.cancelled) {
            events.cancelled();
        }
    }

    const RunEvents& events;
    const TaskRunner& runner;
    const PerceptualRunner& perceptual_runner;
    const bool gpu_metrics_together;
    const int gpu_capacity;  // the run's passes' (gpu_run_capacity)
    const CancelToken& cancel;
    // Each job's token, a child of `cancel`, made before the run so that a
    // job can be stopped alone at any time (JobScheduler::cancel_job).
    const std::vector<CancelToken> job_cancels;

private:
    using Picked = std::pair<JobRun*, std::size_t>;  // a video, and one of its tasks
    // A task a lane has taken, with its share of the GPU's pass (the GPU's queue's).
    struct Taken {
        JobRun* run;
        std::size_t task;
        std::optional<GpuShare> share;
    };

    std::optional<Taken> next_task(Place pool);
    std::optional<Taken> take_next(Place pool);
    void drain_queue(Place pool);
    void drain_gpu_queue();
    // Runs a task a lane has taken, then frees its place. False when an
    // event's receiver failed (lane_error_): the lane stops.
    bool run_taken(Place pool, Taken taken);

    const std::vector<VmafJob>& jobs_;
    std::vector<std::unique_ptr<JobRun>> runs_;
    std::atomic<bool> cancellation_reported_{false};
    // The scorers run in this process (no isolation program: the tests),
    // where libvmaf's and Vship's state is not reentrant: the GPU's queue
    // runs one task at a time, as before passes were shared.
    bool gpu_serial_ = true;
    // The capacity the GPU's passes take tasks within: one task at a time with gpu_serial_, else the run's.
    int pass_capacity() const { return gpu_serial_ ? gpu_pass_alone : gpu_capacity; }
    // How the GPU's queue runs a video's tasks, for the run's first line in the log.
    std::string gpu_sharing_text() const {
        if (pass_capacity() == gpu_pass_alone) {
            return gpu_serial_ ? "one task at a time" : "one task at a time (integrated GPU)";
        }
        return "its tasks side by side while they fit one GPU pass (capacity " + std::to_string(gpu_capacity) + ")";
    }
    // Guards what follows; `room_` is signalled whenever a lane may find
    // room for a task.
    std::mutex mutex_;
    std::condition_variable room_;
    std::array<std::deque<Picked>, 2> queues_;
    std::array<int, 2> busy_{0, 0};
    std::set<std::size_t> in_flight_;
    // The videos running a heavy_cpu task (MetricTask): each runs one at a time, in either queue.
    std::set<std::size_t> heavy_running_;
    // What ended a lane, to be thrown by run(). The other lanes then start
    // no more tasks: the videos that lane left unfinished would hold their
    // places in progress for good.
    std::exception_ptr lane_error_;
};

// ------------------------------------------------------------------- JobRun

JobRun::JobRun(Scheduler& scheduler, std::size_t index, const VmafJob& job)
    : scheduler_(scheduler),
      index_(index),
      job_(job),
      plan_(arranged_tasks(job, scheduler.gpu_metrics_together, scheduler.gpu_capacity)),
      cancel_(scheduler.job_cancels.at(index)),
      options_(job.options),
      tasks_(plan_.size()) {
    admitted.assign(plan_.size(), false);
    // Vship's passes come from the plan, and are updated as each starts
    // (report_pass_start), with any retry after the others.
    for (std::size_t task = 0; task < tasks_.size(); ++task) {
        if (plan_[task].kind == TaskKind::perceptual) {
            tasks_[task].passes =
                vship_passes(plan_[task].metric_keys, job.options.n_subsample, scheduler.gpu_metrics_together);
        }
    }
}

std::pair<std::vector<std::string>, std::vector<std::string>> JobRun::shown_keys(std::size_t task) const {
    const MetricTask& planned = plan_[task];
    std::vector<std::string> own = as_asked(own_keys(planned), job_.metric_keys);
    std::vector<std::string> beside = as_asked(planned.cpu_beside, job_.metric_keys);
    // HDR VMAF beside the GPU's VMAF scores its features on the GPU too (hdr_plan; only its pictures are converted
    // on the CPU), so it is shown with the GPU's metrics. In the CPU's task it stays there: that task waits for a
    // CPU slot, as the run line says.
    if (pool_of(task) == Place::gpu && job_.options.vmaf_on_gpu) {
        if (const auto hdr = std::find(beside.begin(), beside.end(), "vmaf_hdr"); hdr != beside.end()) {
            own.push_back(*hdr);
            beside.erase(hdr);
        }
    }
    return {std::move(own), std::move(beside)};
}

bool JobRun::vmaf_family_on_gpu(std::size_t task) const {
    const MetricTask& planned = plan_[task];
    const std::vector<std::string>& keys = planned.metric_keys;
    const bool kept_on_cpu = planned.kind != TaskKind::gpu_vmaf && (planned.vmaf_on_cpu || has_vmaf_model_key(keys));
    return job_.options.vmaf_on_gpu && !kept_on_cpu;
}

std::string JobRun::task_name(std::size_t task) const {
    const auto [own, beside] = shown_keys(task);
    const bool gpu_offered = vmaf_family_on_gpu(task);
    const bool on_cpu = pool_of(task) == Place::cpu;
    std::string name = std::string(on_cpu ? "CPU" : "GPU") + " metrics (" +
                       (on_cpu ? cpu_metrics_text(own, job_.options, gpu_offered) : metric_labels(own)) + ")";
    if (!beside.empty()) {
        name += " with CPU metrics (" + cpu_metrics_text(beside, job_.options, gpu_offered) + ") beside them";
    }
    return name;
}

std::string JobRun::describe() const {
    std::string calculating;
    for (std::size_t task = 0; task < tasks_.size(); ++task) {
        calculating += (calculating.empty() ? "" : "; ") + task_name(task);
    }
    if (calculating.empty()) {
        calculating = "nothing (all saved)";
    }
    std::string kept;
    if (job_.cached_result) {  // saved scores are kept only with their saved result, as merged() keeps them
        // Those the run does not calculate again (a VMAF beside the NEG it
        // keeps on the CPU, say: plan_tasks).
        std::vector<std::string> keys = job_.cached_metrics.keys();
        std::erase_if(keys, [this](const std::string& key) { return task_calculates(key); });
        kept = metric_labels(keys);
    }
    const VmafOptions& options = job_.options;
    // Frames as the window shows them: the first and the last compared.
    const std::string range =
        options.range_unit == RangeUnit::frames
            ? (options.range_end > 0
                   ? "frames " + std::to_string(options.range_start) + "-" + std::to_string(options.range_end - 1)
               : options.range_start > 0 ? "from frame " + std::to_string(options.range_start)
                                         : "whole videos")
        : options.range_unit == RangeUnit::milliseconds
            ? (options.range_end > 0 ? range_time_text(options.range_start) + "-" + range_time_text(options.range_end)
               : options.range_start > 0 ? "from " + range_time_text(options.range_start)
                                         : "whole videos")
        : options.range_end > 0   ? std::to_string(options.range_start) + "-" + std::to_string(options.range_end) + " s"
        : options.range_start > 0 ? "from " + std::to_string(options.range_start) + " s"
                                  : "whole videos";
    const std::string black_bars = options.crop_mode == CropMode::manual
                                       ? "manual (source " + crop_edges_text(options.manual_source_crop) + ", test " +
                                             crop_edges_text(options.manual_test_crop) + ")"
                                       : crop_mode_text(options.crop_mode);
    const std::string leads =
        options.has_lead() && !options.resample_test
            ? ", lead reference " + std::to_string(options.source_lead_frames) + " frames, test " +
                  std::to_string(options.test_lead_frames) + " frames"
            : std::string();
    std::string settings = "black bars " + black_bars + ", range " + range + leads +
                           ", resolution mismatch " +
                           scale_direction_value(options.scale_direction) + " (" + options.scale_algorithm +
                           "), VMAF v0.6.1 model " + options.model_choice + ", VMAF v1 model " +
                           options.model_choice_v1 +
                           (options.compute_vmaf_hdr ? ", HDR VMAF model " + options.model_choice_hdr : "") +
                           ", frame subsample " + std::to_string(options.n_subsample) + ", GPU decode " +
                           (options.gpu_decode ? "on" : "off");
#ifndef __APPLE__
    // A Mac decodes with its own media engine, whichever maker is asked.
    if (options.gpu_decode && !vendor_label(options.gpu_vendor).empty()) {
        settings += " (" + std::string(vendor_label(options.gpu_vendor)) + ")";
    }
#endif
    for (const auto& [key, backend] : job_.perceptual_backends) {
        settings += ", " + std::string(metric_definition(key).label) + " on " + ascii_upper(backend);
    }
    settings += ", Vship build " + std::string(vship_build_label(options.vship_build));
    if (const VshipBuild in_use = vship_build_in_use(options.vship_build); in_use != options.vship_build) {
        settings += " (" + std::string(vship_build_label(in_use)) + " in use)";
    }
    settings += ", CVVDP display " + job_.cvvdp.display.describe() +
                (job_.cvvdp.resize_to_display ? ", the frames filling it" : "");
    std::string text = name() + ":\n  test   " + platform::path_text(job_.distorted_info.path) + " (" +
                       media_text(job_.distorted_info) + ")\n  source " + platform::path_text(job_.source_info.path) +
                       " (" + media_text(job_.source_info) + ")\n  calculating " + calculating +
                       (kept.empty() ? "" : "; saved scores kept: " + kept) + "\n  " + settings;
    if (options.resample_test) {
        text += "\n  resolution test: " + options.resample_test->label + " (" + options.resample_test->scaler + ")";
    }
    return text;
}

bool JobRun::begin() {
    const std::lock_guard lock(mutex_);
    if (begun_) {
        return claimed_;
    }
    begun_ = true;
    claimed_ = !scheduler_.cancel.cancelled();
    if (!claimed_) {
        return false;
    }
    options_ = job_.options;
    began_ = scheduler_.cancel.now();
    paused_before_ = scheduler_.cancel.paused_seconds();
    started_utc_ = utc_text(std::chrono::system_clock::now());
    logger.info(name() + ": started");
    if (scheduler_.events.job_started) {
        scheduler_.events.job_started(index_);
    }
    if (tasks_.size() > 1) {
        const std::vector<bool> taken = scheduler_.admitted(*this);
        for (std::size_t task = 0; task < tasks_.size(); ++task) {
            if (!taken[task]) {
                tasks_[task].waiting_for = pool_of(task);
            }
        }
        send_snapshots();
    }
    return true;
}

bool JobRun::finalized() const {
    const std::lock_guard lock(mutex_);
    return finalized_;
}

bool JobRun::has_results() const {
    const std::lock_guard lock(mutex_);
    return !pass_outputs_.empty() ||
           std::any_of(tasks_.begin(), tasks_.end(), [](const TaskState& state) { return state.finished(); });
}

ComparisonResult JobRun::execute_task(std::size_t task) {
    VmafOptions options = options_;
    for (const std::string& key : options_.requested_metrics()) {
        options.set_metric_enabled(key, contains(plan_[task].metric_keys, key));
    }
    for (const std::string& key : plan_[task].metric_keys) {
        if (metric_definition(key).is_plane()) {
            options.set_metric_enabled(key, true);  // calculated with its metric, asked for or not (plan_tasks)
        }
    }
    options.vmaf_on_gpu = vmaf_family_on_gpu(task);
    ComparisonResult result = scheduler_.runner(
        job_, options,
        [this, task](long long current, long long total, double fps) { report_progress(task, current, total, fps); },
        [this, task](const RunStatus& status) { report_status(task, status); }, cancel_);
    conform(result, job_);
    return result;
}

PerceptualTaskOutput JobRun::execute_perceptual(std::size_t task) {
    if (!scheduler_.perceptual_runner) {
        throw std::logic_error("no runner for the perceptual metrics");
    }
    PerceptualHooks hooks;
    hooks.on_progress = [this, task](long long current, long long total, double fps) {
        report_progress(task, current, total, fps);
    };
    hooks.on_status = [this, task](const RunStatus& status) { report_status(task, status); };
    hooks.on_pass_done = [this, task](const PerceptualTaskOutput& output) { report_pass(task, output); };
    hooks.on_pass = [this, task](int number, int count, const std::vector<std::string>& keys) {
        report_pass_start(task, number, count, keys);
    };
    hooks.on_cpu = [this, task](const std::vector<std::string>& keys) { report_cpu(task, keys); };
    return scheduler_.perceptual_runner(job_, plan_[task].metric_keys, scheduler_.gpu_metrics_together, hooks,
                                        cancel_);
}

void JobRun::report_pass(std::size_t task, const PerceptualTaskOutput& output) {
    const std::lock_guard lock(mutex_);
    pass_outputs_.emplace_back(task, output);
    send_result_so_far();
}

void JobRun::report_pass_start(std::size_t task, int number, int count, const std::vector<std::string>& keys) {
    const std::lock_guard lock(mutex_);
    TaskState& state = tasks_[task];
    if (!state.passes) {
        state.passes.emplace();
    }
    std::vector<std::vector<std::string>>& passes = *state.passes;
    if (passes.size() < static_cast<std::size_t>(number)) {
        passes.resize(static_cast<std::size_t>(number));
    }
    passes[static_cast<std::size_t>(number) - 1] = keys;
    passes.resize(std::min(passes.size(), static_cast<std::size_t>(std::max(count, number))));
    if (state.open && state.timings.empty() && number == 1) {
        state.pass_keys = keys;  // the time since the task began is its first pass's
    } else {
        close_pass(task, "done");
        open_pass(task, keys);
    }
    state.phase = std::array<long long, 3>{number, count, state.progress ? state.progress->current : 0};
    if (state.progress) {
        // The new pass has no speed yet: the last pass's would be shown as
        // its own, and used for its time left.
        state.progress->fps = 0.0;
    }
    send_snapshots();
}

void JobRun::report_cpu(std::size_t task, const std::vector<std::string>& keys) {
    const std::lock_guard lock(mutex_);
    TaskState& state = tasks_[task];
    state.cpu_keys = keys;
    state.phase.reset();
    state.progress.reset();
    send_snapshots();
}

// The scorers report at most a few times a second, so every report is
// passed on (the Python app's, reporting every few frames, are thinned).
void JobRun::report_progress(std::size_t task, long long current, long long total, double fps) {
    const std::lock_guard lock(mutex_);
    tasks_[task].waiting_for.reset();
    if (tasks_[task].open && !tasks_[task].pass_first_frame) {
        tasks_[task].pass_first_frame = scheduler_.cancel.now();
        tasks_[task].pass_paused_at_first_frame = scheduler_.cancel.paused_seconds();
        tasks_[task].pass_count_at_first_frame = current;
    }
    tasks_[task].progress = Counts{current, total, fps};
    send_snapshots();
}

void JobRun::report_status(std::size_t task, const RunStatus& status) {
    if (status.kind == StatusKind::decoding_why) {
        const std::lock_guard lock(mutex_);
        tasks_[task].plan_why = status.decoding_why;  // for the results JSON; the run's log says them itself
        return;
    }
    if (status.kind == StatusKind::metrics_on_gpu) {
        // A CPU scorer started (the scorer logs it): its metrics on the GPU
        // replace what was said of them, as a pass made again on the CPU after
        // the GPU failed says none.
        const auto [metrics, on_gpu] = metrics_on_gpu_from(status.text);
        const std::lock_guard lock(mutex_);
        std::vector<std::string>& gpu_keys = tasks_[task].gpu_keys;
        std::erase_if(gpu_keys, [&metrics](const std::string& key) { return contains(metrics, key); });
        gpu_keys.insert(gpu_keys.end(), on_gpu.begin(), on_gpu.end());
        std::vector<std::string>& placed = tasks_[task].placed_keys;
        std::copy_if(metrics.begin(), metrics.end(), std::back_inserter(placed),
                     [&placed](const std::string& key) { return !contains(placed, key); });
        send_snapshots();
        return;
    }
    if (status.kind == StatusKind::app_decoding_refused) {
        // Taken by the run's process (take_child_status); its text is two paths, for it
        logger.info(name() + ": its packets repeat timestamps: its later passes are decoded through FFmpeg");
        return;
    }
    if (!status.progress) {
        logger.info(name() + ": " + status.text);  // its progress, said as it changes, is not: the step was
    }
    if (status.kind == StatusKind::gpu_decoder_failed || status.kind == StatusKind::vvdec_used ||
        status.kind == StatusKind::vvdec_off) {
        // For the run's process (distrust_failed_decoder, take_child_status), logged above: not a step, though the
        // task's decoder line changes (shown_decoding)
        const std::lock_guard lock(mutex_);
        tasks_[task].on_vvdec_vulkan = status.kind == StatusKind::vvdec_used;
        send_snapshots();
        return;
    }
    const std::lock_guard lock(mutex_);
    TaskState& state = tasks_[task];
    state.step = status;
    if (status.decoding) {
        state.decode = status.decoding;
    }
    if (status.kind == StatusKind::gpu_retry_alone) {
        // It starts again, perhaps after waiting for the others: its last progress would read as frozen, then jump
        // back. With no phase, its first pass counts from 0 (report_pass_start).
        state.progress.reset();
        state.phase.reset();
    }
    if (tasks_.size() > 1 && status.kind == StatusKind::gpu_wait) {
        state.waiting_for = Place::gpu;
    }
    if (pool_of(task) == Place::gpu && !plan_[task].engine_lane && status.kind == StatusKind::gpu_vmaf_failed) {
        // The CPU takes over (the app's libvmaf-fast, else FFmpeg's libvmaf), from frame 0.
        state.cpu_keys = plan_[task].metric_keys;
        state.progress.reset();
    }
    send_snapshots();
}

bool JobRun::run_task(std::size_t task) {
    {
        const std::lock_guard lock(mutex_);
        tasks_[task].waiting_for.reset();
        open_pass(task, plan_[task].metric_keys);
    }
    const std::string half = task_name(task);
    logger.info(name() + ": " + half + " started");
    for (const std::string& note : plan_[task].fallbacks) {
        report_status(task, {note, StatusKind::gpu_vmaf_failed});
    }
    const auto began = std::chrono::steady_clock::now();
    std::optional<ComparisonResult> output;
    std::optional<PerceptualTaskOutput> perceptual;
    std::exception_ptr error;
    try {
        if (plan_[task].perceptual()) {
            perceptual = execute_perceptual(task);
        } else {
            output = execute_task(task);
        }
    } catch (...) {
        // The video's other tasks are left to finish, so that one failing
        // does not lose the others' metrics too.
        error = std::current_exception();
    }
    if (error && is_cancel(error)) {
        logger.info(name() + ": " + half + " cancelled after " + took_since(began));
    } else if (error) {
        const auto [why, tail] = failure_of(error);
        logger.error(name() + ": " + half + " failed after " + took_since(began) + ": " + why + stderr_note(tail));
    } else {
        logger.info(name() + ": " + half + " done in " + took_since(began));
        if (perceptual) {
            for (const auto& [key, why] : perceptual->failures) {
                logger.error(name() + ": " + std::string(metric_definition(key).label) + " failed: " + why);
            }
        }
    }
    const std::lock_guard lock(mutex_);
    TaskState& state = tasks_[task];
    // An FFmpeg or VMAF task's frames are its result's: its last progress report comes before its end
    close_pass(task, !error ? "done" : is_cancel(error) ? "cancelled" : "failed",
               output ? std::optional(output->compared_frame_count) : std::nullopt);
    if (error) {
        state.error = error;
        failed_.push_back(task);
    } else {
        state.result = std::move(output);
        state.perceptual = std::move(perceptual);
        state.waiting_for.reset();
        if (!state.progress) {
            state.progress = Counts{1, 1, 0.0};
        }
    }
    if (tasks_.size() > 1) {
        send_snapshots();  // or the task's part of the line would keep showing its last step
    }
    const bool last = ++finished_tasks_ == tasks_.size();
    if (state.finished() && !last) {
        // Another task still runs: this one's scores are kept now, not when
        // the whole video is done.
        send_result_so_far();
    }
    return last;
}

std::optional<FramesShort> JobRun::check_frame_pairing() {
    FramesShort short_of;
    {
        const std::lock_guard lock(mutex_);
        if (scheduler_.cancel.cancelled()) {
            // Nothing checked: a result kept with what had finished, and
            // saved again, keeps the saved verdict.
            return job_.cached_result ? job_.cached_result->frames_short : std::nullopt;
        }
        const std::optional<ComparisonResult> result = merged();
        if (!result) {
            return std::nullopt;
        }
        const std::optional<FramesShort> seen =
            frames_short_of_lengths(*result, compares_to_the_end(options_, job_.source_info, job_.distorted_info),
                                    options_.n_subsample, options_.source_lead_frames, options_.test_lead_frames);
        if (!seen) {
            return std::nullopt;
        }
        short_of = *seen;
        // Counted before, for the same pairs: the counts saved with the scores.
        if (job_.cached_result) {
            const std::optional<FramesShort>& saved = job_.cached_result->frames_short;
            if (saved && !saved->to_count() && saved->scored_pairs == short_of.scored_pairs) {
                short_of.source_frames = saved->source_frames;
                short_of.test_frames = saved->test_frames;
                short_of.counts_refused = saved->counts_refused;  // not read again to be refused again
                return short_of;  // with the lengths, which a verdict saved before them lacks
            }
        }
    }
    if (!scheduler_.events.count_frames) {
        return short_of;
    }
    logger.info(name() + ": " + std::to_string(short_of.scored_pairs) + " frame pairs scored where the videos' " +
                "lengths hold " + std::to_string(short_of.length_frames) + "; counting each video's frames");
    try {
        return count_frames_short(short_of, job_.source_info, job_.distorted_info, scheduler_.events.count_frames,
                                  options_.source_lead_frames, options_.test_lead_frames);
    } catch (const Cancelled&) {
        return short_of;
    }
}

// The bitrate of the part of the test video the scores are of, where they are
// of a part (KI-31): the saved result's where it has one for the same frames,
// else read from its packets.
std::optional<long long> JobRun::rate_of_the_part() {
    std::optional<ComparisonResult> result;
    {
        const std::lock_guard lock(mutex_);
        if (scheduler_.cancel.cancelled()) {
            return job_.cached_result ? job_.cached_result->scored_bit_rate : std::nullopt;
        }
        result = merged();
    }
    if (!result) {
        return std::nullopt;
    }
    const std::optional<std::pair<long long, long long>> part = scored_test_frames(*result);
    if (!part) {
        return std::nullopt;
    }
    if (job_.cached_result && job_.cached_result->scored_bit_rate &&
        scored_test_frames(*job_.cached_result) == part) {
        return job_.cached_result->scored_bit_rate;
    }
    if (!scheduler_.events.part_bit_rate) {
        return std::nullopt;
    }
    try {
        const std::optional<long long> rate =
            scheduler_.events.part_bit_rate(job_.distorted_info, part->first, part->second, scheduler_.cancel);
        if (rate) {
            logger.info(name() + ": the test video's frames " + std::to_string(part->first) + " to " +
                        std::to_string(part->second - 1) + ", scored, have " + std::to_string(*rate / 1000) +
                        " kb/s of video");
        }
        return rate;
    } catch (const std::exception& error) {
        logger.warning(name() + ": the bitrate of the part scored could not be read: " + error.what());
        return std::nullopt;
    }
}

void JobRun::finish() {
    const std::optional<FramesShort> frames_short = check_frame_pairing();
    const std::optional<long long> part_rate = rate_of_the_part();
    const std::lock_guard lock(mutex_);
    finalized_ = true;
    const bool cancelled = scheduler_.cancel.cancelled();
    const std::vector<std::size_t> failed = failures_to_report(cancelled);
    const std::optional<PerceptualTaskOutput> perceptual = perceptual_so_far();
    PerceptualFailures failed_metrics = metric_failures(perceptual);
    const std::optional<ComparisonResult> result =
        result_of(cancelled, perceptual.has_value(), frames_short, part_rate);
    if (result && !cancelled) {
        add_unmade_yuv_failures(*result, failed, failed_metrics);
    }
    // Each metric once, as the events say it.
    send_facts(result, failures_by_metric(failed_metrics, failed, FailureOrder::metrics_first));
    release_task_results();
    report_outcome(result, failed, failed_metrics, cancelled);
}

std::vector<std::size_t> JobRun::failures_to_report(bool cancelled) const {
    std::vector<std::size_t> failed;
    for (const std::size_t task : failed_) {
        if (!cancelled || !is_cancel(tasks_[task].error)) {
            failed.push_back(task);
        }
    }
    return failed;
}

// A metric that failed while the rest of its task finished (CVVDP beside
// SSIMULACRA2 and Butteraugli, say) is reported like a failed task.
// So is one that failed in an FFmpeg or GPU task (XPSNR above 8 bits that
// the app cannot score, say: ComparisonResult::metric_failures).
PerceptualFailures JobRun::metric_failures(const std::optional<PerceptualTaskOutput>& perceptual) const {
    PerceptualFailures failed_metrics = perceptual ? perceptual->failures : PerceptualFailures{};
    for (const TaskState& state : tasks_) {
        if (state.result) {
            for (const auto& [key, why] : state.result->metric_failures) {
                // A plane not asked for: VMAF YUV's U or V fails VMAF YUV,
                // made from them; another plane's metric reports its own.
                const std::string name = name_as_asked(key, job_.metric_keys);
                if (name == key || name == "vmaf_yuv") {
                    set_failure(failed_metrics, name, why);
                }
            }
        }
    }
    if (job_.cached_result && !saved_scores_fit()) {
        for (const std::string& key : job_.cached_metrics.keys()) {
            const bool luma_kept_alone =
                std::any_of(planes_metrics.begin(), planes_metrics.end(),
                            [&key](const PlanesMetric& metric) { return metric.y == key; }) &&
                !contains(job_.metric_keys, key);  // for its YUV metric (keep_exact_lumas): that one says it
            if (!task_calculates(key) && !luma_kept_alone) {
                set_failure(failed_metrics, key, saved_with_other_black_bars);
            }
        }
        // A YUV metric planned to be made of its saved Y (make_611) is not made either.
        for (const PlanesMetric& metric : planes_metrics) {
            const std::string key(metric.key);
            if (contains(job_.metric_keys, key) && !task_calculates(key)) {
                set_failure(failed_metrics, key, saved_with_other_black_bars);
            }
        }
    }
    return failed_metrics;
}

std::optional<ComparisonResult> JobRun::result_of(bool cancelled, bool perceptual_scored,
                                                  const std::optional<FramesShort>& frames_short,
                                                  std::optional<long long> part_rate) const {
    // Cancelled before any task finished, the video is cancelled, whatever
    // scores of it are saved.
    const bool calculated = perceptual_scored || std::any_of(tasks_.begin(), tasks_.end(), [](const TaskState& state) {
                                return state.result.has_value();
                            });
    if (cancelled && !calculated) {
        return std::nullopt;
    }
    std::optional<ComparisonResult> result = merged();
    if (result) {
        result->frames_short = frames_short;  // a saved result's own replaced (kept when cancelled)
        result->scored_bit_rate = part_rate;
        if (frames_short) {
            log_pairing(*frames_short);
        }
    }
    return result;
}

void JobRun::log_pairing(const FramesShort& frames_short) const {
    if (!frames_short.in_step()) {
        logger.warning(name() + ": " + frames_short_text(frames_short));
    } else if (*frames_short.source_frames == *frames_short.test_frames) {
        logger.info(name() + ": the two videos have the same number of frames (" +
                    std::to_string(*frames_short.source_frames) + "): their frames are paired in step");
    } else {
        logger.info(name() + ": the reference has " + std::to_string(*frames_short.source_frames) +
                    " frames and the test video " + std::to_string(*frames_short.test_frames) +
                    ", of different lengths, and the one with fewer lacks no more of its length: their frames "
                    "are paired in step");
    }
}

void JobRun::add_unmade_yuv_failures(const ComparisonResult& result, const std::vector<std::size_t>& failed,
                                     PerceptualFailures& failed_metrics) const {
    // VMAF YUV not made, its U and V not failed (finish's failures of them are its own): VMAF failed, or the
    // three were not scored on the same frames (a saved VMAF of another range, say: make_vmaf_yuv).
    if (contains(job_.metric_keys, "vmaf_yuv") && !result.has_metric("vmaf_yuv") &&
        !has_failure(failed_metrics, "vmaf_yuv") && !any_task_failed(failed, [this](const MetricTask& task) {
            return contains(as_asked(task.metric_keys, job_.metric_keys), "vmaf_yuv");
        })) {
        set_failure(failed_metrics, "vmaf_yuv",
                    result.has_metric("vmaf") ? "it needs VMAF and its U and V scored on the same frames"
                                              : "it is made from VMAF's score, which failed");
    }
    // A YUV metric planned to be made of its saved Y and its U and V (make_611) and not made, nor failed: the
    // three were not scored on the same frames.
    for (const PlanesMetric& metric : planes_metrics) {
        const std::string key(metric.key);
        if (contains(job_.metric_keys, key) && !result.has_metric(key) && !task_calculates(key) &&
            !has_failure(failed_metrics, key) && !any_task_failed(failed, [&metric](const MetricTask& task) {
                return contains(task.metric_keys, metric.u) || contains(task.cpu_beside, metric.u);
            })) {
            set_failure(failed_metrics, key, "it needs its saved Y and its U and V scored on the same frames");
        }
    }
}

PerceptualFailures JobRun::failures_by_metric(const PerceptualFailures& failed_metrics,
                                              const std::vector<std::size_t>& failed, FailureOrder order) const {
    const bool metrics_first = order == FailureOrder::metrics_first;
    PerceptualFailures failures = metrics_first ? failed_metrics : PerceptualFailures{};
    for (const std::size_t task : failed) {
        const std::string why = failure_of(tasks_[task].error).first;
        for (const std::string& key : as_asked(plan_[task].metric_keys, job_.metric_keys)) {
            if (!metrics_first || !has_failure(failed_metrics, key)) {
                set_failure(failures, key, why);
            }
        }
    }
    if (!metrics_first) {
        for (const auto& [key, why] : failed_metrics) {
            set_failure(failures, key, why);  // in its task's place where it has one
        }
    }
    return failures;
}

void JobRun::release_task_results() {
    for (TaskState& state : tasks_) {
        state.result.reset();
        state.perceptual.reset();
    }
    pass_outputs_.clear();
}

void JobRun::report_outcome(const std::optional<ComparisonResult>& result, const std::vector<std::size_t>& failed,
                            const PerceptualFailures& failed_metrics, bool cancelled) const {
    if (!result) {
        report_no_result(failed, cancelled);
        return;
    }
    const std::string metrics = metric_labels(as_asked(result->metric_results.keys(), job_.metric_keys));
    if (!failed.empty() || !failed_metrics.empty()) {
        report_partial(*result, metrics, failed, failed_metrics);
        return;
    }
    logger.info(name() + " finished: " + metrics);
    if (scheduler_.events.job_finished) {
        scheduler_.events.job_finished(index_, *result);
    }
}

void JobRun::report_no_result(const std::vector<std::size_t>& failed, bool cancelled) const {
    const RunEvents& events = scheduler_.events;
    if (!cancelled && cancel_.cancelled_itself()) {
        // Stopped alone (JobScheduler::cancel_job): a failure of this
        // video, not the run's cancel, which goes on.
        logger.info(name() + ": stopped");
        if (events.job_failed) {
            events.job_failed(index_, "Stopped", "", FailureCause::other);
        }
        return;
    }
    if (cancelled || (!failed.empty() && is_cancel(tasks_[failed.front()].error))) {
        logger.info(name() + ": cancelled");
        scheduler_.report_cancelled_once();
        return;
    }
    // The first failed task whose error says its cause by its type, else the first: its error and its
    // cause (a video cut short fails one task as cut short and another with no frames, in any order).
    const auto told = std::find_if(failed.begin(), failed.end(), [this](std::size_t task) {
        return failure_cause(tasks_[task].error) != FailureCause::other;
    });
    const std::optional<std::size_t> first =
        failed.empty() ? std::nullopt : std::optional(told != failed.end() ? *told : failed.front());
    const auto [message, tail] = !first
                                     ? std::pair<std::string, std::string>("No executable metric task was planned.", "")
                                     : failure_of(tasks_[*first].error);
    logger.error(name() + " failed: " + message + stderr_note(tail));
    if (events.job_failed) {
        events.job_failed(index_, message, tail, first ? failure_cause(tasks_[*first].error) : FailureCause::other);
    }
}

void JobRun::report_partial(const ComparisonResult& result, const std::string& metrics,
                            const std::vector<std::size_t>& failed, const PerceptualFailures& failed_metrics) const {
    std::string message;
    std::string stderr_tail;
    for (const std::size_t task : failed) {
        const auto [why, tail] = failure_of(tasks_[task].error);
        message += (message.empty() ? "" : "\n") + metric_labels(as_asked(plan_[task].metric_keys, job_.metric_keys)) +
                   " failed: " + why;
        if (stderr_tail.empty()) {
            stderr_tail = tail;
        }
    }
    for (const auto& [key, why] : failed_metrics) {
        message += (message.empty() ? "" : "\n") + std::string(metric_definition(key).label) + " failed: " + why;
    }
    logger.warning(name() + " finished with failed metrics (kept: " + (metrics.empty() ? "none" : metrics) + "):\n" +
                   message + stderr_note(stderr_tail));
    if (scheduler_.events.job_partially_failed) {
        // Each metric once, its last reason (the Python app's dict).
        scheduler_.events.job_partially_failed(index_, result, message, stderr_tail,
                                               failures_by_metric(failed_metrics, failed, FailureOrder::tasks_first));
    }
}

std::vector<TaskSnapshot> JobRun::snapshots() const {
    std::vector<TaskSnapshot> found;
    for (std::size_t task = 0; task < tasks_.size(); ++task) {
        const auto [own, beside] = shown_keys(task);
        if (!beside.empty()) {
            // Shown as the CPU's task they were, with the GPU's progress.
            found.push_back(snapshot_of(task, TaskKind::ffmpeg, Place::cpu, beside));
            found.back().beside = true;
        }
        // The engine's pass is shown as the CPU route's task it is (TaskSnapshot::lane).
        const bool gpu_lane = pool_of(task) == Place::gpu && !plan_[task].engine_lane;
        found.push_back(snapshot_of(task, plan_[task].kind, gpu_lane ? Place::gpu : Place::cpu, own));
    }
    return found;
}

TaskSnapshot JobRun::snapshot_of(std::size_t task, TaskKind kind, Place lane,
                                 const std::vector<std::string>& keys) const {
    const MetricTask& planned = plan_[task];
    const TaskState& state = tasks_[task];
    TaskSnapshot snapshot;
    snapshot.kind = kind;
    snapshot.metric_keys = keys;
    snapshot.lane = lane;
    // `keys` name the metrics as the video asks for them (as_asked), the scorers by the keys they calculate: VMAF
    // YUV's U and V are VMAF YUV where only it is asked for.
    const auto add_shown = [&](std::vector<std::string>& shown, const std::string& key) {
        const std::string name = name_as_asked(key, job_.metric_keys);
        if (contains(keys, name) && !contains(shown, name)) {
            shown.push_back(name);
        }
    };
    for (const std::string& key : state.cpu_keys) {
        add_shown(snapshot.cpu_keys, key);
    }
    for (const std::string& key : state.gpu_keys) {
        add_shown(snapshot.gpu_keys, key);
    }
    // Before its scorer says where they run, those the plan sends to the GPU. Not once it has progress: on the
    // route through FFmpeg's filters no scorer says it, and they are calculated on the CPU.
    for (const std::string& key : planned.gpu_planned) {
        if (!state.progress && !contains(state.placed_keys, key) && !contains(state.cpu_keys, key)) {
            add_shown(snapshot.gpu_keys, key);
        }
    }
    snapshot.passes = state.passes.value_or(std::vector<std::vector<std::string>>{keys});
    snapshot.phase = state.phase;
    // Its metrics that have scores: all that it scored once it is done, or
    // those of its finished passes while it runs.
    const auto has_score = [&](const std::string& key) {
        if (state.result) {
            return state.result->has_metric(key);
        }
        if (state.perceptual) {
            return state.perceptual->metrics.has(key);
        }
        return planned.kind == TaskKind::perceptual &&
               std::any_of(pass_outputs_.begin(), pass_outputs_.end(), [&key, task](const auto& pass) {
                   return pass.first == task && pass.second.metrics.has(key);
               });
    };
    // A metric shown for the planes the task calculates (VMAF YUV for its U and V: it is made from them and VMAF
    // only once the video's passes are done, make_vmaf_yuv) has scores once they all have.
    const auto scored = [&](const std::string& key) {
        if (contains(planned.metric_keys, key)) {
            return has_score(key);
        }
        bool any = false;
        for (const std::string& plane : planned.metric_keys) {
            if (name_as_asked(plane, job_.metric_keys) == key) {
                if (!has_score(plane)) {
                    return false;
                }
                any = true;
            }
        }
        return any;
    };
    for (const std::string& key : keys) {
        if (scored(key)) {
            snapshot.done_keys.push_back(key);
        }
    }
    if (state.progress) {
        snapshot.current = state.progress->current;
        // The total is estimated from the videos' lengths: never fewer than the frames already done (a test video
        // longer than the reference counts on past it)
        snapshot.total = std::max(state.progress->total, state.progress->current);
        snapshot.fps = state.progress->fps;
    }
    snapshot.state = state.finished()    ? TaskStatus::done
                     : state.error       ? TaskStatus::failed
                     : state.waiting_for ? TaskStatus::waiting
                     : state.progress    ? TaskStatus::running
                                         : TaskStatus::starting;
    snapshot.waiting_for = state.waiting_for;
    snapshot.step = state.step;
    snapshot.decode = shown_decoding(state);
    snapshot.gpu_queue = pool_of(task) == Place::gpu;
    return snapshot;
}

// A task's plan as its decoder line shows it. vvdec-vulkan is not one of FFmpeg's decoders, so a plan has nothing for
// a video it decodes: each VVC video is marked here instead, for the line alone.
std::optional<HardwareDecoding> JobRun::shown_decoding(const TaskState& state) const {
    std::optional<HardwareDecoding> shown = state.decode;
    if (!shown || !state.on_vvdec_vulkan || vvdec_turned_off()) {
        return shown;
    }
    if (ascii_lower(job_.source_info.codec_name) == "vvc") {
        shown->source = std::string(vvdec_decoder);
    }
    if (ascii_lower(job_.distorted_info.codec_name) == "vvc") {
        shown->distorted = std::string(vvdec_decoder);
    }
    return shown;
}

// Why the task's shown plan left each video it did in software: the run's own reasons, given as it made its plan
// from the videos as it scores them (decoding_why_status); else, for a video its plan put on the GPU, which the GPU's
// decoding failing then took off it, or where it gave none (GPU decoding off, a resolution test, whose test video is
// decoded from the source), the reasons found here.
SoftwareDecodingWhy JobRun::decode_why(const TaskState& state, const std::optional<HardwareDecoding>& shown) const {
    if (!shown) {
        return {};
    }
    const VideoInfo& test = options_.resample_test ? job_.source_info : job_.distorted_info;
    SoftwareDecodingWhy why =
        software_decoding_why(shown, job_.source_info, test, options_.gpu_decode, gpu_decoding_distrusted());
    if (!shown->source && !state.plan_why.source.empty()) {
        why.source = state.plan_why.source;
    }
    if (!shown->distorted && !state.plan_why.distorted.empty()) {
        why.distorted = state.plan_why.distorted;
    }
    return why;
}

void JobRun::open_pass(std::size_t task, const std::vector<std::string>& keys) {
    TaskState& state = tasks_[task];
    state.open = true;
    state.pass_keys = keys;
    state.pass_began = scheduler_.cancel.now();
    state.pass_paused_before = scheduler_.cancel.paused_seconds();
    state.pass_frames_before = state.progress ? state.progress->current : 0;
    state.pass_first_frame.reset();
}

void JobRun::close_pass(std::size_t task, const std::string& end, std::optional<long long> frames) {
    TaskState& state = tasks_[task];
    if (!state.open) {
        return;
    }
    state.open = false;
    PassTiming pass;
    pass.task = plan_[task].kind;
    pass.metric_keys = state.pass_keys;
    // Where its scores came from: the CPU once the GPU's VMAF fell back; the GPU for a CPU-route task whose metrics
    // the GPU calculated all (MS-SSIM, CAMBI or CIEDE2000, as in the engine's pass: gpu_keys)
    const bool all_on_gpu = !state.pass_keys.empty() &&
                            std::all_of(state.pass_keys.begin(), state.pass_keys.end(),
                                        [&state](const std::string& key) { return contains(state.gpu_keys, key); });
    const bool gpu_route = pool_of(task) == Place::gpu && !plan_[task].engine_lane && state.cpu_keys.empty();
    pass.on = gpu_route || all_on_gpu ? "gpu" : "cpu";
    pass.seconds = scheduler_.cancel.now() - state.pass_began;
    pass.paused_seconds = scheduler_.cancel.paused_seconds() - state.pass_paused_before;
    pass.frames = frames.value_or(
        std::max(0LL, (state.progress ? state.progress->current : 0) - state.pass_frames_before));
    if (state.pass_first_frame) {
        pass.setup_seconds = *state.pass_first_frame - state.pass_began;
    } else if (pass.frames == 0) {
        pass.setup_seconds = pass.seconds;  // it scored nothing
    }
    // Its fps: the frames scored after its first report over the time since. The frames that report already
    // counts were scored in time not measured: FFmpeg's first -progress block comes half a second in. A pass too
    // short to time that way (nothing, or under a tenth of a second, after its first report) is timed over its
    // whole length, its start included.
    if (state.pass_first_frame) {
        constexpr double shortest_timed_seconds = 0.1;
        const double scoring = scheduler_.cancel.now() - *state.pass_first_frame -
                               (scheduler_.cancel.paused_seconds() - state.pass_paused_at_first_frame);
        const long long before_first =
            std::clamp(state.pass_count_at_first_frame - state.pass_frames_before, 0LL, pass.frames);
        const long long after_first = pass.frames - before_first;
        const double whole = pass.seconds - pass.paused_seconds;
        if (after_first > 0 && scoring >= shortest_timed_seconds) {
            pass.fps = static_cast<double>(after_first) / scoring;
        } else {
            pass.fps = whole > 0 ? static_cast<double>(pass.frames) / whole : 0.0;
        }
    }
    pass.end = end;
    pass.decode = shown_decoding(state);
    pass.decode_why = decode_why(state, pass.decode);
    state.timings.push_back(std::move(pass));
}

void JobRun::send_facts(const std::optional<ComparisonResult>& result, const PerceptualFailures& failed) {
    if (facts_sent_) {
        return;
    }
    facts_sent_ = true;
    if (!scheduler_.events.job_facts) {
        return;
    }
    const CancelToken& cancel = scheduler_.cancel;
    RunFacts facts;
    facts.settings = VideoSettings{job_.source_info,
                                   job_.distorted_info,
                                   begun_ ? options_ : job_.options,
                                   job_.metric_keys,
                                   {job_.perceptual_backends.begin(), job_.perceptual_backends.end()},
                                   job_.cvvdp};
    if (claimed_) {
        facts.started_utc = started_utc_;
        facts.seconds = cancel.now() - began_;
        facts.paused_seconds = cancel.paused_seconds() - paused_before_;
    }
    for (std::size_t task = 0; task < tasks_.size(); ++task) {
        close_pass(task, "cancelled");  // (none is open once its task has ended)
        append(facts.passes, tasks_[task].timings);
    }
    const bool cancelled = cancel.cancelled();
    for (const std::string& key : job_.metric_keys) {
        MetricOutcome outcome;
        const auto failure = std::find_if(failed.begin(), failed.end(),
                                          [&key](const auto& item) { return item.first == key; });
        if (result && result->has_metric(key)) {
            // A saved score the run kept, or one it calculated
            outcome.status = job_.cached_metrics.has(key) && !task_calculates(key) ? metric_saved
                                                                                  : metric_calculated;
        } else if (failure != failed.end()) {
            outcome = {metric_failed, failure->second};
        } else if (cancelled) {
            outcome.status = metric_cancelled;
        } else {
            outcome = {metric_not_run, "no task was planned to calculate it"};
        }
        facts.metrics.emplace_back(key, std::move(outcome));
    }
    scheduler_.events.job_facts(index_, facts);
}

void JobRun::report_stopped() {
    const std::lock_guard lock(mutex_);
    send_facts(std::nullopt, {});
}

void JobRun::send_snapshots() const {
    if (scheduler_.events.task_progress) {
        scheduler_.events.task_progress(index_, snapshots());
    }
}

// The scores of SSIMULACRA2, Butteraugli and CVVDP so far: the output of each
// of Vship's tasks (or, until one has it, of its finished passes), with that
// of the CPU's perceptual task. Nothing until one has scores.
std::optional<PerceptualTaskOutput> JobRun::perceptual_so_far() const {
    std::vector<const PerceptualTaskOutput*> parts;
    for (std::size_t task = 0; task < tasks_.size(); ++task) {
        if (tasks_[task].perceptual) {
            parts.push_back(&*tasks_[task].perceptual);
        } else if (plan_[task].kind == TaskKind::perceptual) {
            for (const auto& [pass_task, output] : pass_outputs_) {
                if (pass_task == task) {
                    parts.push_back(&output);
                }
            }
        }
    }
    if (parts.empty()) {
        return std::nullopt;
    }
    if (parts.size() == 1) {
        return *parts.front();
    }
    PerceptualTaskOutput combined;
    combined.source_crop = parts.front()->source_crop;
    combined.distorted_crop = parts.front()->distorted_crop;
    for (const PerceptualTaskOutput* part : parts) {
        combined.metrics.add_all(part->metrics);
        for (const auto& [key, reason] : part->failures) {
            set_failure(combined.failures, key, reason);
        }
        combined.compared_frame_count = std::max(combined.compared_frame_count, part->compared_frame_count);
    }
    return combined;
}

// The video's result from its finished tasks (the Python app's
// JobRun._merged): FFmpeg's, with VMAF, NEG and VMAF v1 from the GPU's task
// beside it, and the perceptual metrics so far. Nothing until a task, or a
// pass of Vship's, has finished.
bool JobRun::task_calculates(const std::string& key) const {
    return std::any_of(plan_.begin(), plan_.end(), [&key](const MetricTask& task) {
        return contains(task.metric_keys, key) || contains(task.cpu_beside, key);
    });
}

// Whether the saved scores are of the picture this run scored. The black-bar
// detection can find another box than the one they were made with (v2.4's
// replaced FFmpeg's cropdetect, or a black-bar rule changed since they were
// saved): together they would mix scores of different pictures without a word.
// calculate_saved_scores_of_other_bars has such scores calculated before the
// run where it can tell.
bool JobRun::saved_scores_fit() const {
    const auto fits = [this](const std::optional<CropBox>& source_crop, const std::optional<CropBox>& distorted_crop) {
        return cuts_as_saved(*job_.cached_result, job_.source_info, job_.distorted_info, source_crop, distorted_crop);
    };
    const std::optional<PerceptualTaskOutput> perceptual = perceptual_so_far();
    return (!perceptual || fits(perceptual->source_crop, perceptual->distorted_crop)) &&
           std::all_of(tasks_.begin(), tasks_.end(), [&fits](const TaskState& state) {
               return !state.result || fits(state.result->source_crop, state.result->distorted_crop);
           });
}

std::optional<ComparisonResult> JobRun::merged() const {
    // The tasks' results in the plan's order: the base is the first (FFmpeg's, with the CPU-only metrics, where
    // it has one: plan_tasks), and the others' scores are added to it.
    std::vector<const ComparisonResult*> parts;
    for (const TaskState& state : tasks_) {
        if (state.result) {
            parts.push_back(&*state.result);
        }
    }
    const ComparisonResult* ffmpeg = parts.empty() ? nullptr : parts.front();
    // The saved scores the run keeps, if it keeps any.
    const bool cached = job_.cached_result && !job_.cached_metrics.empty() && saved_scores_fit();
    std::optional<ComparisonResult> result;
    if (ffmpeg != nullptr) {
        result = *ffmpeg;
    } else if (cached) {
        // FFmpeg's metrics are all saved: the saved result is the base, with
        // its crops and frame count, but the videos as this run reads and
        // scores them (saved scores keep fewer details, and one saved before
        // the film grain was known has none: its scores would be saved under
        // another identity).
        result = *job_.cached_result;
        result->source_info.take_current_reading(job_.source_info);
        result->distorted_info.take_current_reading(job_.distorted_info);
    }
    for (std::size_t part = 1; part < parts.size(); ++part) {
        const ComparisonResult& other = *parts[part];
        result->metric_results.add_all(other.metric_results);
        // Each VMAF's model comes from the task that calculated it: VMAF with
        // a custom model file is FFmpeg's.
        if (other.has_metric("vmaf")) {
            result->model = other.model;
        }
        if (other.has_metric("vmaf_v1")) {
            result->model_v1 = other.model_v1;
            result->model_choice_v1 = other.model_choice_v1;
        }
        if (other.has_metric("vmaf_hdr")) {
            result->model_hdr = other.model_hdr;
            result->model_choice_hdr = other.model_choice_hdr;
        }
    }
    if (const std::optional<PerceptualTaskOutput> perceptual = perceptual_so_far()) {
        if (!result) {
            // Only perceptual metrics: the result is made from the job, with
            // the perceptual task's crops and frame count.
            result.emplace();
            result->source = job_.source_info.path;
            result->distorted = job_.result_distorted_path.value_or(job_.distorted_info.path);
            result->fps = job_.source_info.fps;
            result->source_crop = perceptual->source_crop;
            result->distorted_crop = perceptual->distorted_crop;
            result->source_info = job_.source_info;
            result->distorted_info = job_.distorted_info;
            // As the task scored them: a video whose size changes at the size
            // its crop is in (size_changes.h).
            mark_size_changes(result->source_info, result->distorted_info);
            result->scale_direction = options_.scale_direction;
            result->scale_algorithm = options_.scale_algorithm;
            result->compared_frame_count = perceptual->compared_frame_count;
            if (!options_.resample_test) {
                result->source_lead_frames = std::max(0LL, options_.source_lead_frames);
                result->test_lead_frames = std::max(0LL, options_.test_lead_frames);
            }
            if (options_.resample_test) {  // as resample_test_on_gpu's, named by the job where it is
                result->distorted = job_.result_distorted_path.value_or(
                    synthetic_resample_distorted_path(job_.source_info.path, *options_.resample_test));
                result->resample_target = options_.resample_test;
                result->scale_algorithm = options_.resample_test->scaler;
            }
        }
        result->metric_results.add_all(perceptual->metrics);
    }
    if (result && cached) {
        // Saved metrics fill in only what this run did not calculate: a new
        // score always replaces the saved one.
        bool carried_vmaf = false;
        bool carried_v1 = false;
        bool carried_hdr = false;
        for (const std::string& key : job_.cached_metrics.keys()) {
            if (result->has_metric(key)) {
                continue;
            }
            result->metric_results.copy_from(job_.cached_metrics, key);
            carried_vmaf = carried_vmaf || key == "vmaf";
            carried_v1 = carried_v1 || key == "vmaf_v1";
            carried_hdr = carried_hdr || key == "vmaf_hdr";
        }
        // A saved VMAF keeps its model when the run calculated no VMAF (only
        // NEG, say, or only PSNR, its result the base).
        if (carried_vmaf && result->model.empty()) {
            result->model = job_.cached_result->model;
        }
        if (carried_v1 && !result->model_choice_v1) {
            result->model_v1 = job_.cached_result->model_v1;
            result->model_choice_v1 = job_.cached_result->model_choice_v1;
        }
        if (carried_hdr && !result->model_choice_hdr) {
            result->model_hdr = job_.cached_result->model_hdr;
            result->model_choice_hdr = job_.cached_result->model_choice_hdr;
        }
    }
    if (result) {
        make_vmaf_yuv(result->metric_results, job_.metric_keys);
        make_611(result->metric_results, job_.metric_keys);
    }
    return result;
}

void JobRun::send_result_so_far() const {
    if (finalized_ || !scheduler_.events.result_updated) {
        return;
    }
    if (const std::optional<ComparisonResult> result = merged()) {
        scheduler_.events.result_updated(index_, *result);
    }
}

// ---------------------------------------------------------------- Scheduler

void Scheduler::run() {
    for (std::size_t index = 0; index < jobs_.size(); ++index) {
        runs_.push_back(std::make_unique<JobRun>(*this, index, jobs_[index]));
    }
    gpu_serial_ = !isolation_program().has_value();
    logger.info(std::string(app_log::run_start) + " " + std::to_string(jobs_.size()) +
                " video(s), CPU metrics one task at a time, GPU metrics one video at a time, " +
                gpu_sharing_text() + (gpu_metrics_together ? ", Vship's in one pass" : ""));
    for (const std::unique_ptr<JobRun>& run : runs_) {
        logger.info(run->describe());
    }
    for (const std::unique_ptr<JobRun>& run : runs_) {
        if (run->task_count() == 0) {
            if (run->begin()) {
                run->finish();  // nothing to calculate: says so
            }
            continue;
        }
        for (std::size_t task = 0; task < run->task_count(); ++task) {
            queues_[slot_of(run->pool_of(task))].emplace_back(run.get(), task);
        }
    }
    // One lane for the CPU's tasks, one at a time: each already runs on
    // every core, so two at once only share them (measured: no faster). One
    // lane for the GPU's, which runs a video's tasks side by side while they
    // fit one GPU pass (drain_gpu_queue). The last lane runs on this thread.
    std::vector<Place> lanes;
    for (const Place pool : {Place::cpu, Place::gpu}) {
        if (!queues_[slot_of(pool)].empty()) {
            lanes.push_back(pool);
        }
    }
    std::vector<std::thread> threads;
    for (std::size_t lane = 0; lane + 1 < lanes.size(); ++lane) {
        // Named in the log as the Python app named them.
        std::string thread_name = lanes[lane] == Place::gpu ? "vmaf-gpu" : "vmaf-cpu-0";
        threads.emplace_back([this, pool = lanes[lane], thread_name = std::move(thread_name)]() mutable {
            app_log::set_thread_name(std::move(thread_name));
            pool == Place::gpu ? drain_gpu_queue() : drain_queue(pool);
        });
    }
    if (!lanes.empty()) {
        lanes.back() == Place::gpu ? drain_gpu_queue() : drain_queue(lanes.back());
    }
    for (std::thread& thread : threads) {
        thread.join();
    }
    if (cancel.cancelled()) {
        // A video cancelled before all of its tasks started was not finished
        // by any lane, but the tasks it did finish are still its result.
        for (const std::unique_ptr<JobRun>& run : runs_) {
            if (run->started && !run->finalized() && run->has_results()) {
                run->finish();
            }
            run->report_stopped();  // its facts, where nothing sent them: a video with no result
        }
        report_cancelled_once();
    }
    logger.info(std::string("Run ended") + (cancel.cancelled() ? " (cancelled)" : ""));
    if (lane_error_) {
        std::rethrow_exception(lane_error_);
    }
}

// The next task this queue may run, in list order, waiting until there is
// room for it; nothing once the queue is empty, the run is cancelled or a
// lane has ended with an error.
std::optional<Scheduler::Taken> Scheduler::next_task(Place pool) {
    std::unique_lock lock(mutex_);
    while (true) {
        if (cancel.cancelled() || lane_error_ || queues_[slot_of(pool)].empty()) {
            return std::nullopt;
        }
        if (std::optional<Taken> taken = take_next(pool)) {
            return taken;
        }
        // Whatever makes room signals (a GPU pass of another run's ending
        // does not: the wait's end looks again); it also checks for a Cancel.
        room_.wait_for(lock, std::chrono::milliseconds(100));
    }
}

// Takes the task this queue may start now off it, or nothing when there is
// no room for one. Called with mutex_ held.
std::optional<Scheduler::Taken> Scheduler::take_next(Place pool) {
    if (pool == Place::cpu && busy_[slot_of(pool)] >= 1) {
        return std::nullopt;
    }
    // The first task whose video is in progress, or that may start a new
    // one. A later video's task passes an earlier one's only when the
    // earlier video cannot start yet, so the videos in progress can always
    // finish. A heavy_cpu task waits while its video runs another (plan_tasks
    // split them so that their CPU time and memory do not add up). The GPU's
    // queue starts it beside the tasks already on the GPU when it fits their
    // pass (gpu_admits: the same video, within the pass's capacity and
    // memory); otherwise it waits for them to end, and no task passes it.
    std::deque<Picked>& queue = queues_[slot_of(pool)];
    for (auto entry = queue.begin(); entry != queue.end(); ++entry) {
        JobRun* run = entry->first;
        const std::size_t task = entry->second;
        const bool heavy = run->heavy_cpu(task);
        if ((heavy && heavy_running_.contains(run->index())) ||
            (!run->started && in_flight_.size() >= max_videos_in_flight)) {
            continue;
        }
        std::optional<GpuShare> share =
            pool == Place::gpu ? gpu_ledger().try_take(run->gpu_cost(task), run, pass_capacity()) : std::nullopt;
        if (pool == Place::gpu && !share) {
            return std::nullopt;
        }
        queue.erase(entry);
        ++busy_[slot_of(pool)];
        if (heavy) {
            heavy_running_.insert(run->index());
        }
        run->admitted[task] = true;
        if (!run->started) {
            run->started = true;
            in_flight_.insert(run->index());
        }
        return Taken{run, task, std::move(share)};
    }
    return std::nullopt;
}

// One lane: runs this queue's tasks one at a time until the queue is empty
// or the run is cancelled, and finishes each video whose last task it ran.
void Scheduler::drain_queue(Place pool) {
    while (std::optional<Taken> taken = next_task(pool)) {
        if (!run_taken(pool, std::move(*taken))) {
            return;
        }
    }
}

// The GPU's lane: starts its queue's tasks side by side while they fit one
// GPU pass (take_next), each on a thread of its own, and waits for them all.
// Scorers in this process (gpu_serial_) run one at a time on this thread.
void Scheduler::drain_gpu_queue() {
    if (gpu_serial_) {
        drain_queue(Place::gpu);
        return;
    }
    struct Worker {
        std::thread thread;
        std::shared_ptr<std::atomic<bool>> done;
    };
    std::vector<Worker> workers;
    while (std::optional<Taken> taken = next_task(Place::gpu)) {
        // The threads of tasks that have ended are joined as others start, so
        // that a long list leaves none waiting.
        std::erase_if(workers, [](Worker& worker) {
            if (!worker.done->load()) {
                return false;
            }
            worker.thread.join();
            return true;
        });
        auto done = std::make_shared<std::atomic<bool>>(false);
        // Named in the log as the GPU's lane was: the first task "vmaf-gpu",
        // those beside it "vmaf-gpu-2" and on.
        std::string name = workers.empty() ? "vmaf-gpu" : "vmaf-gpu-" + std::to_string(workers.size() + 1);
        workers.push_back({std::thread([this, taken = std::move(*taken), done, name = std::move(name)]() mutable {
                               app_log::set_thread_name(std::move(name));
                               run_taken(Place::gpu, std::move(taken));
                               done->store(true);
                           }),
                           done});
    }
    for (Worker& worker : workers) {
        worker.thread.join();
    }
}

bool Scheduler::run_taken(Place pool, Taken taken) {
    JobRun* run = taken.run;
    const std::size_t task = taken.task;
    bool complete = false;
    std::exception_ptr error;
    {
        // The task's thread is its share's, for a retry alone (gpu_retry_alone).
        std::optional<GpuShare::Bound> bound;
        if (taken.share) {
            bound.emplace(*taken.share);
        }
        try {
            complete = run->begin() && run->run_task(task);
            if (complete) {
                run->finish();
            }
        } catch (...) {  // only from an event's receiver: run_task keeps the task's own errors
            error = std::current_exception();
        }
    }
    if (taken.share) {
        taken.share->reset();  // before the lanes look for room
    }
    const std::lock_guard lock(mutex_);
    --busy_[slot_of(pool)];
    if (run->heavy_cpu(task)) {
        heavy_running_.erase(run->index());
    }
    if (complete) {
        in_flight_.erase(run->index());
    }
    room_.notify_all();
    if (error) {
        if (!lane_error_) {
            lane_error_ = error;
        }
        return false;
    }
    return true;
}

// The size frames are compared at, where it is known before the run: with
// black bars kept, or cut as entered by hand. Pictures with their black bars
// cut are always even-sized.
std::optional<std::pair<int, int>> planned_size(const VideoInfo& source, const VideoInfo& test,
                                                const VmafOptions& options) {
    if (options.crop_mode == CropMode::none) {
        return analysis_dimensions(source, test, options);
    }
    if (options.crop_mode == CropMode::manual && !options.resample_test) {
        try {
            return analysis_dimensions(source, test, options,
                                       box_from_edges(options.manual_source_crop, source, "the source"),
                                       box_from_edges(options.manual_test_crop, test, "the test video"));
        } catch (const CropEntryError&) {
            // Not known: the run says why it cannot cut the crop.
        }
    }
    return std::nullopt;
}

// Which of a task's metrics that have a GPU route go to the Vulkan engine (cpu_plan, hdr_plan): CAMBI, CIEDE2000
// and MS-SSIM where `options` set them to the GPU, VMAF YUV's U and V and HDR VMAF's features where VMAF's place
// for the task is the GPU (`vmaf_on_vulkan`), each only where the engine scores VMAF here (`engine`: or its
// check has not answered yet). `chroma_on_gpu`: the engine takes the U and V too. `engine_refused`: those of
// CAMBI, CIEDE2000 and MS-SSIM set to the GPU that the engine will not take (gpu_metrics_of: CIEDE2000 at an odd
// size, CAMBI of an encode of fewer bits or scaled up), which libvmaf calculates on the CPU.
struct TaskRoutes {
    const VmafOptions& options;
    bool engine = false;
    bool vmaf_on_vulkan = false;
    bool chroma_on_gpu = false;
    const std::vector<std::string>& engine_refused;

    bool on_vulkan(std::string_view key) const {
        if (engine_takes_cpu_metric(key)) {
            return engine && options.on_gpu_chosen(key) && !contains(engine_refused, key);
        }
        return vmaf_on_vulkan;
    }
};

// CAMBI's options as the run will start it (cambi_options), from what is known before the run (plan_tasks): the
// test video's crop where it is entered by hand, and the compared size `at` where it is known. Where it is not (black
// bars found in the run), its bit depth alone: the scorer then decides the rest as it starts (CpuScorer).
std::vector<std::pair<std::string, std::string>> planned_cambi_options(const VideoInfo& source, const VideoInfo& test,
                                                                       const VmafOptions& options,
                                                                       std::optional<std::pair<int, int>> at,
                                                                       int depth) {
    std::optional<CropBox> crop;
    if (options.crop_mode == CropMode::manual && !options.resample_test) {
        try {
            crop = box_from_edges(options.manual_test_crop, test, "the test video");
        } catch (const CropEntryError&) {
            // Not known: the run says why it cannot cut the crop (planned_size).
        }
    }
    const CambiInput cambi = cambi_input(source, test, crop);
    const auto [width, height] = at.value_or(std::pair(cambi.width, cambi.height));
    return cambi_options(cambi, width, height, depth);
}

// The metric `key` is part of when it is one that has a GPU route but runs on
// the CPU (`routes`), or "" for any other. Those are heavy in CPU time and memory there:
// alone at 4K on the Core Ultra 9 285K, VMAF took 5,603 MB on the CPU, CAMBI
// 2,233 MB and CIEDE2000 1,250 MB, the CPU-only metrics 92 to 1,684 MB. VMAF YUV's U
// and V make one metric.
std::string heavy_cpu_unit(const std::string& key, const TaskRoutes& routes) {
    if (is_vmaf_model_key(key)) {
        return key;  // in a CPU task's keys only: the GPU's task scores them on the GPU
    }
    if (key == vmaf_u_key || key == vmaf_v_key) {
        return routes.on_vulkan(key) && routes.chroma_on_gpu ? "" : "vmaf_yuv";
    }
    // MS-SSIM on the CPU stays with the CPU-only metrics, as before its GPU route: libvmaf's helper threads split
    // its pairs (cpu_threads), and a task of its own would decode the videos again.
    if (key.starts_with("ms_ssim")) {  // MS-SSIM, MS-SSIM YUV and its planes
        return "";
    }
    if (follows_vulkan_engine(key)) {
        return routes.on_vulkan(key) ? "" : key;
    }
    return "";
}

// `keys` (in the registry's order) with the heavy metrics (heavy_cpu_unit)
// after the first taken out: the keys left, whether they hold one, and the
// keys of each other one.
struct HeavySplit {
    std::vector<std::string> kept;
    bool kept_heavy = false;
    std::vector<std::vector<std::string>> apart;
};

HeavySplit split_heavy_units(const std::vector<std::string>& keys, const TaskRoutes& routes) {
    HeavySplit split;
    std::vector<std::string> units;  // in the order they first come
    for (const std::string& key : keys) {
        const std::string unit = heavy_cpu_unit(key, routes);
        if (unit.empty()) {
            split.kept.push_back(key);
            continue;
        }
        auto at = std::find(units.begin(), units.end(), unit);
        if (at == units.end()) {
            units.push_back(unit);
            at = units.end() - 1;
            if (units.size() > 1) {
                split.apart.emplace_back();
            }
        }
        if (at == units.begin()) {
            split.kept.push_back(key);
            split.kept_heavy = true;
        } else {
            split.apart[static_cast<std::size_t>(at - units.begin()) - 1].push_back(key);
        }
    }
    return split;
}

// Whether `metric_keys` has SSIMULACRA2 or Butteraugli set to the GPU ("gpu" where not given), which run on the
// CPU when their Vship build has none.
bool perceptual_on_vship(const std::vector<std::string>& metric_keys, const PerceptualBackends& perceptual_backends) {
    return std::any_of(metric_keys.begin(), metric_keys.end(), [&](const std::string& key) {
        const auto chosen = perceptual_backends.find(key);
        return (key == "ssimulacra2" || key == "butteraugli") &&
               (chosen == perceptual_backends.end() || chosen->second != "cpu");
    });
}

}  // namespace

bool plan_asks_vulkan_engine(const VmafOptions& options, const std::vector<std::string>& metric_keys) {
    return std::any_of(metric_keys.begin(), metric_keys.end(), [&options](const std::string& key) {
        return follows_vulkan_engine(key) && options.on_gpu_chosen(key);
    });
}

GpuAnswers plan_gpu_answers(const VmafOptions& options, const std::vector<std::string>& metric_keys,
                            const PerceptualBackends& perceptual_backends) {
    GpuAnswers answers;
    if (plan_asks_vulkan_engine(options, metric_keys)) {
        answers.engine = engine_place(gpu_probes_token());
    }
    if (perceptual_on_vship(metric_keys, perceptual_backends)) {
        answers.vship = detect_vship_device(options.vship_build, gpu_probes_token()).first.has_value();
    }
    return answers;
}

GpuChecks gpu_checks_for(const VmafOptions& options, const std::vector<std::string>& metric_keys,
                         const PerceptualBackends& perceptual_backends) {
    GpuChecks checks;
    if (perceptual_on_vship(metric_keys, perceptual_backends) || contains(metric_keys, "cvvdp")) {
        checks.vship.insert(options.vship_build);
    }
    checks.vmaf = (options.vmaf_on_gpu && (contains(metric_keys, "vmaf") || contains(metric_keys, "vmaf_neg"))) ||
                  plan_asks_vulkan_engine(options, metric_keys);
    checks.v1 = options.vmaf_on_gpu && contains(metric_keys, "vmaf_v1");
    checks.gpu_kind = !checks.vship.empty() || checks.vmaf || checks.v1;
    return checks;
}

void add(GpuChecks& into, const GpuChecks& more) {
    into.vship.insert(more.vship.begin(), more.vship.end());
    into.vmaf = into.vmaf || more.vmaf;
    into.v1 = into.v1 || more.v1;
    into.gpu_kind = into.gpu_kind || more.gpu_kind;
}

void add_child_warm_up(ChildWarmUp& into, const GpuChecks& checks) { into.vulkan = into.vulkan || checks.gpu_kind; }

bool gpu_checks_ready(const GpuChecks& checks) {
    return std::all_of(checks.vship.begin(), checks.vship.end(), vship_probe_ready) &&
           (!checks.vmaf || gpu_vmaf_probe_ready()) && (!checks.v1 || v1_probe_ready()) &&
           (!checks.gpu_kind || small_integrated_gpu_ready());
}

void run_gpu_checks(const GpuChecks& checks) {
    // One thread per kind of check, so that the run waits for the longest rather than their sum; the futures'
    // ends wait for every one. The Vship builds share one, in their order: a process that probes without a child
    // can load only one Vship build, and the first in the order is the one a run uses by default.
    std::vector<std::future<void>> running;
    if (!checks.vship.empty()) {
        running.push_back(std::async(std::launch::async, [builds = checks.vship] {
            for (const VshipBuild build : builds) {
                detect_vship_device(build, gpu_probes_token());
            }
        }));
    }
    if (checks.vmaf) {
        running.push_back(std::async(std::launch::async, [] {
            forget_failed_gpu_vmaf_probe();
            gpu_vmaf_backend(gpu_probes_token());
        }));
    }
    if (checks.v1) {
        running.push_back(std::async(std::launch::async, [] { v1_available(gpu_probes_token()); }));
    }
    if (checks.gpu_kind) {
        running.push_back(std::async(std::launch::async, [] { small_integrated_gpu(gpu_probes_token()); }));
    }
    for (std::future<void>& check : running) {
        check.get();
    }
}

std::vector<std::string> fallback_notes(const std::vector<std::pair<std::string, std::string>>& failures,
                                        const std::vector<std::string>& calculated) {
    std::vector<std::pair<std::string, std::vector<std::string>>> by_reason;
    for (const auto& [key, why] : failures) {
        if (!contains(calculated, key)) {
            continue;  // a saved score: nothing moved to the CPU
        }
        const auto same = std::find_if(by_reason.begin(), by_reason.end(),
                                       [&why](const auto& reason) { return reason.first == why; });
        (same != by_reason.end() ? same->second : by_reason.emplace_back(why, std::vector<std::string>{}).second)
            .push_back(key);
    }
    std::vector<std::string> notes;
    for (const auto& [why, keys] : by_reason) {
        notes.push_back("The GPU check failed (" + std::string(without_full_stop(why)) + "); calculating " +
                        metric_labels(keys, " and ") +
                        " on the CPU\xE2\x80\xA6");
    }
    return notes;
}

void keep_exact_lumas(MetricResultSet& kept, const MetricResultSet& saved, const std::vector<std::string>& asked) {
    for (const PlanesMetric& metric : planes_metrics) {
        const std::string y(metric.y);
        if (!contains(asked, metric.key) || kept.has(y)) {
            continue;
        }
        if (const FrameMetricResult* luma = exact_luma(saved, y)) {
            FrameMetricResult plane = *luma;
            plane.key = y;
            kept.add(std::move(plane));
        }
    }
}

namespace {

// What plan_tasks decides once, for its steps.
struct PlanContext {
    int depth = 8;  // the bit depth the videos are compared at
    // The size compared at, where VMAF's family or VMAF YUV's U and V are calculated and it is known before the run.
    std::optional<std::pair<int, int>> size;
    bool engine = true;         // the Vulkan engine scores here, or its check has not answered yet
    bool chroma_on_gpu = true;  // VMAF YUV's U and V fit the engine at `size` (or the size is not known)
};

// The metrics to calculate, in the registry's order: those asked for that have no saved score, with their
// planes.
//
// A metric of three planes calculated here calculates its planes too,
// asked for or not: they come from the same pass at no extra cost, and
// saved (with_planes) they need no run when they are shown. VMAF YUV and
// its Y are made from VMAF and its U and V (JobRun::merged), VMAF asked
// for with them (with_metric_inputs): the U and V are calculated in their
// place.
std::vector<std::string> keys_to_calculate(const PlanInputs& inputs) {
    const auto calculated = [&inputs](std::string_view key) {
        return contains(inputs.metric_keys, key) && !inputs.saved.has(std::string(key));
    };
    std::vector<std::string> keys;
    for (const MetricDefinition& metric : metrics()) {  // the registry's order
        const std::string key(metric.key);
        const bool asked = contains(inputs.metric_keys, key) || (metric.is_plane() && calculated(metric.plane_of));
        if (asked && !inputs.saved.has(key) && key != "vmaf_yuv" && key != "vmaf_yuv_y") {
            keys.push_back(key);
        }
    }
    // PSNR YUV, PSNR YUV (MSE) and SSIM YUV whose Y is saved with its scores
    // as calculated (PSNR's or SSIM's, or their Y's: the same scores) are
    // made of it and their U and V, calculated alone (make_611): their
    // scores are the same, without a pass over the luma. Only where the U
    // and V are calculated here (saved, they are rounded).
    for (const PlanesMetric& metric : planes_metrics) {
        if (contains(keys, metric.key) && exact_luma(inputs.saved, metric.y) != nullptr && contains(keys, metric.u) &&
            contains(keys, metric.v)) {
            std::erase(keys, metric.key);
            std::erase(keys, metric.y);
        }
    }
    return keys;
}

PlanContext context_of(const PlanInputs& inputs, const std::vector<std::string>& keys) {
    PlanContext context;
    context.depth = bit_depth(analysis_pix_fmt({inputs.source.pix_fmt, inputs.test.pix_fmt}));
    if (has_vmaf_model_key(keys) || contains(keys, vmaf_u_key) || contains(keys, vmaf_v_key)) {
        context.size = planned_size(inputs.source, inputs.test, inputs.options);
    }
    context.engine = !inputs.gpu.engine || inputs.gpu.engine->on_engine;
    // A size not known before the run is taken for one whose U and V the engine takes (the black bars cut leave
    // an even size).
    context.chroma_on_gpu = !context.size || chroma_vmaf_fits_gpu(context.size->first, context.size->second,
                                                                  context.depth, inputs.options.model);
    return context;
}

// SSIMULACRA2 and Butteraugli chosen for the CPU make a task of their own,
// in the CPU's queue: in Vship's task they would be calculated after its
// GPU passes, holding the GPU meanwhile. CVVDP runs on the GPU only.
// Returns Vship's task and the CPU's.
std::pair<MetricTask, MetricTask> place_perceptual(const PlanInputs& inputs, const std::vector<std::string>& keys) {
    MetricTask vship{TaskKind::perceptual, {}};
    MetricTask perceptual_cpu{TaskKind::perceptual_cpu, {}};
    for (const std::string& key : keys) {
        if (is_perceptual_metric(key)) {
            const auto chosen = inputs.perceptual_backends.find(key);
            const bool cpu = key != "cvvdp" && chosen != inputs.perceptual_backends.end() && chosen->second == "cpu";
            (cpu ? perceptual_cpu : vship).metric_keys.push_back(key);
        }
    }
    // SSIMULACRA2 and Butteraugli on the CPU, set there or by Vship finding no GPU: one at a time in their task
    // (MetricRouting::run_on_cpu).
    perceptual_cpu.heavy_cpu = true;
    vship.heavy_cpu =
        !inputs.gpu.vship && (contains(vship.metric_keys, "ssimulacra2") || contains(vship.metric_keys, "butteraugli"));
    return {std::move(vship), std::move(perceptual_cpu)};
}

// FFmpeg's task and the GPU's: VMAF, NEG and v1 where scores_on_gpu places them, the rest of the metrics that are
// not perceptual in FFmpeg's. FFmpeg's task notes the metrics the GPU's check moved to the CPU.
std::pair<MetricTask, MetricTask> place_vmaf_family(const PlanInputs& inputs, const std::vector<std::string>& keys,
                                                    const PlanContext& context) {
    const VmafOptions& options = inputs.options;
    GpuModels on_gpu;
    std::vector<std::pair<std::string, std::string>> check_failures;  // (key, why) of scores_on_gpu
    if (has_vmaf_model_key(keys)) {
        // Planned before the run, whose checks of the GPU have answered (the
        // window waits for them, the command line asks as it starts): none
        // of the run's to cancel.
        on_gpu = scores_on_gpu(contains(inputs.metric_keys, "vmaf"), contains(inputs.metric_keys, "vmaf_neg"),
                               options.model, options.vmaf_on_gpu, context.depth, context.size, gpu_probes_token(),
                               contains(inputs.metric_keys, "vmaf_v1"), options.model_v1, &check_failures,
                               inputs.gpu.vmaf ? &*inputs.gpu.vmaf : nullptr);
    }
    MetricTask ffmpeg{TaskKind::ffmpeg, {}};
    ffmpeg.fallbacks = fallback_notes(check_failures, keys);
    MetricTask gpu{TaskKind::gpu_vmaf, {}};
    for (const std::string& key : keys) {
        if (is_perceptual_metric(key)) {
            continue;  // place_perceptual's
        }
        const bool scored_on_gpu = std::any_of(on_gpu.begin(), on_gpu.end(),
                                               [&key](const auto& model) { return model.first == key; });
        (scored_on_gpu ? gpu : ffmpeg).metric_keys.push_back(key);
    }
    return {std::move(ffmpeg), std::move(gpu)};
}

// CIEDE2000, CAMBI, MS-SSIM and MS-SSIM YUV set to the GPU, where the Vulkan engine takes them, make a GPU pass
// of their own (MetricTask::engine_lane), in the GPU's queue: on the GPU beside VMAF's or Vship's tasks only
// where their weights and memory fit one pass (gpu_share.h), and the CPU-only metrics do not wait for them.
// Each pass decodes the videos itself. Those it cannot take as
// known before the run (gpu_metrics_of: CIEDE2000 and MS-SSIM YUV at an odd size, CAMBI with options it does not
// take, planned_cambi_options) stay with the CPU-only metrics, counted as heavy there (engine_refused): in the
// lane libvmaf would calculate them on the CPU while holding the GPU's queue. With VMAF on the CPU too: in its
// task, in the CPU's queue, they would be on the GPU beside another video's or Vship's pass.
// Returns the engine's task, its metrics taken from FFmpeg's, and the metrics the engine refused.
std::pair<MetricTask, std::vector<std::string>> take_engine_lane(const PlanInputs& inputs, const PlanContext& context,
                                                                 MetricTask& ffmpeg) {
    MetricTask engines{TaskKind::ffmpeg, {}};
    engines.engine_lane = true;
    std::vector<std::string> engine_refused;
    if (context.engine) {
        const VmafOptions& options = inputs.options;
        std::vector<std::string> candidates;
        std::copy_if(
            ffmpeg.metric_keys.begin(), ffmpeg.metric_keys.end(), std::back_inserter(candidates),
            [&options](const std::string& key) { return engine_takes_cpu_metric(key) && options.on_gpu_chosen(key); });
        if (!candidates.empty()) {
            const std::optional<std::pair<int, int>> at =
                context.size ? context.size : planned_size(inputs.source, inputs.test, options);
            const bool odd = at && (at->first % 2 != 0 || at->second % 2 != 0);
            const std::vector<std::string> taken = gpu_metrics_of(
                candidates, odd, planned_cambi_options(inputs.source, inputs.test, options, at, context.depth));
            for (const std::string& key : candidates) {  // in the registry's order
                if (contains(taken, key)) {
                    engines.metric_keys.push_back(key);
                    std::erase(ffmpeg.metric_keys, key);
                } else {
                    engine_refused.push_back(key);
                }
            }
        }
    }
    // The metrics the plan sends to the GPU (MetricTask::gpu_planned): the engine lane's, and VMAF YUV's U and V
    // where the engine scores them (plan_chroma).
    engines.gpu_planned = engines.metric_keys;
    return {std::move(engines), std::move(engine_refused)};
}

// PSNR, SSIM, XPSNR and HDR VMAF beside VMAF on the GPU, from the GPU's decode, when both parts still run
// (score_hdr_beside, score_gpu_and_cpu). Not metrics that cannot share its pass: in the GPU's task they would
// decode the videos again while holding the GPU's queue. HDR VMAF does not change which those are.
void share_decode_beside(const PlanInputs& inputs, const std::vector<std::string>& keys, const MetricTask& engines,
                         MetricTask& ffmpeg, MetricTask& gpu) {
    std::vector<std::string> cpu_keys = ffmpeg.metric_keys;
    std::erase(cpu_keys, "vmaf_hdr");
    if (inputs.share_decode && !cpu_metrics_need_every_frame(cpu_keys, inputs.options.n_subsample) &&
        !gpu.metric_keys.empty() && !ffmpeg.metric_keys.empty() &&
        std::all_of(ffmpeg.metric_keys.begin(), ffmpeg.metric_keys.end(),
                    [](const std::string& key) { return is_cpu_metric(key) || key == "vmaf_hdr"; })) {
        gpu.cpu_beside = std::move(ffmpeg.metric_keys);
        ffmpeg.metric_keys.clear();
        gpu.metric_keys.clear();
        for (const std::string& key : keys) {  // in the registry's order
            if (!is_perceptual_metric(key) && !contains(engines.metric_keys, key)) {
                gpu.metric_keys.push_back(key);
            }
        }
    }
}

// A task's metrics that have a GPU route but run on the CPU (heavy_cpu_unit), but the first, each in a task of
// FFmpeg's own (heavy_cpu, and vmaf_on_cpu as `vmaf_on_cpu` says), taken from `task_keys`; and whether
// `task_keys` kept one.
struct HeavyTasks {
    bool kept_heavy = false;
    std::vector<MetricTask> apart;
};

HeavyTasks split_heavy(std::vector<std::string>& task_keys, const TaskRoutes& routes, bool vmaf_on_cpu) {
    HeavySplit parts = split_heavy_units(task_keys, routes);
    task_keys = std::move(parts.kept);
    HeavyTasks split{parts.kept_heavy, {}};
    for (std::vector<std::string>& part : parts.apart) {
        MetricTask task{TaskKind::ffmpeg, std::move(part)};
        task.vmaf_on_cpu = vmaf_on_cpu;
        task.heavy_cpu = true;
        split.apart.push_back(std::move(task));
    }
    return split;
}

// VMAF YUV's U and V among `task_keys` are sent to the GPU (MetricTask::gpu_planned) where the engine scores
// them (heavy_cpu_unit's routes: VMAF's place is the engine, at a size it takes).
void plan_chroma(MetricTask& task, const std::vector<std::string>& task_keys, bool vmaf_on_vulkan, bool chroma_on_gpu) {
    for (const char* key : {vmaf_u_key, vmaf_v_key}) {
        if (vmaf_on_vulkan && chroma_on_gpu && contains(task_keys, key)) {
            task.gpu_planned.emplace_back(key);
        }
    }
}

// The video's tasks, those with metrics, in the order the queues take them. The GPU's queue takes a video's
// tasks in this order: VMAF's, Vship's, then the engine's (the maintainer's choice), those that run alone last
// (arrange_gpu_tasks).
std::vector<MetricTask> assemble(MetricTask ffmpeg, std::vector<MetricTask> from_ffmpeg, MetricTask gpu,
                                 std::vector<MetricTask> from_gpu, MetricTask vship, MetricTask engines,
                                 MetricTask perceptual_cpu) {
    std::vector<MetricTask> tasks;
    const auto add = [&tasks](MetricTask& task) {
        if (!task.metric_keys.empty()) {
            tasks.push_back(std::move(task));
        }
    };
    add(ffmpeg);
    std::for_each(from_ffmpeg.begin(), from_ffmpeg.end(), add);
    add(gpu);
    std::for_each(from_gpu.begin(), from_gpu.end(), add);
    add(vship);
    add(engines);
    add(perceptual_cpu);
    return tasks;
}

}  // namespace

std::vector<MetricTask> plan_tasks(const PlanInputs& inputs) {
    // Each metric with a saved score is left out (the run's result takes the
    // saved one). Where the others are calculated is decided from every
    // metric asked for, saved or not, so that one calculated alone is
    // calculated where it would be with the rest, and its score is the same:
    // VMAF, NEG and v1 are placed together, on the GPU or not, as the run of
    // the whole family would place them, and the CPU's task keeps its place
    // (JobRun::execute_task).
    const std::vector<std::string> keys = keys_to_calculate(inputs);
    const PlanContext context = context_of(inputs, keys);
    auto [vship, perceptual_cpu] = place_perceptual(inputs, keys);
    auto [ffmpeg, gpu] = place_vmaf_family(inputs, keys, context);
    // The CPU's task keeps VMAF, NEG or v1 (a model file, say), and with it VMAF YUV's U and V and HDR VMAF.
    const bool vmaf_on_cpu = has_vmaf_model_key(ffmpeg.metric_keys);
    auto [engines, engine_refused] = take_engine_lane(inputs, context, ffmpeg);
    share_decode_beside(inputs, keys, engines, ffmpeg, gpu);
    // At most one metric that has a GPU route but runs on the CPU in a task (heavy_cpu_unit): FFmpeg's task keeps
    // the first with the CPU-only metrics, the GPU's task the first beside VMAF, and each other one is calculated
    // in a task of FFmpeg's own. The CPU's task with VMAF, NEG or v1 keeps VMAF YUV's U and V and HDR VMAF on the
    // CPU (JobRun::execute_task), and so do the tasks split from it; CAMBI, CIEDE2000 and MS-SSIM go where they are
    // set (TaskRoutes).
    const VmafOptions& options = inputs.options;
    const bool ffmpeg_vmaf_on_vulkan = options.vmaf_on_gpu && context.engine && !vmaf_on_cpu;
    const bool gpu_vmaf_on_vulkan = options.vmaf_on_gpu && context.engine;
    ffmpeg.vmaf_on_cpu = vmaf_on_cpu;
    HeavyTasks from_ffmpeg = split_heavy(
        ffmpeg.metric_keys,
        TaskRoutes{options, context.engine, ffmpeg_vmaf_on_vulkan, context.chroma_on_gpu, engine_refused}, vmaf_on_cpu);
    ffmpeg.heavy_cpu = from_ffmpeg.kept_heavy;
    HeavyTasks from_gpu = split_heavy(
        gpu.cpu_beside, TaskRoutes{options, context.engine, gpu_vmaf_on_vulkan, context.chroma_on_gpu, engine_refused},
        false);
    gpu.heavy_cpu = from_gpu.kept_heavy;
    for (const MetricTask& task : from_gpu.apart) {
        for (const std::string& key : task.metric_keys) {
            std::erase(gpu.metric_keys, key);  // no longer beside VMAF
        }
    }
    plan_chroma(ffmpeg, ffmpeg.metric_keys, ffmpeg_vmaf_on_vulkan, context.chroma_on_gpu);
    plan_chroma(gpu, gpu.cpu_beside, gpu_vmaf_on_vulkan, context.chroma_on_gpu);
    return assemble(std::move(ffmpeg), std::move(from_ffmpeg.apart), std::move(gpu), std::move(from_gpu.apart),
                    std::move(vship), std::move(engines), std::move(perceptual_cpu));
}

std::vector<MetricTask> arrange_gpu_tasks(std::vector<MetricTask> tasks, bool together, int capacity, int width,
                                          int height) {
    const auto cost_of = [width, height](const MetricTask& task) {
        std::vector<std::string> keys = task.metric_keys;
        keys.insert(keys.end(), task.cpu_beside.begin(), task.cpu_beside.end());
        return gpu_task_cost(task.kind == TaskKind::perceptual, keys, width, height, task.heavy_cpu);
    };
    // The lightest of the video's other GPU tasks (VMAF's, the engine's), which a Vship metric could share a pass with.
    int lightest_other = capacity + 1;
    for (const MetricTask& task : tasks) {
        if ((task.on_gpu() || task.engine_lane) && task.kind != TaskKind::perceptual) {
            lightest_other = std::min(lightest_other, cost_of(task).weight);
        }
    }
    std::vector<MetricTask> arranged;
    arranged.reserve(tasks.size() + 2);
    for (MetricTask& task : tasks) {
        if (task.kind != TaskKind::perceptual || together || capacity == gpu_pass_alone ||
            task.metric_keys.size() < 2) {
            arranged.push_back(std::move(task));
            continue;
        }
        // A Vship metric that fits a pass beside another of the video's GPU tasks (SSIMULACRA2 beside VMAF, say)
        // is a task of its own, to run beside it. The others stay one task, a pass each in one process as before:
        // they run alone either way, and a task of its own would cost its process's start (1.2 to 1.7 s at 4K on
        // an RTX 5090, against 0.35 s between passes). On the CPU (no GPU for Vship) every metric is heavy, and
        // the task stays whole.
        MetricTask rest = task;
        rest.metric_keys.clear();
        for (const std::string& key : task.metric_keys) {
            MetricTask one = task;
            one.metric_keys = {key};
            if (cost_of(one).weight + lightest_other <= capacity) {
                arranged.push_back(std::move(one));
            } else {
                rest.metric_keys.push_back(key);
            }
        }
        if (!rest.metric_keys.empty()) {
            arranged.push_back(std::move(rest));
        }
    }
    std::vector<std::size_t> gpu_slots;  // the GPU queue's tasks' places
    std::vector<MetricTask> gpu_tasks;
    for (std::size_t slot = 0; slot < arranged.size(); ++slot) {
        MetricTask& task = arranged[slot];
        if (task.on_gpu() || task.engine_lane) {
            task.gpu_cost = cost_of(task);
            gpu_slots.push_back(slot);
            gpu_tasks.push_back(std::move(task));
        }
    }
    // Among the GPU's tasks (the CPU's keep their places, and with them the order of the video's metrics), one that
    // runs alone goes after those that can share a pass, which then share it rather than wait for it. Where every
    // task runs alone (gpu_pass_alone), they keep their order.
    if (capacity != gpu_pass_alone) {
        std::stable_partition(gpu_tasks.begin(), gpu_tasks.end(),
                              [capacity](const MetricTask& task) { return task.gpu_cost.weight <= capacity; });
    }
    for (std::size_t at = 0; at < gpu_slots.size(); ++at) {
        arranged[gpu_slots[at]] = std::move(gpu_tasks[at]);
    }
    return arranged;
}

ComparisonResult run_job_task(const RunEnvironment& environment, const VmafJob& job, const VmafOptions& options,
                              const ProgressCallback& on_progress, const StatusCallback& on_status,
                              const CancelToken& cancel) {
    if (options.resample_test) {
        // Named by the job, as run_vmaf's results are: another display's run
        // of a resolution test carries that display's name, not the test's.
        ComparisonResult result =
            run_resample_test(environment, job.source_info, options, on_progress, on_status, cancel);
        result.distorted = job.result_distorted_path.value_or(result.distorted);
        return result;
    }
    return run_vmaf(environment, job.source_info, job.distorted_info, options, on_progress, on_status, cancel,
                    job.result_distorted_path, job.gpu_answers.engine);
}

void run_jobs(const std::vector<VmafJob>& jobs, const RunEvents& events, const TaskRunner& runner,
              const PerceptualRunner& perceptual, bool gpu_metrics_together, int gpu_capacity,
              const CancelToken& cancel) {
    Scheduler(jobs, events, runner, perceptual, gpu_metrics_together, gpu_capacity, cancel).run();
}

void run_jobs(const std::vector<VmafJob>& jobs, const RunEvents& events, const TaskRunner& runner,
              const CancelToken& cancel) {
    run_jobs(jobs, events, runner, PerceptualRunner(), false, gpu_pass_capacity, cancel);
}

CropPair job_crops(const VmafJob& job, const std::string& ffmpeg, const CancelToken& cancel) {
    const VmafOptions& options = job.options;
    if (options.resample_test) {  // both of its sides are the source's, cut by its own box
        const std::optional<CropBox> own = source_own_crop(options.crop_choice(), ffmpeg, job.source_info, cancel,
                                                           std::nullopt, options.scale_algorithm);
        return {own, own};
    }
    return resolve_crops(ffmpeg, job.source_info, job.distorted_info, options.crop_choice(), options.scale_algorithm,
                         cancel, {});
}

void calculate_saved_scores_of_other_bars(std::vector<VmafJob>& jobs, const std::string& ffmpeg,
                                          const CancelToken& cancel) {
    for (VmafJob& job : jobs) {
        if (!job.cached_result || job.cached_metrics.empty()) {
            continue;
        }
        const VmafOptions& options = job.options;
        CropPair now;
        try {
            now = job_crops(job, ffmpeg, cancel);
        } catch (const Cancelled&) {
            return;
        } catch (const std::exception&) {
            continue;  // left as planned: its run finds them again, and says why it cannot
        }
        if (cuts_as_saved(*job.cached_result, job.source_info, job.distorted_info, now.first, now.second)) {
            continue;
        }
        std::vector<MetricTask> tasks;
        try {
            const MetricResultSet none_saved;
            tasks = plan_tasks({.source = job.source_info,
                                .test = job.distorted_info,
                                .options = options,
                                .metric_keys = job.metric_keys,
                                .perceptual_backends = job.perceptual_backends,
                                .saved = none_saved,
                                .share_decode = job.share_decode,
                                .gpu = job.gpu_answers});
        } catch (const std::exception&) {
            continue;  // as planned, its saved scores left out of the result (JobRun::saved_scores_fit)
        }
        logger.info(job.label + ": its saved " + metric_labels(job.cached_metrics.keys()) +
                    " were made with other black bars than this run cuts: calculated again with the rest");
        job.tasks = std::move(tasks);
        job.cached_result.reset();
        job.cached_metrics = MetricResultSet();
    }
}

// ------------------------------------------------------------- JobScheduler

// What the Scheduler refers to, kept here for as long as it runs.
struct JobScheduler::Parts {
    Parts(std::vector<VmafJob> jobs_given, RunEvents events_given, TaskRunner runner_given,
          PerceptualRunner perceptual_given, bool gpu_metrics_together, int gpu_capacity, CancelToken cancel_given)
        : jobs(std::move(jobs_given)),
          events(std::move(events_given)),
          runner(std::move(runner_given)),
          perceptual(std::move(perceptual_given)),
          cancel(std::move(cancel_given)),
          scheduler(jobs, events, runner, perceptual, gpu_metrics_together, gpu_capacity, cancel) {}

    std::vector<VmafJob> jobs;  // planned anew only before the run (calculate_saved_scores_of_other_bars)
    const RunEvents events;
    const TaskRunner runner;
    const PerceptualRunner perceptual;
    const CancelToken cancel;
    Scheduler scheduler;  // last: it refers to the rest
};

JobScheduler::JobScheduler(std::vector<VmafJob> jobs, RunEvents events, TaskRunner runner, PerceptualRunner perceptual,
                           bool gpu_metrics_together, int gpu_capacity, CancelToken cancel)
    : parts_(std::make_unique<Parts>(std::move(jobs), std::move(events), std::move(runner), std::move(perceptual),
                                     gpu_metrics_together, gpu_capacity, std::move(cancel))) {}

JobScheduler::~JobScheduler() = default;

void JobScheduler::run() { parts_->scheduler.run(); }

void JobScheduler::cancel_job(std::size_t index) {
    CancelToken job = parts_->scheduler.job_cancels.at(index);  // a handle on the job's own state
    job.cancel();
}

const std::vector<VmafJob>& JobScheduler::jobs() const { return parts_->jobs; }

void JobScheduler::calculate_saved_scores_of_other_bars(const std::string& ffmpeg) {
    vml::calculate_saved_scores_of_other_bars(parts_->jobs, ffmpeg, parts_->cancel);
}

}  // namespace vml
