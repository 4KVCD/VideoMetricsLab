#include "vml/job_runner.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <deque>
#include <exception>
#include <list>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "job_parts.h"
#include "job_result.h"
#include "job_run.h"
#include "scheduler.h"
#include "vml/app_log.h"
#include "vml/cancel.h"
#include "vml/crop_detect.h"
#include "vml/device.h"
#include "vml/ffmpeg_run.h"
#include "vml/gpu_share.h"
#include "vml/isolated.h"
#include "vml/metrics.h"
#include "vml/options.h"
#include "vml/direct_metrics.h"
#include "vml/results.h"
#include "vml/run_events.h"
#include "vml/task_plan.h"
#include "vml/video.h"
#include "vml/vmaf_job.h"
#include "vml/vship_run.h"

namespace vml {

namespace job_parts {

namespace {

// Maps Device to its index in Scheduler's 2-element per-device arrays.
constexpr std::size_t slot_of(Device device) { return device == Device::gpu ? 1 : 0; }

}  // namespace

void Scheduler::run() {
    for (std::size_t index = 0; index < jobs_.size(); ++index) {
        runs_.push_back(std::make_unique<JobRun>(*this, index, jobs_[index]));
        admission_.push_back({false, std::vector<bool>(runs_.back()->task_count(), false), {}});
    }
    gpu_serial_ = !isolation_program().has_value();
    logger.info(std::string(app_log::run_start) + " " + std::to_string(jobs_.size()) +
                " video(s), CPU metrics one task at a time, GPU metrics one video at a time, " +
                gpu_sharing_text() + (gpu_metrics_together ? ", Vship's in one pass" : ""));
    for (const std::unique_ptr<JobRun>& run : runs_) {
        logger.info(run->describe());
    }
    std::array<bool, 2> need_lane{false, false};
    for (const std::unique_ptr<JobRun>& run : runs_) {
        if (run->task_count() == 0) {
            if (run->begin()) {
                run->finish();  // All metrics cached: emit finished result immediately.
            }
            continue;
        }
        for (std::size_t task = 0; task < run->task_count(); ++task) {
            const std::size_t slot = slot_of(run->pool_of(task));
            need_lane[slot] = true;
            if (!run->stands_by(task)) {
                queues_[slot].emplace_back(run.get(), task);
            }
        }
    }
    // Run one CPU lane (one task at a time; each already uses all cores) and one GPU lane
    // (co-scheduling tasks of the same video that fit one GPU pass). The last active lane runs on this thread.
    // Start a lane whenever any task — including a standby fallback task — belongs to its pool.
    std::vector<Device> lanes;
    for (const Device pool : {Device::cpu, Device::gpu}) {
        if (need_lane[slot_of(pool)]) {
            lanes.push_back(pool);
        }
    }
    std::vector<std::thread> threads;
    for (std::size_t lane = 0; lane + 1 < lanes.size(); ++lane) {
        // Thread name for log output.
        std::string thread_name = lanes[lane] == Device::gpu ? "vmaf-gpu" : "vmaf-cpu-0";
        threads.emplace_back([this, pool = lanes[lane], thread_name = std::move(thread_name)]() mutable {
            app_log::set_thread_name(std::move(thread_name));
            pool == Device::gpu ? drain_gpu_queue() : drain_queue(pool);
        });
    }
    if (!lanes.empty()) {
        lanes.back() == Device::gpu ? drain_gpu_queue() : drain_queue(lanes.back());
    }
    for (std::thread& thread : threads) {
        thread.join();
    }
    if (cancel.cancelled()) {
        // Finalize any started video that completed at least one task before cancellation.
        for (const std::unique_ptr<JobRun>& run : runs_) {
            if (admission_[run->index()].started && !run->finalized() && run->has_results()) {
                run->finish();
            }
            run->report_stopped(VideoEnd::canceled);  // Emit facts for videos stopped with no result.
        }
        report_cancelled_once();
    } else if (lane_error_) {
        // An event callback threw; mark remaining videos failed.
        for (const std::unique_ptr<JobRun>& run : runs_) {
            try {
                run->report_stopped(VideoEnd::failed);
            } catch (const std::exception& error) {  // Preserve the original callback error.
                logger.warning(std::string("A video could not be told that the run failed: ") + error.what());
            }
        }
    }
    logger.info(std::string("Run ended") + (cancel.cancelled() ? " (canceled)" : ""));
    if (lane_error_) {
        std::rethrow_exception(lane_error_);
    }
}

// Waits for and claims the next runnable task in `pool`, or returns nullopt when all queues are drained,
// cancelled, or a lane failed.
std::optional<Scheduler::Taken> Scheduler::next_task(Device pool) {
    std::unique_lock lock(mutex_);
    while (true) {
        if (cancel.cancelled() || lane_error_ || all_done()) {
            return std::nullopt;
        }
        std::optional<Taken> taken = take_next(pool);
        if (const std::vector<WaitsToSend> changed = changed_waits(); !changed.empty()) {
            // Release `mutex_` before calling into JobRun / event callbacks.
            lock.unlock();
            std::exception_ptr error;
            try {
                for (const WaitsToSend& video : changed) {
                    video.run->take_waits(video.waits);
                }
            } catch (...) {  // Propagate callback exception like run_taken().
                error = std::current_exception();
            }
            lock.lock();
            if (error) {
                lane_error_ = lane_error_ ? lane_error_ : error;
                room_.notify_all();
                return std::nullopt;
            }
            if (!taken) {
                continue;  // Re-check queue in case room opened while unlocked.
            }
        }
        if (taken) {
            return taken;
        }
        // Poll every 100 ms to detect cancellation and external GPU ledger releases.
        room_.wait_for(lock, std::chrono::milliseconds(100));
    }
}

// Called with mutex_ held.
bool Scheduler::all_done() const {
    return running_.empty() &&
           std::all_of(queues_.begin(), queues_.end(), [](const std::deque<Picked>& queue) { return queue.empty(); });
}

// Pops the next eligible task from `pool`, or returns nullopt if no capacity is available (mutex_ held).
std::optional<Scheduler::Taken> Scheduler::take_next(Device pool) {
    if (pool == Device::cpu && busy_[slot_of(pool)] >= 1) {
        return std::nullopt;
    }
    // Scan in queue order respecting max_videos_in_flight, heavy_cpu exclusivity per video, and GPU pass budget.
    // If a video's GPU task does not fit, only other fitting tasks of that same video may bypass it.
    std::deque<Picked>& queue = queues_[slot_of(pool)];
    const JobRun* waiting = nullptr;  // Video blocked on GPU capacity.
    for (auto entry = queue.begin(); entry != queue.end(); ++entry) {
        JobRun* run = entry->first;
        const std::size_t task = entry->second;
        const bool heavy = run->heavy_cpu(task);
        Admission& admission = admission_[run->index()];
        if ((waiting != nullptr && run != waiting) || (heavy && runs_heavy(run->index())) ||
            (!admission.started && in_flight_.size() >= max_videos_in_flight)) {
            continue;
        }
        // Only tasks from the same JobRun can share a pass. With no
        // sibling the first task always fits, so avoid probing free VRAM.
        // The ledger still checks memory for work packed beside the task.
        const int capacity = run->task_count() == 1 ? gpu_pass_alone : pass_capacity();
        std::optional<GpuShare> share =
            pool == Device::gpu ? gpu_ledger().try_take(run->gpu_cost(task), run, capacity) : std::nullopt;
        if (pool == Device::gpu) {
            gpu_held_elsewhere_ = !share && busy_[slot_of(pool)] == 0;
            if (!share) {
                waiting = run;
                continue;
            }
        }
        queue.erase(entry);
        ++busy_[slot_of(pool)];
        running_.emplace_back(run, task);
        admission.taken[task] = true;
        if (!admission.started) {
            admission.started = true;
            in_flight_.insert(run->index());
        }
        return Taken{run, task, std::move(share)};
    }
    return std::nullopt;
}

bool Scheduler::runs_heavy(std::size_t index) const {
    return std::any_of(running_.begin(), running_.end(), [index](const Picked& running) {
        return running.first->index() == index && running.first->heavy_cpu(running.second);
    });
}

// Computes why `task` is currently waiting, mirroring take_next() rules (mutex_ held).
TaskWait Scheduler::wait_of(const JobRun& run, std::size_t task) const {
    const Device pool = run.pool_of(task);
    TaskWait wait;
    wait.by_others = pool == Device::gpu && gpu_held_elsewhere_;
    for (const auto& [other, running] : running_) {
        const bool same_video = other->index() == run.index();
        if (other->pool_of(running) != pool && !(same_video && run.heavy_cpu(task) && other->heavy_cpu(running))) {
            continue;
        }
        if (same_video) {
            if (running != task) {  // Exclude self when queued to re-run while still finishing.
                wait.tasks.push_back(running);
            }
        } else {
            wait.by_others = true;
        }
    }
    return wait;
}

// Recomputes wait states for started videos and returns only those that changed (mutex_ held).
std::vector<Scheduler::WaitsToSend> Scheduler::changed_waits() {
    std::vector<WaitsToSend> changed;
    ++waits_asked_;
    for (const std::unique_ptr<JobRun>& run : runs_) {
        Admission& admission = admission_[run->index()];
        if (!admission.started) {
            continue;
        }
        std::vector<std::optional<TaskWait>> waits(run->task_count());
        for (std::size_t task = 0; task < waits.size(); ++task) {
            if (!admission.taken[task]) {
                waits[task] = wait_of(*run, task);
            }
        }
        if (waits != admission.waits) {
            admission.waits = waits;
            changed.push_back({run.get(), {waits_asked_, std::move(waits)}});
        }
    }
    return changed;
}

// Drains `pool` serially on the current thread.
void Scheduler::drain_queue(Device pool) {
    while (std::optional<Taken> taken = next_task(pool)) {
        if (!run_taken(pool, std::move(*taken))) {
            return;
        }
    }
}

// Drains the GPU queue, spawning a worker thread per co-scheduled task (or running serially when gpu_serial_).
void Scheduler::drain_gpu_queue() {
    if (gpu_serial_) {
        drain_queue(Device::gpu);
        return;
    }
    struct Worker {
        explicit Worker(Taken task) : taken(std::move(task)) {}
        Taken taken;
        std::atomic<bool> done = false;
        std::thread thread;  // Declared last so it joins/destroys before the members it uses.
    };
    std::list<Worker> workers;  // std::list keeps Worker addresses stable for running threads.
    while (std::optional<Taken> taken = next_task(Device::gpu)) {
        // Reap finished worker threads incrementally.
        std::erase_if(workers, [](Worker& worker) {
            if (!worker.done) {
                return false;
            }
            worker.thread.join();
            return true;
        });
        // Log thread names: "vmaf-gpu", "vmaf-gpu-2", ...
        std::string name = workers.empty() ? "vmaf-gpu" : "vmaf-gpu-" + std::to_string(workers.size() + 1);
        // Do not let an exception escape while other workers are unjoined.
        Worker* worker = nullptr;
        try {
            worker = &workers.emplace_back(std::move(*taken));  // Leaves `taken` intact if allocation throws.
            worker->thread = std::thread([this, worker, name = std::move(name)]() mutable {
                app_log::set_thread_name(std::move(name));
                run_taken(Device::gpu, std::move(worker->taken));
                worker->done = true;
            });
        } catch (const std::exception&) {
            // Thread creation failed; run inline on this lane thread.
            run_taken(Device::gpu, std::move(worker != nullptr ? worker->taken : *taken));
            if (worker != nullptr) {
                workers.pop_back();
            }
            try {
                logger.warning("A GPU task ran on the GPU lane's own thread: no other could be started");
            } catch (const std::exception&) {
                // Ignore allocation failure when logging.
            }
        }
    }
    for (Worker& worker : workers) {
        worker.thread.join();
    }
}

bool Scheduler::run_taken(Device pool, Taken taken) {
    JobRun* run = taken.run;
    const std::size_t task = taken.task;
    bool complete = false;
    std::vector<std::size_t> again;
    std::exception_ptr error;
    {
        // Bind the GPU share to this thread so gpu_retry_alone() can locate it.
        std::optional<GpuShare::Bound> bound;
        if (taken.share) {
            bound.emplace(*taken.share);
        }
        try {
            logger.mark("Task admitted " + std::to_string(task));
            complete = run->begin() && run->run_task(task, taken.share ? std::optional(taken.share->room_mb()) : std::nullopt);
            if (complete) {
                run->finish();
            } else {
                again = run->take_again();
            }
        } catch (...) {  // Event callback exception (run_task catches task errors internally).
            error = std::current_exception();
        }
    }
    if (taken.share) {
        taken.share->reset();  // Release GPU budget before waking waiting lanes.
    }
    const std::lock_guard lock(mutex_);
    --busy_[slot_of(pool)];
    std::erase(running_, Picked(run, task));
    if (complete) {
        in_flight_.erase(run->index());
    }
    for (const std::size_t next : again) {
        queues_[slot_of(run->pool_of(next))].emplace_front(run, next);  // Prioritize ahead of later videos.
        admission_[run->index()].taken[next] = false;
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

}  // namespace job_parts

using namespace job_parts;

ComparisonResult run_job_task(const RunEnvironment& environment, const VmafJob& job, const VmafOptions& options,
                              const ProgressCallback& on_progress, const StatusCallback& on_status,
                              const CancelToken& cancel) {
    if (options.resample_test) {
        // Preserve any custom distorted label from `job` (e.g. display-specific resolution test names).
        ComparisonResult result =
            run_resample_test(environment, job.source_info, options, on_progress, on_status, cancel);
        result.distorted = job.result_distorted_path.value_or(result.distorted);
        return result;
    }
    return run_vmaf(environment, job.source_info, job.distorted_info, options, on_progress, on_status, cancel,
                    job.result_distorted_path, job.gpu_answers.engine);
}

ComparisonResult run_scoring_task(const RunEnvironment& environment, const VmafJob& job, const MetricTask& task,
                                  const VmafOptions& options, bool together, const TaskHooks& hooks,
                                  const CancelToken& cancel) {
    if (!task.is_direct()) {
        return run_job_task(environment, job, options, hooks.on_progress, hooks.on_status, cancel);
    }
    DirectTaskHooks perceptual_hooks;
    perceptual_hooks.on_progress = hooks.on_progress;
    perceptual_hooks.on_status = hooks.on_status;
    if (hooks.on_pass_done) {
        perceptual_hooks.on_pass_done = [&job, &options, on_pass_done = hooks.on_pass_done](
                                            const DirectTaskOutput& output) {
            on_pass_done(comparison_from_perceptual(job, options, output));
        };
    }
    perceptual_hooks.on_scores_dropped = hooks.on_scores_dropped;
    perceptual_hooks.on_pass = hooks.on_pass;
    perceptual_hooks.on_cpu = hooks.on_cpu;
    const DirectMetricRequest request{environment, job.source_info,         job.distorted_info,
                                    options,     job.metric_backends, job.cvvdp};
    return comparison_from_perceptual(
        job, options, run_direct_metric_task(request, task.metric_keys, together, perceptual_hooks, cancel));
}

namespace {

// Adapts legacy separate TaskRunner + DirectTaskRunner callbacks into one ScoringRunner.
ScoringRunner combine_runners(TaskRunner runner, DirectTaskRunner perceptual) {
    return [runner = std::move(runner), perceptual = std::move(perceptual)](
               const VmafJob& job, const MetricTask& task, const VmafOptions& options, bool together,
               const TaskHooks& hooks, const CancelToken& cancel) -> ComparisonResult {
        if (!task.is_direct()) {
            return runner(job, options, hooks.on_progress, hooks.on_status, cancel);
        }
        if (!perceptual) {
            throw std::logic_error("no runner for the perceptual metrics");
        }
        DirectTaskHooks perceptual_hooks;
        perceptual_hooks.on_progress = hooks.on_progress;
        perceptual_hooks.on_status = hooks.on_status;
        if (hooks.on_pass_done) {
            perceptual_hooks.on_pass_done = [&job, &options, on_pass_done = hooks.on_pass_done](
                                                const DirectTaskOutput& output) {
                on_pass_done(comparison_from_perceptual(job, options, output));
            };
        }
        perceptual_hooks.on_scores_dropped = hooks.on_scores_dropped;
        perceptual_hooks.on_pass = hooks.on_pass;
        perceptual_hooks.on_cpu = hooks.on_cpu;
        return comparison_from_perceptual(
            job, options, perceptual(job, task.metric_keys, together, perceptual_hooks, cancel));
    };
}

}  // namespace

void run_jobs(const std::vector<VmafJob>& jobs, const RunEvents& events, const ScoringRunner& runner,
              bool gpu_metrics_together, int gpu_capacity, const CancelToken& cancel) {
    Scheduler(jobs, events, runner, gpu_metrics_together, gpu_capacity, cancel).run();
}

void run_jobs(const std::vector<VmafJob>& jobs, const RunEvents& events, const TaskRunner& runner,
              const DirectTaskRunner& perceptual, bool gpu_metrics_together, int gpu_capacity,
              const CancelToken& cancel) {
    run_jobs(jobs, events, combine_runners(runner, perceptual), gpu_metrics_together, gpu_capacity, cancel);
}

void run_jobs(const std::vector<VmafJob>& jobs, const RunEvents& events, const TaskRunner& runner,
              const CancelToken& cancel) {
    run_jobs(jobs, events, runner, DirectTaskRunner(), false, gpu_pass_capacity, cancel);
}

CropPair job_crops(const VmafJob& job, const std::string& ffmpeg, const CancelToken& cancel) {
    const VmafOptions& options = job.options;
    if (options.resample_test) {  // Resolution tests crop both sides to the source's own crop box.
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
            continue;  // Leave plan intact; the actual run will report the crop error.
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
                                .metric_backends = job.metric_backends,
                                .saved = none_saved,
                                .share_decode = job.share_decode,
                                .gpu = job.gpu_answers,
                                .share_side_scorers = job.share_side_scorers});
        } catch (const std::exception&) {
            continue;  // Keep original plan; JobRun::saved_scores_fit() will omit mismatched cached scores.
        }
        logger.info(job.label + ": its saved " + metric_labels(job.cached_metrics.keys()) +
                    " were made with other black bars than this run cuts: calculated again with the rest");
        job.tasks = std::move(tasks);
        job.cached_result.reset();
        job.cached_metrics = MetricResultSet();
    }
}

// ------------------------------------------------------------- JobScheduler

// Owns all state referenced by `Scheduler` for the lifetime of JobScheduler.
struct JobScheduler::Parts {
    Parts(std::vector<VmafJob> jobs_given, RunEvents events_given, ScoringRunner runner_given,
          bool gpu_metrics_together, int gpu_capacity, CancelToken cancel_given)
        : jobs(std::move(jobs_given)),
          events(std::move(events_given)),
          cancel(std::move(cancel_given)),
          scheduler(jobs, events, std::move(runner_given), gpu_metrics_together, gpu_capacity, cancel) {}

    std::vector<VmafJob> jobs;  // Mutated only before run() by calculate_saved_scores_of_other_bars().
    const RunEvents events;
    const CancelToken cancel;
    Scheduler scheduler;  // Declared last; references the fields above.
};

JobScheduler::JobScheduler(std::vector<VmafJob> jobs, RunEvents events, ScoringRunner runner, bool gpu_metrics_together,
                           int gpu_capacity, CancelToken cancel)
    : parts_(std::make_unique<Parts>(std::move(jobs), std::move(events), std::move(runner), gpu_metrics_together,
                                     gpu_capacity, std::move(cancel))) {}

JobScheduler::JobScheduler(std::vector<VmafJob> jobs, RunEvents events, TaskRunner runner, DirectTaskRunner perceptual,
                           bool gpu_metrics_together, int gpu_capacity, CancelToken cancel)
    : JobScheduler(std::move(jobs), std::move(events), combine_runners(std::move(runner), std::move(perceptual)),
                   gpu_metrics_together, gpu_capacity, std::move(cancel)) {}

JobScheduler::~JobScheduler() = default;

void JobScheduler::run() { parts_->scheduler.run(); }

void JobScheduler::cancel_job(std::size_t index) {
    CancelToken job = parts_->scheduler.job_cancels.at(index);  // Shallow copy sharing the job's cancel state.
    job.cancel();
}

const std::vector<VmafJob>& JobScheduler::jobs() const { return parts_->jobs; }

void JobScheduler::calculate_saved_scores_of_other_bars(const std::string& ffmpeg) {
    vml::calculate_saved_scores_of_other_bars(parts_->jobs, ffmpeg, parts_->cancel);
}

}  // namespace vml
