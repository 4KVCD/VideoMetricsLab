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
#include "vml/perceptual.h"
#include "vml/results.h"
#include "vml/run_events.h"
#include "vml/task_plan.h"
#include "vml/video.h"
#include "vml/vmaf_job.h"

namespace vml {

namespace job_parts {

namespace {

// A device's slot in the scheduler's arrays of one entry per device (Scheduler::queues_, busy_).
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
    for (const std::unique_ptr<JobRun>& run : runs_) {
        if (run->task_count() == 0) {
            if (run->begin()) {
                run->finish();  // nothing to calculate: says so
            }
            continue;
        }
        for (std::size_t task = 0; task < run->task_count(); ++task) {
            if (!run->stands_by(task)) {
                queues_[slot_of(run->pool_of(task))].emplace_back(run.get(), task);
            }
        }
    }
    // One lane for the CPU's tasks, one at a time: each already runs on
    // every core, so two at once only share them (measured: no faster). One
    // lane for the GPU's, which runs a video's tasks side by side while they
    // fit one GPU pass (drain_gpu_queue). The last lane runs on this thread.
    std::vector<Device> lanes;
    for (const Device pool : {Device::cpu, Device::gpu}) {
        if (!queues_[slot_of(pool)].empty()) {
            lanes.push_back(pool);
        }
    }
    std::vector<std::thread> threads;
    for (std::size_t lane = 0; lane + 1 < lanes.size(); ++lane) {
        // The lanes' names in the log.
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
        // A video cancelled before all of its tasks started was not finished
        // by any lane, but the tasks it did finish are still its result.
        for (const std::unique_ptr<JobRun>& run : runs_) {
            if (admission_[run->index()].started && !run->finalized() && run->has_results()) {
                run->finish();
            }
            run->report_stopped(VideoEnd::canceled);  // its facts, where nothing sent them: a video with no result
        }
        report_cancelled_once();
    } else if (lane_error_) {
        // An event's receiver failed, and the run ends with it: so do the videos it was at.
        for (const std::unique_ptr<JobRun>& run : runs_) {
            try {
                run->report_stopped(VideoEnd::failed);
            } catch (const std::exception& error) {  // a receiver again: the first error is the run's
                logger.warning(std::string("A video could not be told that the run failed: ") + error.what());
            }
        }
    }
    logger.info(std::string("Run ended") + (cancel.cancelled() ? " (cancelled)" : ""));
    if (lane_error_) {
        std::rethrow_exception(lane_error_);
    }
}

// The next task this queue may run, in list order, waiting until there is
// room for it; nothing once no task is left or runs in either queue (one that ends
// can have others made again, JobRun::take_again), the run is cancelled or a lane
// has ended with an error.
std::optional<Scheduler::Taken> Scheduler::next_task(Device pool) {
    std::unique_lock lock(mutex_);
    while (true) {
        if (cancel.cancelled() || lane_error_ || all_done()) {
            return std::nullopt;
        }
        std::optional<Taken> taken = take_next(pool);
        if (const std::vector<WaitsToSend> changed = changed_waits(); !changed.empty()) {
            // Not with mutex_ held: a video takes its own lock, and its receivers may be slow.
            lock.unlock();
            std::exception_ptr error;
            try {
                for (const WaitsToSend& video : changed) {
                    video.run->take_waits(video.waits);
                }
            } catch (...) {  // from an event's receiver, as in run_taken
                error = std::current_exception();
            }
            lock.lock();
            if (error) {
                lane_error_ = lane_error_ ? lane_error_ : error;
                room_.notify_all();
                return std::nullopt;
            }
            if (!taken) {
                continue;  // there may be room by now, and its signal has gone by
            }
        }
        if (taken) {
            return taken;
        }
        // Whatever makes room signals (a GPU pass of another run's ending
        // does not: the wait's end looks again); it also checks for a Cancel.
        room_.wait_for(lock, std::chrono::milliseconds(100));
    }
}

// Called with mutex_ held.
bool Scheduler::all_done() const {
    return running_.empty() &&
           std::all_of(queues_.begin(), queues_.end(), [](const std::deque<Picked>& queue) { return queue.empty(); });
}

// Takes the task this queue may start now off it, or nothing when there is
// no room for one. Called with mutex_ held.
std::optional<Scheduler::Taken> Scheduler::take_next(Device pool) {
    if (pool == Device::cpu && busy_[slot_of(pool)] >= 1) {
        return std::nullopt;
    }
    // The first task whose video is in progress, or that may start a new
    // one. A later video's task passes an earlier one's only when the
    // earlier video cannot start yet, so the videos in progress can always
    // finish. A heavy_cpu task waits while its video runs another (plan_tasks
    // split them so that their CPU time and memory do not add up). The GPU's
    // queue starts it beside the tasks already on the GPU when it fits their
    // pass (gpu_admits: the same video, within the pass's capacity and
    // memory); otherwise it waits for them to end, and only its own video's
    // tasks that do fit pass it.
    std::deque<Picked>& queue = queues_[slot_of(pool)];
    const JobRun* waiting = nullptr;  // the video of a task that does not fit the pass
    for (auto entry = queue.begin(); entry != queue.end(); ++entry) {
        JobRun* run = entry->first;
        const std::size_t task = entry->second;
        const bool heavy = run->heavy_cpu(task);
        Admission& admission = admission_[run->index()];
        if ((waiting != nullptr && run != waiting) || (heavy && runs_heavy(run->index())) ||
            (!admission.started && in_flight_.size() >= max_videos_in_flight)) {
            continue;
        }
        std::optional<GpuShare> share =
            pool == Device::gpu ? gpu_ledger().try_take(run->gpu_cost(task), run, pass_capacity()) : std::nullopt;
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

// As take_next decides it. Called with mutex_ held.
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
            if (running != task) {  // itself: to be made again, its lane about to be free (JobRun::take_again)
                wait.tasks.push_back(running);
            }
        } else {
            wait.by_others = true;
        }
    }
    return wait;
}

// Called with mutex_ held, after each look for a task: whatever takes or frees a place has the lanes look again.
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

// One lane: runs this queue's tasks one at a time until the queue is empty
// or the run is cancelled, and finishes each video whose last task it ran.
void Scheduler::drain_queue(Device pool) {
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
        drain_queue(Device::gpu);
        return;
    }
    struct Worker {
        explicit Worker(Taken task) : taken(std::move(task)) {}
        Taken taken;
        std::atomic<bool> done = false;
        std::thread thread;  // last: it uses the rest
    };
    std::list<Worker> workers;  // a list: each stays where its thread uses it
    while (std::optional<Taken> taken = next_task(Device::gpu)) {
        // The threads of tasks that have ended are joined as others start, so
        // that a long list leaves none waiting.
        std::erase_if(workers, [](Worker& worker) {
            if (!worker.done) {
                return false;
            }
            worker.thread.join();
            return true;
        });
        // Named in the log as the GPU's lane was: the first task "vmaf-gpu",
        // those beside it "vmaf-gpu-2" and on.
        std::string name = workers.empty() ? "vmaf-gpu" : "vmaf-gpu-" + std::to_string(workers.size() + 1);
        // Nothing may throw past here: the threads that run would end the
        // process as `workers` goes.
        Worker* worker = nullptr;
        try {
            worker = &workers.emplace_back(std::move(*taken));  // no memory for it: `taken` is as it was
            worker->thread = std::thread([this, worker, name = std::move(name)]() mutable {
                app_log::set_thread_name(std::move(name));
                run_taken(Device::gpu, std::move(worker->taken));
                worker->done = true;
            });
        } catch (const std::exception&) {
            // No thread to be had: on this one, the tasks after it waiting.
            run_taken(Device::gpu, std::move(worker != nullptr ? worker->taken : *taken));
            if (worker != nullptr) {
                workers.pop_back();
            }
            try {
                logger.warning("A GPU task ran on the GPU lane's own thread: no other could be started");
            } catch (const std::exception&) {
                // No memory for the line: the run goes on without it.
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
        // The task's thread is its share's, for a retry alone (gpu_retry_alone).
        std::optional<GpuShare::Bound> bound;
        if (taken.share) {
            bound.emplace(*taken.share);
        }
        try {
            complete = run->begin() && run->run_task(task, taken.share ? std::optional(taken.share->room_mb()) : std::nullopt);
            if (complete) {
                run->finish();
            } else {
                again = run->take_again();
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
    std::erase(running_, Picked(run, task));
    if (complete) {
        in_flight_.erase(run->index());
    }
    for (const std::size_t next : again) {
        queues_[slot_of(run->pool_of(next))].emplace_front(run, next);  // before the videos after this one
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
                                .gpu = job.gpu_answers,
                                .share_vship = job.share_vship});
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
