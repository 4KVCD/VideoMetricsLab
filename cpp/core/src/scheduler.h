// A run's two queues and the lanes that work through them (job_runner.cpp). Private
// to vml_core.
#pragma once

#include <array>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <deque>
#include <exception>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "job_run.h"
#include "vml/cancel.h"
#include "vml/device.h"
#include "vml/gpu_share.h"
#include "vml/run_events.h"
#include "vml/vmaf_job.h"

namespace vml::job_parts {

// `count` children of `cancel`, one for each job.
inline std::vector<CancelToken> job_tokens(const CancelToken& cancel, std::size_t count) {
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

    // What the tasks of one video wait for, to be sent to it.
    struct WaitsToSend {
        JobRun* run;
        TaskWaits waits;
    };

    std::optional<Taken> next_task(Device pool);
    std::optional<Taken> take_next(Device pool);
    // Whether no task waits in a queue or runs.
    bool all_done() const;
    // What keeps task `task` of `run`, still in its queue, from starting now.
    TaskWait wait_of(const JobRun& run, std::size_t task) const;
    // What the tasks of the videos in progress wait for, of those where it has changed since it was last asked.
    std::vector<WaitsToSend> changed_waits();
    // Whether video `index` runs a heavy_cpu task (MetricTask): it runs one at a time, in either queue.
    bool runs_heavy(std::size_t index) const;
    void drain_queue(Device pool);
    void drain_gpu_queue();
    // Runs a task a lane has taken, then frees its place. False when an
    // event's receiver failed (lane_error_): the lane stops.
    bool run_taken(Device pool, Taken taken);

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
    std::vector<Picked> running_;  // the tasks lanes have taken, until they end
    // The GPU has no room for this run's next task though none of its own is on it: another run's passes are.
    bool gpu_held_elsewhere_ = false;
    std::set<std::size_t> in_flight_;
    // Each video's admission, by its index (run() makes them before any lane starts): whether a lane has taken
    // any of its tasks, which puts it in progress, which of them, and what it was last told the others wait for.
    struct Admission {
        bool started = false;
        std::vector<bool> taken;
        std::vector<std::optional<TaskWait>> waits;
    };
    std::vector<Admission> admission_;
    // Counts the changed_waits: two lanes may send theirs in the other order.
    unsigned long long waits_asked_ = 0;
    // What ended a lane, to be thrown by run(). The other lanes then start
    // no more tasks: the videos that lane left unfinished would hold their
    // places in progress for good.
    std::exception_ptr lane_error_;
};

}  // namespace vml::job_parts
