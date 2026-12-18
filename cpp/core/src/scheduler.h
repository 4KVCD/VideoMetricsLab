// CPU and GPU task queues and worker lanes for JobScheduler (job_runner.cpp).
// Private to vml_core.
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

// Creates `count` child CancelTokens linked to `cancel`, one per job.
inline std::vector<CancelToken> job_tokens(const CancelToken& cancel, std::size_t count) {
    std::vector<CancelToken> tokens;
    tokens.reserve(count);
    for (std::size_t index = 0; index < count; ++index) {
        tokens.push_back(cancel.child());
    }
    return tokens;
}

// Dispatches video comparison tasks across CPU and GPU worker lanes.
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

    // Fires events.cancelled at most once when the overall run is cancelled.
    void report_cancelled_once() {
        if (!cancellation_reported_.exchange(true) && events.cancelled) {
            events.cancelled();
        }
    }

    const RunEvents& events;
    const TaskRunner& runner;
    const PerceptualRunner& perceptual_runner;
    const bool gpu_metrics_together;
    const int gpu_capacity;  // concurrent GPU pass capacity (gpu_run_capacity)
    const CancelToken& cancel;
    // Per-job child tokens created upfront so individual jobs can be cancelled anytime.
    const std::vector<CancelToken> job_cancels;

private:
    using Picked = std::pair<JobRun*, std::size_t>;  // (video job, task index)
    // Task dequeued by a lane, along with its GPU-pass share slot if on the GPU queue.
    struct Taken {
        JobRun* run;
        std::size_t task;
        std::optional<GpuShare> share;
    };

    // Updated wait reasons to emit for one video.
    struct WaitsToSend {
        JobRun* run;
        TaskWaits waits;
    };

    std::optional<Taken> next_task(Device pool);
    std::optional<Taken> take_next(Device pool);
    // True when both queues are empty and no tasks are running.
    bool all_done() const;
    // Returns why queued `task` of `run` cannot start yet.
    TaskWait wait_of(const JobRun& run, std::size_t task) const;
    // Collects wait-reason updates for in-progress videos whose wait state changed.
    std::vector<WaitsToSend> changed_waits();
    // True if video `index` currently has a heavy_cpu task running on either queue.
    bool runs_heavy(std::size_t index) const;
    void drain_queue(Device pool);
    void drain_gpu_queue();
    // Executes `taken` and releases its slot; returns false if a callback threw (lane_error_).
    bool run_taken(Device pool, Taken taken);

    const std::vector<VmafJob>& jobs_;
    std::vector<std::unique_ptr<JobRun>> runs_;
    std::atomic<bool> cancellation_reported_{false};
    // True when scoring in-process without child isolation (e.g. unit tests): libvmaf/Vship
    // state is not reentrant, so the GPU queue runs strictly one task at a time.
    bool gpu_serial_ = true;
    // Effective GPU pass capacity (1 when gpu_serial_, otherwise gpu_capacity).
    int pass_capacity() const { return gpu_serial_ ? gpu_pass_alone : gpu_capacity; }
    // Human-readable GPU concurrency summary for the run's startup log.
    std::string gpu_sharing_text() const {
        if (pass_capacity() == gpu_pass_alone) {
            return gpu_serial_ ? "one task at a time" : "one task at a time (integrated GPU)";
        }
        return "its tasks side by side while they fit one GPU pass (capacity " + std::to_string(gpu_capacity) + ")";
    }
    // Protects scheduling state below; `room_` notifies lanes when capacity frees up.
    std::mutex mutex_;
    std::condition_variable room_;
    std::array<std::deque<Picked>, 2> queues_;
    std::array<int, 2> busy_{0, 0};
    std::vector<Picked> running_;  // currently executing tasks across all lanes
    // True when no local GPU task is running but another process/run holds GPU capacity.
    bool gpu_held_elsewhere_ = false;
    std::set<std::size_t> in_flight_;
    // Per-video admission tracking: whether started, which tasks were taken, and last-sent waits.
    struct Admission {
        bool started = false;
        std::vector<bool> taken;
        std::vector<std::optional<TaskWait>> waits;
    };
    std::vector<Admission> admission_;
    // Monotonic sequence number for wait-update events (ordered across lanes).
    unsigned long long waits_asked_ = 0;
    // First unhandled callback exception from any lane; halts further dispatches and rethrows in run().
    std::exception_ptr lane_error_;
};

}  // namespace vml::job_parts
