// Sole mutator of a video's VideoState (vml/video_state.h). JobRun translates task-level
// events (claimed, pass started, frame counts, restarts, CPU fallback, completion) into
// pass-level state here. Holds no scores, clocks, or locks; callers hold the run mutex.
// Private to vml_core.
#pragma once

#include <cstddef>
#include <functional>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "vml/device.h"
#include "vml/hardware_decoding.h"
#include "vml/run_status.h"
#include "vml/video_state.h"

namespace vml::job_parts {

// A planned pass before execution starts.
struct PlannedPass {
    Device queue = Device::cpu;
    std::vector<std::pair<std::string, Device>> metrics;  // (metric key, target device)
};

// What blocks a queued task (from Scheduler::wait_of): active tasks of the same video
// and/or work from other videos/runs. If both are empty, the task is about to start.
struct TaskWait {
    std::vector<std::size_t> tasks;
    bool by_others = false;
    bool operator==(const TaskWait&) const = default;
};

// Cumulative progress report across all passes of a task.
struct TaskCount {
    long long done = 0;
    long long total = 0;  // 0 if unknown
};

// Final outcome of one metric when its task finishes.
struct MetricEnd {
    MetricPhase phase = MetricPhase::done;  // done, failed, or canceled
    std::string failure;
};

class StateWriter {
public:
    // `tasks`: planned passes per task, in execution order.
    explicit StateWriter(const std::vector<std::vector<PlannedPass>>& tasks);

    const VideoState& state() const { return state_; }
    // Subset of `keys` in `task` currently assigned to the GPU.
    std::vector<std::string> on_gpu(std::size_t task, const std::vector<std::string>& keys) const;

    // Updates wait reasons per task (nullopt if not waiting). Returns true if anything changed.
    bool waits(const std::vector<std::optional<TaskWait>>& tasks);
    // Marks `task` claimed by a worker lane and starts its first pass.
    void takes(std::size_t task);
    // Starts a pass for `keys`, the first of `passes_left` equal-length passes.
    // Set `counts_anew` when frame counts reset to 0 instead of continuing from the prior pass.
    void begins_pass(std::size_t task, const std::vector<std::string>& keys, int passes_left, bool counts_anew = false);
    // Moves `keys` to sequential CPU passes starting from frame 0, beginning with the first.
    void goes_on_on_cpu(std::size_t task, const std::vector<std::string>& keys);
    // Updates task frame progress; returns true if the count regressed without a restart notice.
    bool counts(std::size_t task, const TaskCount& counted);
    // Updates progress for passes containing only a subset of `keys` (parallel sub-runs).
    // Returns true if any pass matched.
    bool counts_part(std::size_t task, const std::vector<std::string>& keys, const TaskCount& counted);
    // Applies a scorer status update (activity, wait state, restart reason, fallback note).
    void says(std::size_t task, const RunStatus& status);
    // Records which of `keys` run on GPU (`on_gpu`) vs CPU.
    void places(std::size_t task, const std::vector<std::string>& keys, const std::vector<std::string>& on_gpu);
    void decodes(std::size_t task, const std::optional<HardwareDecoding>& decoding);
    // Marks `keys` done while the task continues running other metrics.
    void made(std::size_t task, const std::vector<std::string>& keys);
    // Gives `task`'s active passes the FPS of their saved timing (PassTiming::fps); told just before they end.
    void timed(std::size_t task, double fps);
    // Finalizes `task`, setting each metric's outcome via `came_out`.
    void ends(std::size_t task, const std::function<MetricEnd(const std::string& key)>& came_out);
    // Transfers `keys` permanently to a new pass in task `other` (which had none) due to `why`.
    void leaves_to(std::size_t task, std::size_t other, const std::vector<std::string>& keys, Restart why);
    // Resets `task` from its original plan due to `why`, either running immediately or re-queued.
    void starts_afresh(std::size_t task, Restart why, bool in_queue);

    void does(VideoStep step);
    void ends_video(VideoEnd end);

private:
    struct Task {
        std::vector<PlannedPass> plan;
        std::vector<int> passes{};  // Pass IDs in execution order.
        std::vector<int> now{};     // Active pass IDs (multiple if part of a pass restarted separately).
        bool named = false;         // True once the scorer explicitly named a pass via begins_pass.
        bool alone = false;         // True while waiting for other GPU passes to finish (Activity::waiting).
        long long before = 0;       // Cumulative task frame count when the current pass began.
        long long reached = 0;      // Latest cumulative task frame count.
        int passes_left = 1;
        std::optional<TaskWait> wait{};
    };

    PassState& pass(int id);
    std::vector<int> add_passes(const std::vector<PlannedPass>& plan);
    void remove_pass(Task& task, int id);
    // Finds a pass in `task` whose metrics (or remaining metrics) match `keys`, or splits them into a new one.
    int pass_for(Task& task, const std::vector<std::string>& keys);
    // Moves `keys` out of `task`'s passes into a new pass appended to `to` (which may equal `task`).
    int hand_over(Task& task, Task& to, const std::vector<std::string>& keys);
    // Moves pass `id` ahead of all other unfinished passes in `task`.
    void comes_next(Task& task, int id);
    // Ends or re-queues all active passes in `task` except those in `but`.
    void leave(Task& task, const std::vector<int>& but);
    // Resumes queued active passes once the scorer emits progress or non-waiting status.
    void goes_on(Task& task);
    // Restarts `about` in place, or splits them out when sibling metrics continue.
    // When `waits` is true, splits even if the pass has not yet counted frames.
    void starts_over(Task& task, Restart why, const std::vector<std::string>& about,
                     const std::vector<std::string>& to_cpu, bool waits);
    PassWait wait_of(std::size_t task);
    // Recomputes pass wait dependencies and bumps state_.version after every mutation.
    void changed();

    VideoState state_;
    std::vector<Task> tasks_;
    int last_id_ = 0;
    int begun_ = 0;  // Monotonic pass start order counter.
};

}  // namespace vml::job_parts
