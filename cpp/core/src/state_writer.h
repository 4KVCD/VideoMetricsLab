// The only writer of a video's state (vml/video_state.h). Its run tells it what its tasks say (JobRun's reports), in the
// tasks' terms: a task is taken, its scorer begins a pass, counts frames, starts over, hands metrics to the CPU, ends.
// What that means for the passes is worked out here. It holds no scores, knows no clock and locks nothing: called with
// the run's lock held. Private to vml_core.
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

// A pass as planned, with nothing of it done.
struct PlannedPass {
    Device queue = Device::cpu;
    std::vector<std::pair<std::string, Device>> metrics;  // each with its place
};

// What keeps a task in its queue (Scheduler::wait_of): the video's own tasks under way that hold its place, and
// whether another video's or run's do. With neither it starts in a moment.
struct TaskWait {
    std::vector<std::size_t> tasks;
    bool by_others = false;
    bool operator==(const TaskWait&) const = default;
};

// A task's progress report, as its scorer counts: over all its passes.
struct TaskCount {
    long long done = 0;
    long long total = 0;  // 0: not known
    double fps = 0.0;
};

// How a metric of a task that has ended came out.
struct MetricEnd {
    MetricPhase phase = MetricPhase::done;  // done, failed or canceled
    std::string failure;
};

class StateWriter {
public:
    // `tasks`: each task's passes, in the order they run.
    explicit StateWriter(const std::vector<std::vector<PlannedPass>>& tasks);

    const VideoState& state() const { return state_; }
    // Those of the task's metrics `keys` that the GPU calculates.
    std::vector<std::string> on_gpu(std::size_t task, const std::vector<std::string>& keys) const;

    // What each task waits for; nothing for one that does not. Whether that is another than before.
    bool waits(const std::vector<std::optional<TaskWait>>& tasks);
    // A lane has taken the task: its first pass starts.
    void takes(std::size_t task);
    // The scorer begins a pass of `keys`, the first of `passes_left` as long as it: one it had planned, one again, or
    // one those metrics leave theirs for.
    // `counts_anew`: it is the first of a run of passes, whose frames are counted from 0, not on from the last's.
    void begins_pass(std::size_t task, const std::vector<std::string>& keys, int passes_left, bool counts_anew = false);
    // From here on the CPU calculates `keys`, a pass each, counted from 0. The first starts.
    void goes_on_on_cpu(std::size_t task, const std::vector<std::string>& keys);
    // Whether the scorer began again without a word of why.
    bool counts(std::size_t task, const TaskCount& counted);
    // The same of `keys` alone, which the scorer makes beside others: of the passes that hold nothing else. Whether
    // there is one.
    bool counts_part(std::size_t task, const std::vector<std::string>& keys, const TaskCount& counted);
    // What the scorer says it does, and why metrics start over.
    void says(std::size_t task, const RunStatus& status);
    // Of `keys`, the scorer calculates `on_gpu` on the GPU and the others on the CPU.
    void places(std::size_t task, const std::vector<std::string>& keys, const std::vector<std::string>& on_gpu);
    void decodes(std::size_t task, const std::optional<HardwareDecoding>& decoding);
    // `keys` have their scores, while the task goes on.
    void made(std::size_t task, const std::vector<std::string>& keys);
    // The task has ended, each of its metrics as `came_out` says.
    void ends(std::size_t task, const std::function<MetricEnd(const std::string& key)>& came_out);
    // `keys` leave the task for good: a pass of their own in task `other`, which had none, calculates them, for `why`.
    void leaves_to(std::size_t task, std::size_t other, const std::vector<std::string>& keys, Restart why);
    // All of the task is calculated again, from its start, for `why`: at once, or in a queue again.
    void starts_afresh(std::size_t task, Restart why, bool in_queue);

    void does(VideoStep step);
    void ends_video(VideoEnd end);

private:
    struct Task {
        std::vector<PlannedPass> plan;
        std::vector<int> passes{};  // their ids, in the order they run
        std::vector<int> now{};     // those under way: several where a part of one started over beside the rest
        bool named = false;         // whether the scorer has begun that pass by name (begins_pass)
        bool alone = false;         // it waits for the GPU's other passes to end (Activity::waiting)
        long long before = 0;       // its count as the pass under way began, from which the pass's own is counted
        long long reached = 0;      // its count now
        int passes_left = 1;
        std::optional<TaskWait> wait{};
    };

    PassState& pass(int id);
    std::vector<int> add_passes(const std::vector<PlannedPass>& plan);
    void remove_pass(Task& task, int id);
    // The task's pass that has exactly `keys`, or exactly them left; else a new one they are handed over to.
    int pass_for(Task& task, const std::vector<std::string>& keys);
    // `keys` leave their passes of the task for a new one of task `to` (the same, or another), after its others.
    int hand_over(Task& task, Task& to, const std::vector<std::string>& keys);
    // The pass's turn comes before the task's others that have not ended.
    void comes_next(Task& task, int id);
    // The passes under way, but for `but`, are so no more.
    void leave(Task& task, const std::vector<int>& but);
    // What was held until the GPU is free runs again: its scorer has said something else, or counts.
    void goes_on(Task& task);
    // `about` start over: in the passes they are in, or beside the rest of a pass that goes on without them.
    // `waits`: they do not run yet, so that they leave even a pass that has not counted.
    void starts_over(Task& task, Restart why, const std::vector<std::string>& about,
                     const std::vector<std::string>& to_cpu, bool waits);
    PassWait wait_of(std::size_t task);
    // Each change ends here: what each queued pass waits for, and the version.
    void changed();

    VideoState state_;
    std::vector<Task> tasks_;
    int last_id_ = 0;
    int begun_ = 0;  // passes
};

}  // namespace vml::job_parts
