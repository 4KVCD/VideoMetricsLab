// Runs a frame that passes through several stages, side by side on a pool's threads, without a common barrier.
//
// Every stage goes through the same steps, 0 to steps - 1, in order, and a step of a stage is a number of tasks that do
// not depend on each other. Before it starts a step, a stage waits until some other stages have finished the step before.
// So while one stage waits for its last task, the threads work on the other stages' next steps.
#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <functional>
#include <mutex>
#include <optional>
#include <vector>

#include "row_pool.h"

namespace vml {

class StageRun {
public:
    struct Stage {
        std::vector<std::size_t> tasks;  // of each step; 0 to kMostTasks
        std::vector<std::size_t> waits;  // the stages that must have finished the step before
    };
    static constexpr std::size_t kMostTasks = 64;
    using Task = std::function<void(std::size_t stage, std::size_t step, std::size_t task)>;

    // All stages have the same number of steps.
    explicit StageRun(const std::vector<Stage>& stages);

    // Calls `task` for every task of every stage and step, and returns when all are done. A task goes to the thread that
    // did it in the step before if that one is free: what it left in that core's cache is there for the next step.
    // The first exception a task throws ends the run and is thrown here.
    void run(RowPool& pool, const Task& task);

private:
    struct Progress {
        // Written under the lock, before `unclaimed`.
        std::size_t done = 0;  // steps finished
        bool open = false;     // step `done` has started
        // The open step, on the cache line of the threads that work on it.
        std::atomic<std::size_t> step{0};
        std::atomic<std::uint64_t> unclaimed{0};  // a bit for each task
        std::atomic<std::uint32_t> unfinished{0};
        std::byte next_line[64];
    };
    struct Claim {
        std::size_t stage, step, task;
    };

    void run_on_one_thread(const Task& task) const;
    void work(std::size_t thread, std::size_t threads, const Task& task);
    // The task just done again, in its next step, if that has started. Its rows are still in this core's cache.
    std::optional<Claim> claim_again(const Claim& last);
    // `homes`: which tasks prefer the calling thread (home_tasks), for stage 0, 1, 2 and so on, over and over.
    std::optional<Claim> claim_task(const std::vector<std::uint64_t>& homes);
    void finish_step(std::size_t stage);
    // Starts all steps that may start, or ends the run after the last one. Whether there is news for the threads.
    // Under the lock.
    bool open_steps();
    bool may_open(std::size_t stage) const;
    void announce();                       // something changed: wakes the threads that wait for it
    void wait_past(std::uint32_t change);  // until something changed after `change`

    const std::vector<Stage> stages_;
    const std::size_t steps_;
    std::vector<Progress> progress_;
    std::mutex lock_;
    std::size_t unfinished_stages_ = 0;  // under the lock
    std::atomic<bool> over_{false};      // all done, or failed
    std::exception_ptr failure_;         // under the lock
    std::atomic<std::uint32_t> change_{0};
    std::atomic<std::uint32_t> sleepers_{0};
};

}  // namespace vml
