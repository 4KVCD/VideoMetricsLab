// Priority thread pool for I/O-bound subprocess work (ffprobe/FFmpeg) shared by
// VideoReader and Session::work(). `now` tasks always preempt `later` tasks so
// background scans never starve interactive probes or frame steps.
#pragma once

#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

namespace vml {

class TaskPool {
public:
    enum class When {
        first,  // Front of the `now` queue (e.g., finalizing a cancelled batch).
        now,
        later,
    };

    // Spawns up to `threads` workers lazily. At most `most_later` threads run
    // `later` tasks concurrently, reserving the rest for urgent `now` work.
    using Launch = std::thread (*)(std::function<void()>);
    explicit TaskPool(std::size_t threads, std::size_t most_later = SIZE_MAX, Launch launch = nullptr);
    TaskPool(const TaskPool&) = delete;
    TaskPool& operator=(const TaskPool&) = delete;
    // Drains all queued tasks before joining workers.
    ~TaskPool();

    // Enqueues `task`. Thread-safe (including from pool workers). Exceptions
    // thrown by `task` are logged and swallowed.
    void submit(std::function<void()> task, When when);

private:
    void work();
    // Number of queued tasks eligible to start immediately. Caller holds mutex_.
    std::size_t startable() const;

    Launch launch_;
    const std::size_t most_threads_;
    const std::size_t most_later_;
    std::size_t later_running_ = 0;
    std::mutex mutex_;
    std::condition_variable wake_;
    std::deque<std::function<void()>> now_;
    std::deque<std::function<void()>> later_;
    std::size_t waiting_ = 0;  // Idle worker threads waiting on wake_.
    bool ending_ = false;
    std::vector<std::thread> threads_;
};

}  // namespace vml
