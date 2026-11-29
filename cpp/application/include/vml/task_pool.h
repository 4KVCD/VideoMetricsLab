// A few threads for work that mostly waits on other programs (ffprobe,
// FFmpeg): the process's video reads (video_reader.h) and the window's other
// requests (session.h's work). Tasks queued `now` are always taken before
// those queued `later`, whoever queued them, so that one batch's rate samples
// never hold up another's reads.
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
        first,  // before every task queued, now or later (ending a cancelled batch)
        now,
        later,
    };

    // Up to `threads` threads, started as tasks come and kept until the pool
    // goes. Of them, at most `most_later` run tasks queued `later` at once:
    // with fewer than `threads`, a task queued `now` finds a thread free
    // however many later ones (long reads) are queued.
    explicit TaskPool(std::size_t threads, std::size_t most_later = SIZE_MAX);
    TaskPool(const TaskPool&) = delete;
    TaskPool& operator=(const TaskPool&) = delete;
    // Runs every task still queued (and those they queue), then ends the
    // threads: something may be waiting for one.
    ~TaskPool();

    // Queues `task`. Any thread, a task of the pool's too. A task that throws
    // is logged and stops nothing.
    void submit(std::function<void()> task, When when);

private:
    void work();
    // The queued tasks a thread may take now: every `now` one, and the
    // `later` ones up to most_later_ running. Under mutex_.
    std::size_t startable() const;

    const std::size_t most_threads_;
    const std::size_t most_later_;
    std::size_t later_running_ = 0;
    std::mutex mutex_;
    std::condition_variable wake_;
    std::deque<std::function<void()>> now_;
    std::deque<std::function<void()>> later_;
    std::size_t waiting_ = 0;  // threads waiting for a task
    bool ending_ = false;
    std::vector<std::thread> threads_;
};

}  // namespace vml
