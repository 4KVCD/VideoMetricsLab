// Serialized FIFO background writer (Session::writes) for cache saves, run
// files, and exports. Running writes on a single dedicated thread prevents
// concurrent `context.json` replacements on Windows and keeps the UI responsive.
// The GUI wraps this with FileWrites (app/file_writes.h) to marshal callbacks.
#pragma once

#include <chrono>
#include <condition_variable>
#include <deque>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
#include <utility>

namespace vml {

class WriteQueue {
public:
    // Invoked on the writer thread after each write finishes (`error` is empty
    // on success). Must not throw.
    using Done = std::function<void(const std::string& error)>;

    using Launch = std::thread (*)(std::function<void()>);
    WriteQueue() = default;
    explicit WriteQueue(Launch launch) : launch_(launch) {}
    WriteQueue(const WriteQueue&) = delete;
    WriteQueue& operator=(const WriteQueue&) = delete;
    // Drains all pending writes so no results are lost on shutdown.
    ~WriteQueue();

    // Enqueues `write` (and optional `done` callback) in FIFO order. Thread-safe.
    // `write` executes on the worker thread and must own its data.
    void submit(std::function<void()> write, Done done = {});

    // Blocks until all queued writes and callbacks finish (or `timeout` expires).
    bool wait_until_idle(std::chrono::milliseconds timeout);
    void wait_until_idle();
    bool idle();

private:
    void write_all();
    // Internal drain used by ~WriteQueue() without logging a blocking-call warning.
    void wait_for_writes();

    std::mutex mutex_;
    std::condition_variable idle_;
    std::deque<std::pair<std::function<void()>, Done>> writes_;
    int pending_ = 0;       // Queued writes not yet started.
    bool writing_ = false;  // Worker thread is active.
    Launch launch_ = nullptr;
    std::thread thread_;
};

}  // namespace vml
