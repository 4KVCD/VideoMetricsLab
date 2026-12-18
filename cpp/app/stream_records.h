// Background worker that computes coded-stream fingerprints (record_streams) after scores
// are saved so remuxed videos keep their cached scores (when Settings::recognise_test_remuxes
// is enabled). Runs sequentially off FileWrites so slow network-share reads never block
// saves, exports, or shutdown, and pauses during active scoring runs to avoid disk contention.
#pragma once

#include <deque>
#include <filesystem>
#include <functional>
#include <mutex>
#include <thread>
#include <utility>

#include "vml/cancel.h"

namespace vml::app {

class StreamRecords {
public:
    StreamRecords() = default;
    // Stops recording and joins the worker thread.
    ~StreamRecords();
    StreamRecords(const StreamRecords&) = delete;
    StreamRecords& operator=(const StreamRecords&) = delete;

    // Registers callbacks invoked on the worker thread when a file starts reading and when idle.
    void set_reporting(std::function<void(const std::filesystem::path&)> started, std::function<void()> idle);

    // Enqueues `test` (saved under cache folder `base`). Thread-safe; ignored after stop().
    void add(std::filesystem::path base, std::filesystem::path test);

    // Pauses during an active run (cancels the in-progress read and retries it on resume()).
    void pause();
    void resume();

    // Cancels the in-progress read, clears the queue, and rejects further additions (for shutdown).
    void stop();

private:
    void start_locked();
    void record_all();

    std::mutex mutex_;
    std::deque<std::pair<std::filesystem::path, std::filesystem::path>> queue_;
    bool recording_ = false;  // True while the worker thread is actively draining queue_
    bool paused_ = false;
    bool stopped_ = false;
    CancelToken current_;  // Cancels the currently running record_streams() call
    std::function<void(const std::filesystem::path&)> started_;
    std::function<void()> idle_;
    std::thread thread_;
};

}  // namespace vml::app
