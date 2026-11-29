// The process's file writes (saved scores, a saved run, exports), run one at
// a time on a thread of their own, in the order they were asked for: a
// feature-length video's scores take seconds to write, and the window and
// the command line go on meanwhile. One per process (Session::writes), so
// that two writes of the same comparison folder never run at once: two
// replacing its context.json together can fail on Windows, losing a score.
// The window's FileWrites (app/file_writes.h) brings their ends to its
// thread.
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
    // Called on the queue's thread once its write has run, with why it
    // failed (empty: written). It must not throw.
    using Done = std::function<void(const std::string& error)>;

    WriteQueue() = default;
    WriteQueue(const WriteQueue&) = delete;
    WriteQueue& operator=(const WriteQueue&) = delete;
    // Waits for the writes left: one cut short would lose a result.
    ~WriteQueue();

    // Queues `write`, to run after those already queued, then `done`. Any
    // thread. The write runs on another thread, so it must own what it
    // writes (copies, not references to what its caller changes).
    void submit(std::function<void()> write, Done done = {});

    // Waits until every write queued has run and had its `done` called, for
    // at most `timeout`; whether they all have.
    bool wait_until_idle(std::chrono::milliseconds timeout);
    // The same, for as long as they take.
    void wait_until_idle();
    // Whether every write queued has run and had its `done` called.
    bool idle();

private:
    void write_all();
    // wait_until_idle() without telling it as a blocking call: the
    // destructor's, at the end on purpose.
    void wait_for_writes();

    std::mutex mutex_;
    std::condition_variable idle_;
    std::deque<std::pair<std::function<void()>, Done>> writes_;
    int pending_ = 0;       // queued, not yet run
    bool writing_ = false;  // a thread is taking writes off the queue
    std::thread thread_;
};

}  // namespace vml
