#include "vml/write_queue.h"

#include <exception>

#include "vml/platform/blocking_calls.h"

namespace vml {

WriteQueue::~WriteQueue() {
    wait_for_writes();
    if (thread_.joinable()) {
        thread_.join();  // Worker exits once the queue empties.
    }
}

void WriteQueue::submit(std::function<void()> write, Done done) {
    const std::lock_guard lock(mutex_);
    writes_.emplace_back(std::move(write), std::move(done));
    ++pending_;
    if (writing_) {
        return;  // Existing worker thread will drain this item.
    }
    try {
        if (thread_.joinable()) {
            thread_.join();
        }
        auto drain = [this] { write_all(); };
        thread_ = launch_ ? launch_(drain) : std::thread(drain);
        writing_ = true;
    } catch (...) {
        // Return captures to the caller's stack for destruction after unlocking.
        write.swap(writes_.back().first);
        done.swap(writes_.back().second);
        writes_.pop_back();
        --pending_;
        throw;
    }
}

bool WriteQueue::wait_until_idle(std::chrono::milliseconds timeout) {
    std::unique_lock lock(mutex_);
    return idle_.wait_for(lock, timeout, [this] { return pending_ == 0; });
}

void WriteQueue::wait_until_idle() {
    platform::blocking_call("file writes' wait");
    wait_for_writes();
}

void WriteQueue::wait_for_writes() {
    std::unique_lock lock(mutex_);
    idle_.wait(lock, [this] { return pending_ == 0; });
}

bool WriteQueue::idle() {
    const std::lock_guard lock(mutex_);
    return pending_ == 0;
}

void WriteQueue::write_all() {
    while (true) {
        std::pair<std::function<void()>, Done> next;
        {
            const std::lock_guard lock(mutex_);
            if (writes_.empty()) {
                writing_ = false;
                return;
            }
            next = std::move(writes_.front());
            writes_.pop_front();
        }
        auto& [write, done] = next;
        std::string failure;
        try {
            write();
        } catch (const std::exception& error) {
            failure = *error.what() != 0 ? error.what() : "an unknown error";
        } catch (...) {
            failure = "an unknown error";
        }
        if (done) {
            done(failure);
        }
        const std::lock_guard lock(mutex_);
        if (--pending_ == 0) {
            idle_.notify_all();
        }
    }
}

}  // namespace vml
