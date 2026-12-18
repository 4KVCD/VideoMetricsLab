// Thread communication utilities: blocking queue, reusable worker thread, and
// exception message extraction.
#pragma once

#include <chrono>
#include <condition_variable>
#include <deque>
#include <exception>
#include <functional>
#include <mutex>
#include <optional>
#include <string>
#include <thread>

#include "vml/platform/blocking_calls.h"

namespace vml {

// Thread-safe blocking FIFO queue.
template <typename T>
class Channel {
public:
    void put(T item) {
        {
            const std::lock_guard lock(mutex_);
            items_.push_back(std::move(item));
        }
        ready_.notify_one();
    }

    T get() {
        std::unique_lock lock(mutex_);
        ready_.wait(lock, [this] { return !items_.empty(); });
        T item = std::move(items_.front());
        items_.pop_front();
        return item;
    }

    // Pops the next item, or returns nullopt if `timeout` elapses.
    std::optional<T> get_for(std::chrono::milliseconds timeout) {
        std::unique_lock lock(mutex_);
        if (!ready_.wait_for(lock, timeout, [this] { return !items_.empty(); })) {
            return std::nullopt;
        }
        T item = std::move(items_.front());
        items_.pop_front();
        return item;
    }

private:
    std::mutex mutex_;
    std::condition_variable ready_;
    std::deque<T> items_;
};

// Persistent single-job worker thread for overlapping a per-frame step with the
// caller's work without spawning a thread per frame. Every run() must be paired
// with wait() before referenced objects go out of scope.
class SideThread {
public:
    SideThread() : thread_([this] { serve(); }) {}
    ~SideThread() {
        jobs_.put(nullptr);
        thread_.join();
    }
    SideThread(const SideThread&) = delete;
    SideThread& operator=(const SideThread&) = delete;

    void run(std::function<void()> job) { jobs_.put(std::move(job)); }

    // Waits for the pending job to finish and rethrows any exception it threw.
    void wait() {
        platform::blocking_call("frame step's side thread");
        if (const std::exception_ptr error = done_.get()) {
            std::rethrow_exception(error);
        }
    }

    // Waits for the pending job while suppressing its exception (used during stack unwinding).
    void wait_quietly() noexcept {
        try {
            wait();
        } catch (...) {
            // Caller's exception takes precedence.
        }
    }

    // Runs `there` on the side thread concurrently with `here` on the calling thread.
    // Rethrows `here`'s exception first if both fail, otherwise `there`'s.
    void both(const std::function<void()>& there, const std::function<void()>& here) {
        run(there);
        try {
            here();
        } catch (...) {
            wait_quietly();
            throw;
        }
        wait();
    }

private:
    void serve() {
        while (std::function<void()> job = jobs_.get()) {
            std::exception_ptr error;
            try {
                job();
            } catch (...) {
                error = std::current_exception();
            }
            done_.put(error);
        }
    }

    Channel<std::function<void()>> jobs_;
    Channel<std::exception_ptr> done_;
    std::thread thread_;  // declared last so channels are initialized before thread starts
};

// Extracts the message string from an exception_ptr.
inline std::string message_of(const std::exception_ptr& error) {
    try {
        std::rethrow_exception(error);
    } catch (const std::exception& caught) {
        return caught.what();
    } catch (...) {
        return "an unknown error";
    }
}

}  // namespace vml
