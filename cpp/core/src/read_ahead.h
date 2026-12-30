// Background ring-buffer reader that prefetches items ahead of the consumer thread,
// overlapping I/O or packet reads with decoding (raw_packets.cpp).
#pragma once

#include <condition_variable>
#include <cstddef>
#include <functional>
#include <mutex>
#include <span>
#include <thread>
#include <utility>

namespace vml::frames_parts {

template <typename T>
class ReadAhead {
public:
    // Prefetches into caller-owned `slots` (which must outlive this ReadAhead).
    // `read` populates an item (reusing its existing buffer) and returns < 0 on EOF or error to stop reading.
    ReadAhead(std::span<T> slots, std::function<int(T&)> read) : slots_(slots), read_(std::move(read)) {}
    ~ReadAhead() { join(); }
    ReadAhead(const ReadAhead&) = delete;
    ReadAhead& operator=(const ReadAhead&) = delete;

    // Blocks until the next item is ready, swaps it into `item`, and returns 0 (or the negative EOF/error
    // code once all prior items have been consumed, or `cancelled` after cancel()). Single consumer thread;
    // the first call launches the reader thread.
    int take(T& item) {
        if (!thread_.joinable()) {
            thread_ = std::thread([this] { run(); });
        }
        std::unique_lock lock(mutex_);
        changed_.wait(lock, [this] { return cancelled_ || ready_ > 0 || last_ < 0; });
        if (cancelled_) {
            return cancelled;
        }
        if (ready_ == 0) {
            return last_;
        }
        std::swap(item, slots_[first_]);
        first_ = (first_ + 1) % slots_.size();
        --ready_;
        changed_.notify_all();
        return 0;
    }

    // Signals cancellation from any thread and wakes any waiting calls without blocking on an in-flight read.
    void cancel() {
        const std::lock_guard lock(mutex_);
        cancelled_ = true;
        changed_.notify_all();
    }

    // Cancels reading and waits for the background thread to exit. Call from the consumer thread or after it finishes.
    void join() {
        cancel();
        if (thread_.joinable()) {
            thread_.join();
        }
    }

    static constexpr int cancelled = -1;

private:
    void run() {
        for (std::size_t next = 0;; next = (next + 1) % slots_.size()) {
            {
                std::unique_lock lock(mutex_);
                changed_.wait(lock, [this] { return cancelled_ || ready_ < slots_.size(); });
                if (cancelled_) {
                    return;
                }
            }
            const int result = read_(slots_[next]);  // Unlocked: take() only accesses ready slots.
            const std::lock_guard lock(mutex_);
            if (result < 0) {
                last_ = result;
            } else {
                ++ready_;
            }
            changed_.notify_all();
            if (result < 0) {
                return;
            }
        }
    }

    std::span<T> slots_;
    std::function<int(T&)> read_;
    std::mutex mutex_;
    std::condition_variable changed_;
    std::size_t first_ = 0;  // Ring head index and count of ready items.
    std::size_t ready_ = 0;
    int last_ = 0;  // Negative EOF or error code returned by `read_`.
    bool cancelled_ = false;
    std::thread thread_;
};

}  // namespace vml::frames_parts
