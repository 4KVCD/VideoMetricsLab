// Reads items on a thread of its own, a few ahead of the one that uses them: a decoder that is busy for as long as a
// packet takes to decode need not wait for the next one to be read as well (raw_packets.cpp).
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
    // Reads into `slots`, which the caller owns and frees once this is gone: as many items as there are slots are read
    // ahead. `read` fills an item, whose old content it may reuse, and returns a negative number at the end or on an
    // error, after which nothing more is read.
    ReadAhead(std::span<T> slots, std::function<int(T&)> read) : slots_(slots), read_(std::move(read)) {}
    ~ReadAhead() { join(); }
    ReadAhead(const ReadAhead&) = delete;
    ReadAhead& operator=(const ReadAhead&) = delete;

    // Swaps the next item, waited for, into `item` and returns what reading it returned. The end or the error comes
    // after every item read before it, and again on each later call; it also comes, as `cancelled`, after cancel().
    // Called by one thread; the first call starts the reading.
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

    // Ends every wait here, now and later. Any thread; does not wait for a read under way.
    void cancel() {
        const std::lock_guard lock(mutex_);
        cancelled_ = true;
        changed_.notify_all();
    }

    // Cancels, and waits for the read under way. By the thread that called take(), or once it has ended.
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
            const int result = read_(slots_[next]);  // Unlocked: take() leaves a slot that is not ready alone.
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
    std::size_t first_ = 0;  // The next item to take, and how many are ready from it on.
    std::size_t ready_ = 0;
    int last_ = 0;  // The end's or the error's negative number, once read.
    bool cancelled_ = false;
    std::thread thread_;
};

}  // namespace vml::frames_parts
