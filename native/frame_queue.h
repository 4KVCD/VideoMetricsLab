// Thread-safe decoded-frame queue shared across all native decoder libraries (`gpu_frames.h`).
// Each library's `Decoder` derives from `FrameQueue` and synchronizes its slot pool under the same `mutex`.

#pragma once

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <mutex>
#include <string>

#include "gpu_frames.h"

// One decoded frame queued for `nvf_pop`.
struct Ready {
    int slot;
    long long pts;
};

// Typed failure reason for the app (`kind`) paired with a human-readable message (`text`).
struct Failure {
    FailureKind kind;
    std::string text;
};

// Builds a `FAILURE_SIZE_CHANGES` failure for a frame whose dimensions differ from `p`.
inline Failure wrong_size(int width, int height, const Params &p) {
    return {FAILURE_SIZE_CHANGES, "a picture is " + std::to_string(width) + "x" + std::to_string(height) + ", not " +
                                      std::to_string(p.width) + "x" + std::to_string(p.height)};
}

struct FrameQueue {
    std::mutex mutex;
    std::condition_variable changed;
    std::deque<Ready> ready;  // Decoded frames in display order.
    bool waiting = false;     // True while the consumer is blocked in `nvf_pop` with no ready frame.
    long long taken = 0;      // Total frames popped by the consumer.
    bool ended = false, aborted = false, failed = false;
    std::string error;  // First recorded error message (returned by `nvf_error`).
    FailureKind failure_kind = FAILURE_OTHER;  // Classification of the first error (`nvf_failure_kind`).

    // Records a failure (keeping the first error if already failed) and wakes all waiters.
    void fail(const Failure &failure) {
        std::lock_guard<std::mutex> guard(mutex);
        if (!failed) {
            error = failure.text;
            failure_kind = failure.kind;
        }
        failed = true;
        changed.notify_all();
    }
    void fail(const std::string &text) { fail(Failure{FAILURE_OTHER, text}); }

    // Return the cause in the same critical section as the stop check.
    int status() {
        std::lock_guard<std::mutex> guard(mutex);
        return status_locked();
    }

    bool stopped() { return status() != 0; }

    // Backend-specific draining is complete. Queued pictures still precede EOF.
    int finish() {
        std::lock_guard<std::mutex> guard(mutex);
        ended = true;
        changed.notify_all();
        return status_locked();
    }

    // Implements `nvf_pop`: pops the next ready frame (`NVF_FRAME`), or returns status; negative `timeout_ms` waits indefinitely.
    int pop(int timeout_ms, int *slot, long long *pts) {
        std::unique_lock<std::mutex> guard(mutex);
        auto settled = [this] { return !ready.empty() || ended || aborted || failed; };
        bool in_time = true;
        waiting = !settled();
        if (timeout_ms < 0)
            changed.wait(guard, settled);
        else
            in_time = changed.wait_for(guard, std::chrono::milliseconds(timeout_ms), settled);
        waiting = false;
        if (!in_time) return NVF_TIMEOUT;
        if (const int reason = status_locked()) return reason;
        if (ready.empty()) return NVF_END;
        *slot = ready.front().slot;
        *pts = ready.front().pts;
        ready.pop_front();
        taken++;
        return NVF_FRAME;
    }

    // Implements `nvf_abort`: marks decoding aborted and wakes all waiters.
    void abort() {
        std::lock_guard<std::mutex> guard(mutex);
        aborted = true;
        changed.notify_all();
    }

    // Implements `nvf_error`: copies the error message into `out` and returns its full length.
    int error_text(char *out, int size) {
        std::lock_guard<std::mutex> guard(mutex);
        copy_text(out, size, error);
        return static_cast<int>(error.size());
    }

    // Implements `nvf_failure_kind`.
    int kind() {
        std::lock_guard<std::mutex> guard(mutex);
        return failure_kind;
    }

private:
    int status_locked() const { return aborted ? NVF_ABORTED : failed ? NVF_ERROR : 0; }
};

// Watchdog for stalled GPU decoders: fails the queue after 10 s of cumulative time spent waiting
// with the consumer blocked in `nvf_pop` and no frames delivered (consumer processing time is not counted).
class StuckWatch {
public:
    explicit StuckWatch(FrameQueue &queue) : queue_(queue) {}

    bool gave_up() {
        const Clock::time_point now = Clock::now();
        {
            std::lock_guard<std::mutex> guard(queue_.mutex);
            if (queue_.taken != taken_)
                waited_ = {};
            else if (queue_.waiting)
                waited_ += std::min<Clock::duration>(now - last_, kLongestLook);
            taken_ = queue_.taken;
        }
        last_ = now;
        if (waited_ < kPatience) return false;
        queue_.fail("the GPU's decoder is stuck: no picture came from it for 10 seconds");
        return true;
    }

private:
    using Clock = std::chrono::steady_clock;
    static constexpr std::chrono::seconds kPatience{10};
    // Cap each poll interval so system sleep does not trigger a false stall timeout.
    static constexpr std::chrono::milliseconds kLongestLook{100};

    FrameQueue &queue_;
    long long taken_ = -1;
    Clock::duration waited_{};
    Clock::time_point last_ = Clock::now();
};
