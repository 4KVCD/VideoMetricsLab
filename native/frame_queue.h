// What every frame decoder library (gpu_frames.h) shares between its feeding
// thread and the app's: the pictures decoded and waiting for nvf_pop, and how
// decoding stands. Each library's Decoder derives from FrameQueue and keeps
// its own state under the same `mutex` (its free slots, its pictures).

#pragma once

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <mutex>
#include <string>

#include "gpu_frames.h"

// A decoded picture waiting for nvf_pop: its slot and time stamp.
struct Ready {
    int slot;
    long long pts;
};

struct FrameQueue {
    std::mutex mutex;
    std::condition_variable changed;
    std::deque<Ready> ready;  // in display order
    bool waiting = false;     // the caller is in nvf_pop, and there is no picture for it
    long long taken = 0;      // the pictures nvf_pop has given
    bool ended = false, aborted = false, failed = false;
    std::string error;  // the first failure's, for nvf_error

    // Decoding failed: `text` kept unless an earlier failure's is, and every
    // waiter woken.
    void fail(const std::string &text) {
        std::lock_guard<std::mutex> guard(mutex);
        if (!failed) error = text;
        failed = true;
        changed.notify_all();
    }

    bool stopped() {
        std::lock_guard<std::mutex> guard(mutex);
        return failed || aborted;
    }

    // nvf_pop: the next picture into `slot` and `pts` (NVF_FRAME), or why
    // there is none; a negative `timeout_ms` waits for as long as it takes.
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
        if (aborted) return NVF_ABORTED;
        if (failed) return NVF_ERROR;
        if (ready.empty()) return NVF_END;
        *slot = ready.front().slot;
        *pts = ready.front().pts;
        ready.pop_front();
        taken++;
        return NVF_FRAME;
    }

    // nvf_abort: every wait ends, and decoding stops.
    void abort() {
        std::lock_guard<std::mutex> guard(mutex);
        aborted = true;
        changed.notify_all();
    }

    // nvf_error: the failure's text into the caller's buffer, and its length.
    int error_text(char *out, int size) {
        std::lock_guard<std::mutex> guard(mutex);
        copy_text(out, size, error);
        return static_cast<int>(error.size());
    }
};

// Ends a wait for a decoder that takes nothing more and gives nothing: asked
// every few milliseconds of the wait, gave_up() fails the decoding after 10 s
// in which the caller waited for a picture and none came. The time the caller
// spends with pictures it has does not count, however long: the decoder may
// have no room until it gives them back.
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
    // Between two looks no more than this counts: a PC that slept in between did not wait.
    static constexpr std::chrono::milliseconds kLongestLook{100};

    FrameQueue &queue_;
    long long taken_ = -1;
    Clock::duration waited_{};
    Clock::time_point last_ = Clock::now();
};

// What is wrong with a video or a picture of it: for the app (its kind) and for people.
struct Failure {
    FailureKind kind;
    std::string text;
};

// A picture of `width` x `height` in the video of `p`, opened as one of another size.
inline Failure wrong_size(int width, int height, const Params &p) {
    return {FAILURE_SIZE_CHANGES, "a picture is " + std::to_string(width) + "x" + std::to_string(height) + ", not " +
                                      std::to_string(p.width) + "x" + std::to_string(p.height)};
}

// A FrameQueue whose failures say their kind (nvf_failure_kind); one failed with a text alone is
// FAILURE_OTHER. Apart from FrameQueue while AMD's libraries, built on that, do not say theirs.
struct KindedFrameQueue : FrameQueue {
    FailureKind failure_kind = FAILURE_OTHER;  // the first failure's, as `error`

    using FrameQueue::fail;
    void fail(const Failure &failure) {
        std::lock_guard<std::mutex> guard(mutex);
        if (!failed) {
            error = failure.text;
            failure_kind = failure.kind;
        }
        failed = true;
        changed.notify_all();
    }

    // nvf_failure_kind
    int kind() {
        std::lock_guard<std::mutex> guard(mutex);
        return failure_kind;
    }
};
