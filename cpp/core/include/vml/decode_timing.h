// The CLI dispatches one scoring task per thread, and each isolated
// process runs a single task with one reader per video.
#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <optional>

namespace vml::decode_timing {

struct Measurement {
    long long pairs = 0;
    double fps = 0;
};

struct Stream {
    using Clock = std::chrono::steady_clock;
    long long frames = 0;
    Clock::time_point first{}, previous{}, last{};

    void picture(Clock::time_point now) {
        if (++frames == 1) first = now;
        previous = last;
        last = now;
    }
};

class Pair {
public:
    Stream* attach() {
        const auto index = attached_.fetch_add(1);
        return index < 2 ? &streams_[index] : nullptr;
    }

    // Called once both readers have joined. The later side completes a pair.
    // Either side can read one extra frame when the other reaches EOF.
    std::optional<Measurement> measured() const {
        if (attached_ != 2) return {};
        const auto& [a, b] = streams_;
        const auto pairs = std::min(a.frames, b.frames);
        if (pairs < 3 || std::max(a.frames, b.frames) > pairs + 1) return {};
        const auto last = std::max(a.frames == pairs ? a.last : a.previous,
                                   b.frames == pairs ? b.last : b.previous);
        const double elapsed = std::chrono::duration<double>(last - std::max(a.first, b.first)).count();
        if (elapsed < 0.1) return {};
        return Measurement{pairs, static_cast<double>(pairs - 1) / elapsed};
    }

private:
    std::atomic<unsigned> attached_{0};
    Stream streams_[2];
};

// Set before launching readers. Ordinary comparisons never read a clock per picture.
inline Pair* worker = nullptr;

// In the CLI, run_isolated() and pass completion share the task thread.
// Discard ambiguous measurements from retries or multiple child passes.
inline std::atomic_bool enabled{false};
struct Task {
    unsigned requests = 0;
    Measurement measured;
};
inline thread_local Task task;

}  // namespace vml::decode_timing
