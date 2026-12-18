// Cooperative cancellation, pause/resume, and child-process lifecycle control
// for scoring runs (GUI Cancel/Pause and CLI Ctrl+C).
#pragma once

#include <functional>
#include <memory>
#include <mutex>
#include <stdexcept>

namespace vml {

// Monotonic clock callback in seconds (overridable with a fake clock in tests).
using RunClock = std::function<double()>;
double steady_seconds();

namespace platform {
class ChildProcess;
}

// Exception thrown when an operation is cancelled by the user.
class Cancelled : public std::runtime_error {
public:
    Cancelled() : std::runtime_error("Canceled by user") {}
};

// Shared handle for run-wide cancel/pause state and attached child processes.
// Cancelling terminates (or signals) all attached processes immediately;
// pausing suspends them until resume() (including processes attached while paused).
class CancelToken {
    struct State;

public:
    CancelToken();
    explicit CancelToken(RunClock clock);

    // Creates a child token that can be cancelled independently while still
    // inheriting parent cancellation, pause/resume, and clock.
    CancelToken child() const;

    // Sets the cancelled flag and stops all attached child processes.
    void cancel();
    // True if this token or any ancestor token was cancelled.
    bool cancelled() const;
    // True only if this specific token was cancelled directly.
    bool cancelled_itself() const;
    void throw_if_cancelled() const;

    // Suspends/resumes all attached processes across the root run.
    void pause();
    void resume();
    bool paused() const;

    // Current run clock time and cumulative paused duration in seconds.
    double now() const;
    double paused_seconds() const;

    // RAII guard keeping a ChildProcess registered with a CancelToken.
    class Attached {
    public:
        Attached(Attached&& other) noexcept;
        Attached& operator=(Attached&&) = delete;
        Attached(const Attached&) = delete;
        Attached& operator=(const Attached&) = delete;
        ~Attached();

    private:
        friend class CancelToken;
        Attached(std::shared_ptr<State> state, platform::ChildProcess* process);
        void detach() noexcept;

        std::shared_ptr<State> state_;
        platform::ChildProcess* process_;
    };

    // Termination mode on cancel: `end` kills immediately; `ask` requests
    // graceful shutdown (e.g. for GPU child processes to release devices cleanly).
    enum class OnCancel { end, ask };

    // Registers `process` until the returned guard is destroyed (declare guard
    // after `process` so it detaches before `process` is destroyed).
    [[nodiscard]] Attached attach(platform::ChildProcess& process, OnCancel on_cancel = OnCancel::end) const;

private:
    explicit CancelToken(std::shared_ptr<State> state);
    State& run() const;

    std::shared_ptr<State> state_;
};

// Acquires `mutex` while polling `cancel`, throwing Cancelled if cancelled
// before the lock becomes available (used for long-held locks like GPU probes).
std::unique_lock<std::timed_mutex> lock_unless_cancelled(std::timed_mutex& mutex, const CancelToken& cancel);

}  // namespace vml
