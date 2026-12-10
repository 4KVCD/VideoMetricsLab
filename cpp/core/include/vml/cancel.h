// Cancelling a run (the window's Cancel, the command line's Ctrl+C), and
// pausing it (the window's Pause).
#pragma once

#include <functional>
#include <memory>
#include <mutex>
#include <stdexcept>

namespace vml {

// A run's clock: seconds on a steady clock, from any start. Tests give a
// fake one.
using RunClock = std::function<double()>;
double steady_seconds();

namespace platform {
class ChildProcess;
}

// A run was cancelled by the user: nothing went wrong.
class Cancelled : public std::runtime_error {
public:
    Cancelled() : std::runtime_error("Canceled by user") {}
};

// A run's Cancel and Pause, as the Python app's cancel event and process
// handles hold them; copies share them. The run's code checks cancelled(),
// and attaches the programs it starts, which Cancel ends at once and Pause
// holds until resume(): a program held writes nothing, so the code reading
// it could not look at the flag meanwhile. A program attached after a
// Cancel is ended at once, and one attached while paused is held at once.
// Work in a process of its own (isolated.h) is held with that process.
class CancelToken {
    struct State;

public:
    CancelToken();
    // A run timed by `clock` (the times a results file records).
    explicit CancelToken(RunClock clock);

    // A token for a part of this run that may be stopped alone (one video of
    // it): cancelled with this one, at once, or by itself, which leaves this
    // one as it is. Its Pause, clock and paused time are this run's: a
    // program attached to it is held by this run's Pause and ended by either
    // Cancel.
    CancelToken child() const;

    // Stops the run (a child: its part): sets the flag, and ends every
    // program attached.
    void cancel();
    // Whether this token or the run it is a part of was cancelled.
    bool cancelled() const;
    // Whether this token itself was cancelled (a child alone: its part was
    // stopped, whatever the run does).
    bool cancelled_itself() const;
    // Throws Cancelled once the run has been cancelled.
    void throw_if_cancelled() const;

    // Holds every program attached, and each attached later, until resume();
    // on a child, the whole run's.
    void pause();
    void resume();
    bool paused() const;

    // The run's clock now, and how long it has been paused in all, a pause
    // still on counted to now: a stage's paused time is the difference
    // between its end's and its start's (pauses hold the whole run).
    double now() const;
    double paused_seconds() const;

    // A program attached to the run, while this lives.
    class Attached {
    public:
        Attached(Attached&& other) noexcept;
        Attached& operator=(Attached&&) = delete;
        Attached(const Attached&) = delete;
        Attached& operator=(const Attached&) = delete;
        // Detaches the program, letting go of the run's hold on it.
        ~Attached();

    private:
        friend class CancelToken;
        Attached(std::shared_ptr<State> state, platform::ChildProcess* process);
        // Lets the program go from `state` and each token it is a part of.
        void detach() noexcept;

        std::shared_ptr<State> state_;
        platform::ChildProcess* process_;
    };

    // What a Cancel does to a program attached: ends it at once, or asks it
    // to stop on its own (ChildProcess::ask_to_stop, for a process of its
    // own holding a GPU, which closes its GPU work first: isolated.h), its
    // caller ending it if it does not.
    enum class OnCancel { end, ask };

    // Attaches `process` to the run until the returned Attached is gone. The
    // process must stay where it is (not be moved) until then: declare the
    // Attached after it, so that it goes first.
    [[nodiscard]] Attached attach(platform::ChildProcess& process, OnCancel on_cancel = OnCancel::end) const;

private:
    explicit CancelToken(std::shared_ptr<State> state);
    // The run's own state: this token's, or the first token it is a part of.
    State& run() const;

    std::shared_ptr<State> state_;
};

// Locks `mutex`, waiting while another holds it, unless the run is
// cancelled before it is free: then throws Cancelled. For a lock held for
// a long time, such as a GPU probe's, which a plain wait would not leave
// for Cancel.
std::unique_lock<std::timed_mutex> lock_unless_cancelled(std::timed_mutex& mutex, const CancelToken& cancel);

}  // namespace vml
