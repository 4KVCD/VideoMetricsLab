#include "vml/cancel.h"

#include <atomic>
#include <chrono>
#include <mutex>
#include <utility>
#include <vector>

#include "vml/platform/process.h"

namespace vml {

// The programs are acted on with `mutex` held: their owners detach them
// under it before they go, so none is gone while it is acted on, and a Pause
// cannot come between a program's attaching and its being held.
//
// A child's program is listed in the child's state and in each state above
// it (parent), each under its own lock, taken one at a time, so that no two
// locks are ever held together. Only the run's own state (the one with no
// parent) holds and lets go of programs: a program has one hold, the run's,
// however many tokens it is listed in. The pause fields of a child are not
// used.
struct CancelToken::State {
    State(RunClock run_clock, std::shared_ptr<State> parent_state)
        : clock(std::move(run_clock)), parent(std::move(parent_state)) {}

    std::atomic<bool> cancelled{false};
    std::mutex mutex;
    bool paused = false;
    // The programs attached, and what a Cancel does to each.
    struct Attachment {
        platform::ChildProcess* process;
        OnCancel on_cancel;
    };
    std::vector<Attachment> processes;
    // What a Cancel does to `attached`: asks it to stop where it is to be asked (a program with no way to be asked
    // is ended instead), else ends it.
    static void stop(const Attachment& attached) {
        if (attached.on_cancel == OnCancel::ask && attached.process->ask_to_stop()) {
            return;
        }
        attached.process->terminate();
    }
    const RunClock clock;
    double paused_since = 0.0;   // the clock when the pause on began
    double paused_before = 0.0;  // the pauses that ended, in all

    // The state of the part this is part of; none: the run's own state.
    const std::shared_ptr<State> parent;
};

double steady_seconds() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

CancelToken::CancelToken() : CancelToken(steady_seconds) {}

CancelToken::CancelToken(RunClock clock) : state_(std::make_shared<State>(std::move(clock), nullptr)) {}

CancelToken::CancelToken(std::shared_ptr<State> state) : state_(std::move(state)) {}

CancelToken CancelToken::child() const { return CancelToken(std::make_shared<State>(state_->clock, state_)); }

CancelToken::State& CancelToken::run() const {
    State* state = state_.get();
    while (state->parent) {
        state = state->parent.get();
    }
    return *state;
}

void CancelToken::cancel() {
    const std::lock_guard lock(state_->mutex);
    state_->cancelled = true;
    for (const State::Attachment& attached : state_->processes) {
        State::stop(attached);
    }
}

bool CancelToken::cancelled() const {
    for (const State* state = state_.get(); state != nullptr; state = state->parent.get()) {
        if (state->cancelled.load()) {
            return true;
        }
    }
    return false;
}

bool CancelToken::cancelled_itself() const { return state_->cancelled.load(); }

void CancelToken::throw_if_cancelled() const {
    if (cancelled()) {
        throw Cancelled();
    }
}

std::unique_lock<std::timed_mutex> lock_unless_cancelled(std::timed_mutex& mutex, const CancelToken& cancel) {
    std::unique_lock lock(mutex, std::defer_lock);
    if (lock.try_lock()) {
        return lock;
    }
    // Cancel is looked at between waits short enough to answer it at once.
    do {
        cancel.throw_if_cancelled();
    } while (!lock.try_lock_for(std::chrono::milliseconds(100)));
    return lock;
}

void CancelToken::pause() {
    State& run_state = run();
    const std::lock_guard lock(run_state.mutex);
    if (run_state.paused) {
        return;
    }
    run_state.paused = true;
    run_state.paused_since = run_state.clock();
    for (const State::Attachment& attached : run_state.processes) {
        attached.process->suspend();  // nothing for one asked to stop (ask_to_stop)
    }
}

void CancelToken::resume() {
    State& run_state = run();
    const std::lock_guard lock(run_state.mutex);
    if (!run_state.paused) {
        return;
    }
    run_state.paused = false;
    run_state.paused_before += run_state.clock() - run_state.paused_since;
    for (const State::Attachment& attached : run_state.processes) {
        attached.process->resume();
    }
}

bool CancelToken::paused() const {
    State& run_state = run();
    const std::lock_guard lock(run_state.mutex);
    return run_state.paused;
}

double CancelToken::now() const { return state_->clock(); }

double CancelToken::paused_seconds() const {
    State& run_state = run();
    const std::lock_guard lock(run_state.mutex);
    return run_state.paused_before + (run_state.paused ? run_state.clock() - run_state.paused_since : 0.0);
}

CancelToken::Attached CancelToken::attach(platform::ChildProcess& process, OnCancel on_cancel) const {
    // This token's list first, then each above it: a Cancel or Pause of a
    // token not yet reached finds the program when it is listed there.
    for (State* state = state_.get(); state != nullptr; state = state->parent.get()) {
        const std::lock_guard lock(state->mutex);
        state->processes.push_back({&process, on_cancel});
        if (state->cancelled) {
            State::stop(state->processes.back());
        } else if (state->paused) {  // the run's own state only: a child's is never paused
            process.suspend();
        }
    }
    return Attached(state_, &process);
}

CancelToken::Attached::Attached(std::shared_ptr<State> state, platform::ChildProcess* process)
    : state_(std::move(state)), process_(process) {}

CancelToken::Attached::Attached(Attached&& other) noexcept
    : state_(std::move(other.state_)), process_(std::exchange(other.process_, nullptr)) {}

CancelToken::Attached::~Attached() {
    if (process_ != nullptr) {
        detach();
    }
}

void CancelToken::Attached::detach() noexcept {
    for (State* state = state_.get(); state != nullptr; state = state->parent.get()) {
        const std::lock_guard lock(state->mutex);
        std::erase_if(state->processes,
                      [this](const State::Attachment& attached) { return attached.process == process_; });
        if (state->paused) {  // the run's own state only, which holds it
            process_->resume();
        }
    }
}

}  // namespace vml
