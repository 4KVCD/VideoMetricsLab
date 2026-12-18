#include "vml/cancel.h"

#include <atomic>
#include <chrono>
#include <mutex>
#include <utility>
#include <vector>

#include "vml/platform/process.h"

namespace vml {

// Process lists are guarded by `mutex`: owners detach before destruction so no
// dangling pointer is acted on, and pause cannot race with attach.
//
// A child process is registered on its own token and every ancestor up to the
// root, locking one state at a time to prevent deadlocks. Only the root state
// tracks pause/resume so each process is suspended once regardless of depth.
struct CancelToken::State {
    State(RunClock run_clock, std::shared_ptr<State> parent_state)
        : clock(std::move(run_clock)), parent(std::move(parent_state)) {}

    std::atomic<bool> cancelled{false};
    std::mutex mutex;
    bool paused = false;
    // Attached child processes and how cancel() stops each one.
    struct Attachment {
        platform::ChildProcess* process;
        OnCancel on_cancel;
    };
    std::vector<Attachment> processes;
    // Stops `attached`: requests graceful exit when OnCancel::ask is set and supported, otherwise terminates.
    static void stop(const Attachment& attached) {
        if (attached.on_cancel == OnCancel::ask && attached.process->ask_to_stop()) {
            return;
        }
        attached.process->terminate();
    }
    const RunClock clock;
    double paused_since = 0.0;   // timestamp when current pause began
    double paused_before = 0.0;  // accumulated duration of completed pauses

    // Parent token state, or null for the root run token.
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
    // Poll cancellation between short waits so cancel responds promptly.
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
        attached.process->suspend();  // no-op if already asked to stop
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
    // Register from leaf to root so any concurrent cancel/pause on an ancestor
    // sees the process as soon as it is added there.
    for (State* state = state_.get(); state != nullptr; state = state->parent.get()) {
        const std::lock_guard lock(state->mutex);
        state->processes.push_back({&process, on_cancel});
        if (state->cancelled) {
            State::stop(state->processes.back());
        } else if (state->paused) {  // only the root state can be paused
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
        if (state->paused) {  // only the root state suspends processes
            process_->resume();
        }
    }
}

}  // namespace vml
