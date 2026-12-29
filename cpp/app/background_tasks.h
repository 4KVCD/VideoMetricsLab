#pragma once

// Helper for UI objects to run async work on a Session TaskPool and marshal callbacks back to the
// GUI thread. Used for all short-lived UI background work (probing, frames, black bars, bitrate,
// saved scores); only playback decoders manage their own dedicated threads.

#include <cstddef>
#include <functional>
#include <memory>
#include <string>

#include "vml/cancel.h"
#include "vml/task_pool.h"

namespace vml::app {

// Tracks background tasks owned by a UI object. Declare as the LAST member of the owning class so
// it is destroyed first: destruction cancels in-flight tasks and drops any queued GUI callbacks.
// GUI-thread only (except calling Post).
class BackgroundTasks {
public:
    // Thread-safe callable that posts `call` to the GUI thread via QCoreApplication (which outlives
    // Session pools), skipping execution if the owning BackgroundTasks has been destroyed.
    // Preserves posting order; all work posts execute before `finished`.
    class Post {
    public:
        void operator()(std::function<void()> call) const;

    private:
        friend class BackgroundTasks;
        void finish(std::function<void()> finished) const;
        struct State;
        explicit Post(std::shared_ptr<State> state) : state_(std::move(state)) {}
        std::shared_ptr<State> state_;
    };

    using Work = std::function<void(const Post& post, const CancelToken& cancel)>;

    BackgroundTasks();
    ~BackgroundTasks();
    BackgroundTasks(const BackgroundTasks&) = delete;
    BackgroundTasks& operator=(const BackgroundTasks&) = delete;

    // Submits `work` to `pool` in lane `when`, then posts `finished` on the GUI thread regardless
    // of cancellation. Returns a child CancelToken (cancelling skips unstarted work and stops
    // attached child processes).
    CancelToken run(TaskPool& pool, TaskPool::When when, Work work, std::function<void()> finished = {});

    // For UI requests, deliver a worker launch failure like any other asynchronous error.
    // Cancellation suppresses the error but still runs finished. Both are dropped on destruction.
    using Rejected = std::function<void(const std::string&)>;
    CancelToken run_or_report(TaskPool& pool, TaskPool::When when, Work work,
                              std::function<void()> finished = {}, Rejected rejected = {});

    // Returns a Post handle for callbacks originating outside a run() task (e.g. reader listeners).
    Post post() const { return Post(state_); }

    // Number of submitted tasks whose `finished` callback has not yet run.
    std::size_t running() const;
    bool busy() const { return running() > 0; }

    // Cancels all previously submitted tasks without affecting tasks submitted afterward.
    void cancel_all();

private:
    std::shared_ptr<Post::State> state_;
    CancelToken cancel_;
};

}  // namespace vml::app
