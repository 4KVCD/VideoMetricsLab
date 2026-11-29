#pragma once

// Work a window object hands off the GUI thread: run on a pool of the
// Session's (session.h's work, or its video reads), its results handed back
// to the GUI thread as calls of the object's own. One pattern for every
// request the window makes (reading videos, frames, black bars, bitrate,
// saved scores); only the playback decoders keep threads of their own, as
// they run for as long as a video plays.

#include <cstddef>
#include <functional>
#include <memory>

#include "vml/cancel.h"
#include "vml/task_pool.h"

namespace vml::app {

// The tasks one window object runs on a pool, and how many are still to
// finish. Made as the object's member, declared after every member its
// results use, so that it goes first: from then on nothing posted runs, and
// its tasks are cancelled. The GUI thread only, but for the Post each task is
// given.
class BackgroundTasks {
public:
    // Hands a call to the GUI thread, where it runs unless the tasks' owner
    // has gone by then. Any thread; a task's calls run in the order posted,
    // and all before its `finished`. Calls are posted to the application
    // object, which outlives the Session's pools (main), never to the owner,
    // which may be being destroyed as a pool thread posts.
    class Post {
    public:
        void operator()(std::function<void()> call) const;

    private:
        friend class BackgroundTasks;
        struct State;
        explicit Post(std::shared_ptr<State> state) : state_(std::move(state)) {}
        std::shared_ptr<State> state_;
    };

    using Work = std::function<void(const Post& post, const CancelToken& cancel)>;

    BackgroundTasks();
    ~BackgroundTasks();
    BackgroundTasks(const BackgroundTasks&) = delete;
    BackgroundTasks& operator=(const BackgroundTasks&) = delete;

    // Runs `work` on `pool` in `when`'s lane, then `finished` on the GUI
    // thread (cancelled or not). Returns the task's token, a child of these
    // tasks' own: cancelled, a task not yet started never runs `work` (a
    // pool runs what is queued before it ends) and a program it attached is
    // ended.
    CancelToken run(TaskPool& pool, TaskPool::When when, Work work, std::function<void()> finished = {});

    // A Post for calls made from elsewhere than a task of these (a video
    // read's listener, on the reader's threads).
    Post post() const { return Post(state_); }

    // Tasks run and not finished: their `finished` not yet called.
    std::size_t running() const;
    bool busy() const { return running() > 0; }

    // Cancels every task run so far (tasks run later are not).
    void cancel_all();

private:
    std::shared_ptr<Post::State> state_;
    CancelToken cancel_;
};

}  // namespace vml::app
