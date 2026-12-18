#include "background_tasks.h"

#include <QCoreApplication>
#include <QMetaObject>

#include <exception>
#include <string>
#include <utility>

#include "vml/app_log.h"

namespace vml::app {

// GUI-thread-only liveness and active-task counter shared with posted callbacks.
struct BackgroundTasks::Post::State {
    bool alive = true;
    std::size_t running = 0;
};

void BackgroundTasks::Post::operator()(std::function<void()> call) const {
    QCoreApplication* const application = QCoreApplication::instance();
    if (application == nullptr) {
        return;  // QApplication has already exited
    }
    QMetaObject::invokeMethod(
        application,
        [state = state_, call = std::move(call)] {
            if (state->alive) {
                call();
            }
        },
        Qt::QueuedConnection);
}

BackgroundTasks::BackgroundTasks() : state_(std::make_shared<Post::State>()) {}

BackgroundTasks::~BackgroundTasks() {
    state_->alive = false;
    cancel_.cancel();
}

CancelToken BackgroundTasks::run(TaskPool& pool, TaskPool::When when, Work work, std::function<void()> finished) {
    ++state_->running;
    CancelToken token = cancel_.child();
    pool.submit(
        [post = Post(state_), token, work = std::move(work), finished = std::move(finished)]() mutable {
            if (!token.cancelled()) {
                try {
                    work(post, token);
                } catch (const std::exception& error) {
                    app_log::write(app_log::Level::error, "vml.background",
                                   std::string("A background task failed: ") + error.what());
                } catch (...) {
                    app_log::write(app_log::Level::error, "vml.background", "A background task failed");
                }
            }
            // Always decrement `running` and invoke `finished` even if cancelled, so waiters unblock.
            post([state = post.state_, finished = std::move(finished)] {
                --state->running;
                if (finished) {
                    finished();
                }
            });
        },
        when);
    return token;
}

std::size_t BackgroundTasks::running() const { return state_->running; }

void BackgroundTasks::cancel_all() {
    cancel_.cancel();
    cancel_ = CancelToken();
}

}  // namespace vml::app
