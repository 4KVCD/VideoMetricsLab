#include "vml/task_pool.h"

#include <algorithm>
#include <exception>
#include <string>
#include <utility>

#include "vml/app_log.h"

namespace vml {

TaskPool::TaskPool(std::size_t threads, std::size_t most_later)
    : most_threads_(std::max<std::size_t>(threads, 1)), most_later_(std::max<std::size_t>(most_later, 1)) {}

TaskPool::~TaskPool() {
    {
        const std::lock_guard lock(mutex_);
        ending_ = true;
    }
    wake_.notify_all();
    // Taken under the lock and joined until none is left: a task still
    // running may queue another (a batch's rate samples), and submit may
    // then start a thread, which must be joined too.
    while (true) {
        std::vector<std::thread> joining;
        {
            const std::lock_guard lock(mutex_);
            joining.swap(threads_);
        }
        if (joining.empty()) {
            return;
        }
        for (std::thread& thread : joining) {
            thread.join();
        }
    }
}

std::size_t TaskPool::startable() const {
    const std::size_t later_free = most_later_ - std::min(later_running_, most_later_);
    return now_.size() + std::min(later_.size(), later_free);
}

void TaskPool::submit(std::function<void()> task, When when) {
    {
        const std::lock_guard lock(mutex_);
        if (when == When::first) {
            now_.push_front(std::move(task));
        } else {
            (when == When::now ? now_ : later_).push_back(std::move(task));
        }
        // A thread more only where the waiting ones are fewer than the tasks
        // that could start.
        if (waiting_ < startable() && threads_.size() < most_threads_) {
            threads_.emplace_back([this] { work(); });
            return;
        }
    }
    wake_.notify_one();
}

void TaskPool::work() {
    while (true) {
        std::function<void()> task;
        bool later = false;
        {
            std::unique_lock lock(mutex_);
            ++waiting_;
            wake_.wait(lock, [this] { return ending_ || startable() > 0; });
            --waiting_;
            if (!now_.empty()) {
                task = std::move(now_.front());
                now_.pop_front();
            } else if (!later_.empty()) {
                // Below most_later_, or ending: what is queued then runs
                // whatever the limit, as nothing new will come.
                task = std::move(later_.front());
                later_.pop_front();
                later = true;
                ++later_running_;
            } else {
                return;  // ending, and nothing is left to run
            }
        }
        try {
            task();
        } catch (const std::exception& error) {
            app_log::write(app_log::Level::error, "vml.task_pool", std::string("A task failed: ") + error.what());
        } catch (...) {
            app_log::write(app_log::Level::error, "vml.task_pool", "A task failed");
        }
        if (later) {
            {
                const std::lock_guard lock(mutex_);
                --later_running_;
            }
            wake_.notify_one();  // a later task held back by the limit may start
        }
    }
}

}  // namespace vml
