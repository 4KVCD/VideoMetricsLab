#include "vml/task_pool.h"

#include <algorithm>
#include <exception>
#include <string>
#include <utility>

#include "vml/app_log.h"

namespace vml {

TaskPool::TaskPool(std::size_t threads) : most_threads_(std::max<std::size_t>(threads, 1)) {}

TaskPool::~TaskPool() {
    {
        const std::lock_guard lock(mutex_);
        ending_ = true;
    }
    wake_.notify_all();
    for (std::thread& thread : threads_) {
        thread.join();
    }
}

void TaskPool::submit(std::function<void()> task, When when) {
    {
        const std::lock_guard lock(mutex_);
        if (when == When::first) {
            now_.push_front(std::move(task));
        } else {
            (when == When::now ? now_ : later_).push_back(std::move(task));
        }
        // A thread more only where the waiting ones are fewer than the tasks.
        if (waiting_ < now_.size() + later_.size() && threads_.size() < most_threads_) {
            threads_.emplace_back([this] { work(); });
            return;
        }
    }
    wake_.notify_one();
}

void TaskPool::work() {
    while (true) {
        std::function<void()> task;
        {
            std::unique_lock lock(mutex_);
            ++waiting_;
            wake_.wait(lock, [this] { return ending_ || !now_.empty() || !later_.empty(); });
            --waiting_;
            std::deque<std::function<void()>>& queue = now_.empty() ? later_ : now_;
            if (queue.empty()) {
                return;  // ending, and nothing is left to run
            }
            task = std::move(queue.front());
            queue.pop_front();
        }
        try {
            task();
        } catch (const std::exception& error) {
            app_log::write(app_log::Level::error, "vml.task_pool", std::string("A task failed: ") + error.what());
        } catch (...) {
            app_log::write(app_log::Level::error, "vml.task_pool", "A task failed");
        }
    }
}

}  // namespace vml
