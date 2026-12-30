// Synchronize tests that need a busy worker before submitting more tasks.
#pragma once

#include <chrono>
#include <future>
#include <memory>
#include <stdexcept>
#include <utility>

#include "vml/task_pool.h"

namespace vml::test {

// Declare the result after the pool. Destroying it on an early return also
// wakes wait(), so the pool can always join its worker.
[[nodiscard]] inline std::promise<void> hold_worker(TaskPool& pool, TaskPool::When when = TaskPool::When::now) {
    std::promise<void> release;
    auto entered = std::make_shared<std::promise<void>>();
    auto ready = entered->get_future();
    pool.submit([entered = std::move(entered), gate = release.get_future().share()] {
        entered->set_value();
        gate.wait();
    }, when);
    if (ready.wait_for(std::chrono::seconds(30)) != std::future_status::ready) {
        throw std::runtime_error("The task pool did not start the test worker");
    }
    ready.get();
    return release;
}

}  // namespace vml::test
