#include "vml/platform/blocking_calls.h"

#include <atomic>
#include <mutex>
#include <utility>

namespace vml::platform {

namespace {

// Watched thread ID checked by every blocking_call(); default-constructed
// std::thread::id matches no live thread until watching is enabled.
// `told_function` is only read on the watched thread, keeping `told_mutex` uncontended.
std::atomic<std::thread::id> watched_thread;
std::mutex told_mutex;
std::function<void(std::string_view)> told_function;

}  // namespace

void watch_blocking_calls(std::thread::id thread, std::function<void(std::string_view what)> told) {
    // Clear the watched thread before swapping the callback and set it after,
    // so concurrent blocking_call() calls see either no watcher or the new one.
    watched_thread.store(std::thread::id());
    {
        const std::lock_guard lock(told_mutex);
        told_function = std::move(told);
    }
    watched_thread.store(thread);
}

void blocking_call(std::string_view what) {
    if (watched_thread.load(std::memory_order_relaxed) != std::this_thread::get_id()) {
        return;
    }
    std::function<void(std::string_view)> told;
    {
        const std::lock_guard lock(told_mutex);
        told = told_function;
    }
    // Invoke outside the lock so a logging callback cannot deadlock on a nested blocking_call().
    if (told) {
        told(what);
    }
}

}  // namespace vml::platform
