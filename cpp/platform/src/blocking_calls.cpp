#include "vml/platform/blocking_calls.h"

#include <atomic>
#include <mutex>
#include <utility>

namespace vml::platform {

namespace {

// The watched thread, read by every blocking_call: the default id is no
// thread's, so nothing matches it until a watch is made. The function is
// read only by the watched thread, so its lock is never contended.
std::atomic<std::thread::id> watched_thread;
std::mutex told_mutex;
std::function<void(std::string_view)> told_function;

}  // namespace

void watch_blocking_calls(std::thread::id thread, std::function<void(std::string_view what)> told) {
    // The thread is forgotten before the function changes and named after,
    // so that a blocking_call in between finds no watch or the new one.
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
    // Called outside the lock: a watcher that logs may reach a labelled call.
    if (told) {
        told(what);
    }
}

}  // namespace vml::platform
