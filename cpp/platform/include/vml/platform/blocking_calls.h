// Instrumentation for blocking calls (such as waiting on a child process or
// background thread) so a watcher can flag any blocking wait made on a watched
// thread (typically the UI thread, where blocking freezes the window).
//
// Only calls annotated with blocking_call() are reported; synchronous CPU work
// on the thread itself (such as parsing a file or querying SQLite) is not.
#pragma once

#include <functional>
#include <string_view>
#include <thread>

namespace vml::platform {

// Installs a watcher that invokes `told(what)` whenever blocking_call() runs
// on `thread`. Only one watcher is active at a time; calling again replaces it,
// and watch_blocking_calls({}, {}) disables watching. `told` runs on `thread`
// outside any internal lock so it can safely log.
void watch_blocking_calls(std::thread::id thread, std::function<void(std::string_view what)> told);

// Marks that the calling thread is about to block waiting for `what` (a short
// label such as "video reads' wait"). Costs a single relaxed atomic load on
// unwatched threads, making it safe to call on every frame step.
void blocking_call(std::string_view what);

}  // namespace vml::platform
