// Calls that block their thread until something else is done (a program run
// to its end, a wait for other threads), told to a watcher when one is made
// on the thread it watches: the window's, where each one freezes the window.
//
// Only calls labelled with blocking_call are told: work done on the thread
// itself (a database query, a file parsed) is not.
#pragma once

#include <functional>
#include <string_view>
#include <thread>

namespace vml::platform {

// From now on, every blocking_call made on `thread` is told to `told`, with
// what it waits for. One watch at a time: a new one replaces the last, and
// watch_blocking_calls({}, {}) ends it. `told` is called on `thread`, never
// under a lock, so it may log.
void watch_blocking_calls(std::thread::id thread, std::function<void(std::string_view what)> told);

// Says that the calling thread is about to wait for `what` (a short kind,
// such as "video reads' wait"). Costs one atomic read on a thread nobody
// watches: it is called once a frame step.
void blocking_call(std::string_view what);

}  // namespace vml::platform
