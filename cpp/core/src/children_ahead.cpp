// Pre-spawned worker processes (ChildrenAhead, isolated.h): spawning, claiming, and task handoff.

#include "isolated_parts.h"

#include <chrono>
#include <exception>
#include <filesystem>
#include <future>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <utility>

#include "vml/app_log.h"
#include "vml/cancel.h"
#include "vml/isolated.h"
#include "vml/platform/paths.h"
#include "vml/platform/pipe.h"

namespace vml {

using namespace isolated_parts;

namespace isolated_parts {

// Converts ChildWarmUp to/from its CLI argument token.
std::string warm_up_word(ChildWarmUp warm_up) {
    if (warm_up.structural && !warm_up.vulkan)
        return warm_up.video_toolbox ? "structural+vt" : "structural";
    if (warm_up.video_toolbox) {
        return warm_up.vulkan ? "vulkan+vt" : "vt";
    }
    return warm_up.vulkan ? "vulkan" : "none";
}

ChildWarmUp warm_up_from(std::string_view word) {
    return {word == "vulkan" || word == "vulkan+vt", word == "vt" || word == "vulkan+vt" || word == "structural+vt",
            word == "structural" || word == "structural+vt"};
}

}  // namespace isolated_parts

namespace {

// Global state for the currently active pre-spawned worker, if any.
struct ChildrenAheadState {
    std::mutex mutex;
    bool in_force = false;
    ChildWarmUp warm_up;
    std::optional<CancelToken> run;
    std::unique_ptr<WaitingChild> waiting;
};

ChildrenAheadState& children_ahead() {
    static ChildrenAheadState state;
    return state;
}

}  // namespace

namespace isolated_parts {

// Pre-spawns a waiting worker if ChildrenAhead is active and none is queued.
void start_child_ahead() {
    ChildrenAheadState& state = children_ahead();
    const std::lock_guard lock(state.mutex);
    if (!state.in_force || state.waiting || state.run->cancelled()) {
        return;
    }
    try {
        state.waiting = std::make_unique<WaitingChild>(state.warm_up, *state.run);
        // Only the first anticipated pass needs this instance. Leave the spare cold.
        state.warm_up.structural = false;
    } catch (const std::exception& error) {
        app_log::write(app_log::Level::warning, "vml.isolated",
                       std::string("A process could not be started ahead of its pass: ") + error.what());
    }
}

// Claims the pre-spawned worker if one is waiting and still alive.
std::unique_ptr<WaitingChild> take_child_ahead() {
    ChildrenAheadState& state = children_ahead();
    std::unique_ptr<WaitingChild> taken;
    {
        const std::lock_guard lock(state.mutex);
        taken = std::move(state.waiting);
    }
    if (taken && taken->child.wait_for(std::chrono::milliseconds(0))) {
        app_log::write(app_log::Level::warning, "vml.isolated",
                       "A process started ahead of its pass ended while it waited (" +
                           describe_exit_code(taken->child.wait_untold()) + "); the pass starts its own");
        return nullptr;
    }
    return taken;
}

// Sends the task name and working folder to a waiting worker over its pipe.
// Writes on a background thread while polling for cancellation or early child
// exit; touching the pipe unblocks connect() if either occurs.
bool hand_over(WaitingChild& waiting, std::string_view task, const std::filesystem::path& folder,
               const CancelToken& cancel) {
    std::future<bool> handing = std::async(std::launch::async, [&waiting, line = std::string(task) + "\n" +
                                                                               platform::path_text(folder) + "\n"] {
        waiting.pipe.connect();
        return waiting.pipe.write(line.data(), line.size()) && waiting.pipe.finish();
    });
    while (handing.wait_for(std::chrono::milliseconds(20)) != std::future_status::ready) {
        if (cancel.cancelled() || waiting.child.wait_for(std::chrono::milliseconds(0))) {
            platform::OutboundPipe::touch(waiting.pipe_path);
        }
    }
    try {
        return handing.get();
    } catch (const platform::PipeError& error) {
        app_log::write(app_log::Level::warning, "vml.isolated",
                       std::string("A process started ahead could not be given its task: ") + error.what());
        return false;
    }
}

}  // namespace isolated_parts

ChildrenAhead::ChildrenAhead(const CancelToken& run, ChildWarmUp warm_up) {
    if (!program()) {
        return;  // in-process test mode: no child binary configured
    }
    ChildrenAheadState& state = children_ahead();
    {
        const std::lock_guard lock(state.mutex);
        if (state.in_force) {
            return;
        }
        state.in_force = true;
        state.warm_up = warm_up;
        state.run.emplace(run);
    }
    in_force_ = true;
    start_child_ahead();
}

ChildrenAhead::~ChildrenAhead() {
    if (!in_force_) {
        return;
    }
    ChildrenAheadState& state = children_ahead();
    std::unique_ptr<WaitingChild> unused;
    {
        const std::lock_guard lock(state.mutex);
        state.in_force = false;
        unused = std::move(state.waiting);
        state.run.reset();
    }
    // Destroy `unused` outside the lock; closing its pipe signals the child to exit.
}

}  // namespace vml
