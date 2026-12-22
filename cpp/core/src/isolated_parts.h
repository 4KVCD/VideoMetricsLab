// Internal definitions shared across the isolated-process implementation files
// (isolated.cpp, isolated_tasks.cpp, children_ahead.cpp, isolated_notes.cpp, child_errors.cpp).
#pragma once

#include <nlohmann/json.hpp>

#include <cstddef>
#include <exception>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "vml/cancel.h"
#include "vml/isolated.h"
#include "vml/platform/paths.h"
#include "vml/platform/pipe.h"
#include "vml/platform/process.h"
#include "vml/range_seek_proof.h"

namespace vml::isolated_parts {

// Prefix marking protocol JSON lines on child stdout so stray library output is ignored.
inline constexpr std::string_view message_mark = "\x1E" "vml:";

// Filenames inside a child's temporary folder for crash reports and serialized requests.
inline constexpr std::string_view crash_report_name = "crash.txt";
inline constexpr std::string_view request_name = "request.json";

// Scoring pass tasks that can reuse a pre-warmed child (probes and picture feeds spawn their own).
inline bool is_pass_task(std::string_view task) {
    return task == "gpu-run" || task == "cpu-metrics" || task == "vship-pass" || task == "cpu-perceptual";
}

// ---- isolated.cpp

// Configured isolated executable path and default launch options.
std::optional<std::filesystem::path>& program();
platform::ProcessOptions child_options();

// ---- child_errors.cpp

// Serializes an exception in the child and rethrows the matching type in the parent.
nlohmann::json child_error_json(const std::exception& error);
[[noreturn]] void throw_child_error(const nlohmann::json& message);

// ---- isolated_notes.cpp

// Serialization and lookup of range-seek proofs passed between parent and child.
nlohmann::json range_proofs_json(const RangeProofs& proofs);
void take_range_proofs(const nlohmann::json& text);
std::vector<std::filesystem::path> request_videos(const nlohmann::json& request);

// Applies cached parent-process facts (range seeks, timestamp repeats, decoder refusals) in the child.
void apply_parent_notes(const nlohmann::json& request);

// ---- children_ahead.cpp

// Converts ChildWarmUp to/from its CLI argument string.
std::string warm_up_word(ChildWarmUp warm_up);
ChildWarmUp warm_up_from(std::string_view word);

// Buffer size for the pre-warmed child's task-handoff pipe (holds a single task + folder line).
inline constexpr std::size_t task_pipe_bytes = 4096;

// A pre-warmed child waiting on its pipe for a task name and folder path.
// The pass creates the temp folder on handoff so an early Ctrl+C leaves no stray folder behind.
struct WaitingChild {
    WaitingChild(ChildWarmUp warm_up, const CancelToken& run)
        : pipe_path(platform::OutboundPipe::unique_path("task")),
          pipe(pipe_path, task_pipe_bytes),
          child(platform::ChildProcess::start({platform::path_text(*program()), std::string(isolated_argument),
                                               std::string(waiting_task), warm_up_word(warm_up), pipe_path},
                                              child_options())) {
        run_hold.emplace(run.attach(child));
    }
    std::string pipe_path;
    platform::OutboundPipe pipe;
    platform::ChildProcess child;
    std::optional<CancelToken::Attached> run_hold;  // Declared last so it detaches before `child` is destroyed.
};

// Pre-warmed child pool helpers (start next standby child, claim it, and hand off a task).
void start_child_ahead();
std::unique_ptr<WaitingChild> take_child_ahead();
bool hand_over(WaitingChild& waiting, std::string_view task, const std::filesystem::path& folder,
               const CancelToken& cancel);

}  // namespace vml::isolated_parts
