// What the two sides of a process of its own (isolated.h) share: isolated.cpp, the
// parent's, isolated_tasks.cpp, the child's, children_ahead.cpp, isolated_notes.cpp
// and child_errors.cpp.
// Private to vml_core: in a namespace of its own, so that no name here meets another
// file's own helper of the same name.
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

// Starts each message's line, so that whatever else the child's libraries
// write to its standard output is passed over.
inline constexpr std::string_view message_mark = "\x1E" "vml:";

// The file in a child's folder where it reports a crash, and the one its request is in.
inline constexpr std::string_view crash_report_name = "crash.txt";
inline constexpr std::string_view request_name = "request.json";

// ---- isolated.cpp

// The program the children run (set_isolation_program), and how each starts.
std::optional<std::filesystem::path>& program();
platform::ProcessOptions child_options();

// ---- child_errors.cpp

// A child's error as its message says it, and that message's error thrown in the parent.
nlohmann::json child_error_json(const std::exception& error);
[[noreturn]] void throw_child_error(const nlohmann::json& message);

// ---- isolated_notes.cpp

// The seeks' proofs of a request's two videos (request_videos), handed from one process to
// the other and kept there (take_range_proofs).
nlohmann::json range_proofs_json(const RangeProofs& proofs);
void take_range_proofs(const nlohmann::json& text);
std::vector<std::filesystem::path> request_videos(const nlohmann::json& request);

// What the parent noted for its child in the request, taken as this process's own.
void apply_parent_notes(const nlohmann::json& request);

// ---- children_ahead.cpp

// A child started ahead's argument for what it warms up, and back.
std::string warm_up_word(ChildWarmUp warm_up);
ChildWarmUp warm_up_from(std::string_view word);

// How much the pipe a task's name comes by holds: a line.
inline constexpr std::size_t task_pipe_bytes = 4096;

// A child started ahead of its pass, waiting on a pipe of its own for its task's name and its folder. The folder
// is made by the pass that takes it: a command ended at once before its run (Ctrl+C during the reads), which ends
// the child with it, leaves none behind. The run holds the child (Cancel ends it, Pause holds it) until its pass
// takes it.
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
    std::optional<CancelToken::Attached> run_hold;  // last: let go of first
};

// A child started ahead where a ChildrenAhead is in force and none waits; the one that
// waits, taken by a pass; and its task's name and folder given to it (false: it ended
// first).
void start_child_ahead();
std::unique_ptr<WaitingChild> take_child_ahead();
bool hand_over(WaitingChild& waiting, std::string_view task, const std::filesystem::path& folder,
               const CancelToken& cancel);

}  // namespace vml::isolated_parts
