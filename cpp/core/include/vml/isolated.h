// Subprocess isolation for native GPU/decoder workloads so driver or native
// crashes terminate only the child process rather than the main app.
//
// Re-invokes this executable with `isolated_argument <task> <request_file>`
// (dispatched by run_isolated_task). The child streams marked JSON lines on
// stdout for progress/status and finishes with a result or error envelope;
// exiting without either is reported as IsolatedCrashError.
#pragma once

#include <nlohmann/json.hpp>

#include <chrono>
#include <filesystem>
#include <functional>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>

#include "vml/cancel.h"

namespace vml {

struct VideoInfo;

// Thrown when an isolated child exits without a result or structured error
// (typically a native crash such as 0xC0000005).
class IsolatedCrashError : public std::runtime_error {
public:
    IsolatedCrashError(const std::string& what, int exit_code);
    int exit_code() const { return exit_code_; }

private:
    int exit_code_;
};

// Formats an exit code (hex for Windows NTSTATUS codes, decimal otherwise).
std::string describe_exit_code(int exit_code);

// CLI flag that puts this executable into isolated-worker mode.
inline constexpr std::string_view isolated_argument = "--vml-isolated";

// Configures the executable spawned for isolated tasks (set by main(); unset
// runs tasks in-process, e.g., in unit tests).
void set_isolation_program(std::optional<std::filesystem::path> program);
std::optional<std::filesystem::path> isolation_program();

// Callback invoked with the child's result and working directory before cleanup
// (for large payloads written to files inside the working directory).
using IsolatedFiles = std::function<void(const nlohmann::json& result, const std::filesystem::path& folder)>;

// GPU resource classification controlling cancellation and shutdown tracking:
// - none: CPU-only or probe; killed immediately on cancel.
// - decoder: holds a GPU decoder; requested to stop gracefully on cancel and
//   tracked as exiting GPU work until gone.
// - pass: full GPU scoring pass; requested to stop gracefully on cancel and
//   always tracked as exiting GPU work while shutting down.
// Graceful shutdown avoids NVIDIA event-153 errors from mid-work process kills.
enum class ChildGpu { none, decoder, pass };

// Executes `task` with `request` in an isolated child process, forwarding
// progress/status JSON to `on_message` on the calling thread and invoking
// `on_files` before temp cleanup. Recreates typed child exceptions via
// child_errors.cpp, or throws IsolatedCrashError / Cancelled. Waits briefly
// (child_end_waits) for GPU child teardown before returning.
nlohmann::json run_isolated(std::string_view task, std::string_view what, const nlohmann::json& request,
                            const std::function<void(const nlohmann::json&)>& on_message, const CancelToken& cancel,
                            const IsolatedFiles& on_files = {}, ChildGpu gpu = ChildGpu::none);

// Teardown timeouts for isolated children (overridable in tests):
// - end: synchronous wait after child answers or is killed.
// - answered: background kill deadline if an answered child hangs unloading drivers.
// - grace: graceful stop deadline for ChildGpu children before force-kill.
struct ChildEndWaits {
    std::chrono::milliseconds end{500};
    std::chrono::milliseconds answered{5000};
    std::chrono::milliseconds grace{10000};
};
void set_child_end_waits(ChildEndWaits waits);

// Count of GPU children currently performing graceful shutdown (app exit waits
// for these so closing the parent does not kill them mid-teardown). Thread-safe.
int asked_children_ending();

// Waits until asked_children_ending() reaches 0 or `deadline` expires.
// Returns true if all exited cleanly, false on timeout.
bool wait_for_asked_children(std::chrono::steady_clock::time_point deadline);

// Pre-initialization performed by a pre-spawned waiting child (ChildrenAhead):
// enumerate Vulkan devices or start VideoToolbox alongside task setup.
struct ChildWarmUp {
    bool vulkan = false;
    bool video_toolbox = false;
    bool structural = false;
};

// RAII pre-spawner that keeps at most one warmed child process ready for the
// next scoring pass in a run (overlapping process startup and driver loading
// with parent work). Scoped to `run`'s CancelToken; nested instances or runs
// without isolation_program() are no-ops.
class ChildrenAhead {
public:
    ChildrenAhead(const CancelToken& run, ChildWarmUp warm_up);
    ~ChildrenAhead();
    ChildrenAhead(const ChildrenAhead&) = delete;
    ChildrenAhead& operator=(const ChildrenAhead&) = delete;

private:
    bool in_force_ = false;
};

// Shared CancelToken for background GPU probes outside a run; stop_gpu_probes()
// cancels it on app shutdown so Qt doesn't block waiting for probe threads.
const CancelToken& gpu_probes_token();
void stop_gpu_probes();

// Named handler entry for custom isolated tasks (used by tests).
struct IsolatedTask {
    std::string_view name;
    nlohmann::json (*run)(const nlohmann::json& request, const std::filesystem::path& folder);
};

// Child-process entry point called from main(): executes `task` from
// `request_file` and returns the process exit code.
int run_isolated_task(std::string_view task, const std::filesystem::path& request_file,
                      std::span<const IsolatedTask> more_tasks = {});

// Task name for pre-spawned ChildrenAhead workers.
inline constexpr std::string_view waiting_task = "wait";

// Child-process entry point for pre-spawned workers: runs `warm_up`, waits on
// `pipe_path` for task name + folder, then dispatches like run_isolated_task().
int run_waiting_task(std::string_view warm_up, const std::string& pipe_path,
                     std::span<const IsolatedTask> more_tasks = {});

// Attaches cached per-pair decode facts (app_decoding_refused and
// timestamps_repeat_early) to a pass `request` so child processes avoid
// re-probing the same files with ffprobe.
void add_pair_facts(nlohmann::json& request, const std::string& ffprobe, const VideoInfo& source,
                    const VideoInfo& distorted);

// Child-side helper: writes a JSON message line to stdout (thread-safe).
void send_isolated_message(const nlohmann::json& message);

// Child-side graceful-stop CancelToken signaled by the parent on cancellation
// (never cancelled when tasks run in-process during unit tests).
const CancelToken& isolated_stop_token();

}  // namespace vml
