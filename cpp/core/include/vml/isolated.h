// Native GPU code (the Vulkan engine, libvmaf, the GPU's driver) run in a
// process of its own, so that a crash in it ends that process and not the
// run: a port of vmaf_app/core/isolated.py for the work the C++ app does
// that way.
//
// The child is this program again, started with `isolated_argument`, a
// task's name and the file that holds the task's request (main() hands
// those to run_isolated_task). While it runs, it sends messages (progress,
// statuses) on its standard output, each a line of JSON after a mark, and
// its result or its error last. A child that ends without either crashed.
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

// The child ended without a result, most likely because native code
// crashed (exit code 0xC0000005 is an access violation).
class IsolatedCrashError : public std::runtime_error {
public:
    IsolatedCrashError(const std::string& what, int exit_code);
    int exit_code() const { return exit_code_; }

private:
    int exit_code_;
};

// An exit code as it reads best: Windows' status codes in hexadecimal
// ("exit code 0xC0000005"), others in decimal.
std::string describe_exit_code(int exit_code);

// The argument that makes this program an isolated child.
inline constexpr std::string_view isolated_argument = "--vml-isolated";

// The program the children run: this one, set by main(). Without it, the
// work is done in this process instead (as in the tests).
void set_isolation_program(std::optional<std::filesystem::path> program);
std::optional<std::filesystem::path> isolation_program();

// Called with the child's result and the folder it ran in, before the
// folder is deleted: for a result too big for a message, which the child
// leaves in a file there.
using IsolatedFiles = std::function<void(const nlohmann::json& result, const std::filesystem::path& folder)>;

// What GPU state a child's task holds, which decides how a Cancel stops it and what waits for its end:
// - none: the CPU only (or a probe). A Cancel ends it at once.
// - decoder: a GPU's decoder (NVIDIA's, AMD's, Intel's, vvdec-vulkan), feeding metrics on the CPU or a picture
//   feed. A Cancel asks it to stop (below); asked, it is counted as ended GPU work until it is gone.
// - pass: the Vulkan or CUDA engine, or Vship, as a GPU pass. A Cancel asks it to stop; it is counted as ended GPU
//   work from when the run leaves it to end, asked or not.
// Asked to stop, the child closes its GPU work in order and answers: ended mid-work instead, an NVIDIA GPU logged
// an error (event 153) in about half of the cuts on an RTX 3070. One that has not answered `grace` after the ask
// is ended. A decoder or pass child does not start while ended GPU work is still being taken down (gpu_share.h's
// wait_for_ended_gpu_work), so that it never opens a decoder or the engine beside one still closing.
enum class ChildGpu { none, decoder, pass };

// Runs `task` in a child, with `request`, and returns its result.
// `on_message` gets each message the child sends while it runs, in order,
// on this thread. `what` names the work in IsolatedCrashError's message
// ("libvmaf crashed (exit code 0xC0000005)"). Throws what the child threw,
// as std::runtime_error with its message or, where the parent's run answers
// its type, as that type (child_errors.cpp); IsolatedCrashError; and
// Cancelled when `cancel` is set, after asking the child to stop (`gpu`
// other than none: ChildGpu) or ending it and every program it started.
// Once the child has answered, or been asked or ended by the Cancel, its
// process is waited for a moment only (child_end_waits): a process holding
// a GPU can take seconds to go (2-30 s ended mid-pass on an RTX 5090), and
// is then left to end on its own.
nlohmann::json run_isolated(std::string_view task, std::string_view what, const nlohmann::json& request,
                            const std::function<void(const nlohmann::json&)>& on_message, const CancelToken& cancel,
                            const IsolatedFiles& on_files = {}, ChildGpu gpu = ChildGpu::none);

// How long run_isolated waits for a child's process to end once the child has answered or been ended (`end`), and
// how long a child left to end on its own may still run after its answer before it is ended (`answered`): one that
// hangs as it ends (a GPU driver unloading) must not run on for good, and its answer is all that is wanted (the
// Python app's join(timeout=5)). The tests shorten them.
// `grace`: how long a child asked to stop (ChildGpu) has to answer before it is ended: its GPU work closed in 0.3-2.9 s
// on an RTX 5090, the longest while its decoders and engine were still opening.
struct ChildEndWaits {
    std::chrono::milliseconds end{500};
    std::chrono::milliseconds answered{5000};
    std::chrono::milliseconds grace{10000};
};
void set_child_end_waits(ChildEndWaits waits);

// The children asked to stop that are still closing their GPU work: neither ended nor ended by force yet. The
// process must not end while there are any (the window holds its close, the command line waits), as its end ends
// them too, mid-close. Any thread may ask.
int asked_children_ending();

// Waits until no child asked to stop is still ending, at most until `deadline`: true when none is left. Giving up
// (false), the caller's process is about to end: the threads waiting for those children say nothing more.
bool wait_for_asked_children(std::chrono::steady_clock::time_point deadline);

// What a child started ahead (ChildrenAhead) loads while it waits for its task: the GPU's Vulkan driver
// (vulkan_devices: 250-330 ms the first time in a process on an RTX 5090), for a run with a metric on the GPU. It
// makes no GPU context and takes no GPU memory. (CUDA's start, cuInit, 22 ms there, is not: the NVIDIA decoder's
// start is not what a pass waits for, and loading it ahead gained nothing.)
struct ChildWarmUp {
    bool vulkan = false;
};

// While it lives, a run's next pass finds its child already started: one is started now and, while a pass runs
// (from its first progress), one for the pass after it, so that the process's start, its libraries and the GPU's
// drivers load while the parent reads the videos or another pass scores. At most one waits at a time; it holds no
// GPU context or memory. It is the run's: attached to `run` (Cancel ends it, Pause holds it) and ended with this,
// so nothing outlives the run. A pass (run_isolated with a pass's task) takes the waiting child; where none waits,
// or the one waiting has ended, a child is started as before. One is in force at a time: another made meanwhile
// (the window's run inside the command line's) does nothing. Without an isolation program it does nothing.
class ChildrenAhead {
public:
    ChildrenAhead(const CancelToken& run, ChildWarmUp warm_up);
    ~ChildrenAhead();
    ChildrenAhead(const ChildrenAhead&) = delete;
    ChildrenAhead& operator=(const ChildrenAhead&) = delete;

private:
    bool in_force_ = false;
};

// The token the GPU probes' children run under (Vship's, VMAF on the GPU's,
// VMAF v1's) outside a run (inside one, a probe asked for again runs under
// the run's own token): cancelled once, by stop_gpu_probes() as the
// window's app ends, which ends the probes still running instead of waiting
// seconds for them (Qt waits for its pool's threads as the app ends), and
// makes later probes throw Cancelled. A cancelled probe is no answer:
// nothing is kept of it.
const CancelToken& gpu_probes_token();
void stop_gpu_probes();

// A task a child runs: its name, and what runs it with its request and the folder of the child's files, returning
// the result its parent gets or throwing the error it gets.
struct IsolatedTask {
    std::string_view name;
    nlohmann::json (*run)(const nlohmann::json& request, const std::filesystem::path& folder);
};

// The child's side, for main(): runs task `task` with the request in
// `request_file` and returns the process's exit code. `more_tasks`: a
// program's own tasks beside the app's (the tests').
int run_isolated_task(std::string_view task, const std::filesystem::path& request_file,
                      std::span<const IsolatedTask> more_tasks = {});

// The task of a child started ahead (ChildrenAhead). Its arguments after it: what it warms up and the pipe its
// task comes by.
inline constexpr std::string_view waiting_task = "wait";

// The child's side of a child started ahead, for main(): warms up what `warm_up` names while it waits on the pipe
// at `pipe_path` for its task's name and its folder (a line each), then runs that task with the request its parent
// wrote into that folder, as run_isolated_task does; returns the process's exit code (0 where its parent closed
// the pipe without a task).
int run_waiting_task(std::string_view warm_up, const std::string& pipe_path,
                     std::span<const IsolatedTask> more_tasks = {});

// Puts into a pass's `request` what this process knows of its two videos, for a pass that opens the app's decoders
// itself: whether those were found not to take the pair (app_decoding_refused), and whether each video's packets
// repeat timestamps (timestamps_repeat_early; null where there is no answer), asked here once for the life of this
// process, so that each pass's own process does not ask ffprobe again for the same files.
void add_pair_facts(nlohmann::json& request, const std::string& ffprobe, const std::filesystem::path& source,
                    const std::filesystem::path& distorted);

// The child's side: sends a message to the parent. Any thread may call it.
void send_isolated_message(const nlohmann::json& message);

// The child's side: the token its parent's Cancel cancels, by asking it to stop (ChildGpu). A task holding GPU
// state scores and decodes under it, so that it stops by unwinding and closing its GPU work in order. Never
// cancelled outside a child (the tests run the tasks in their own process).
const CancelToken& isolated_stop_token();

}  // namespace vml
