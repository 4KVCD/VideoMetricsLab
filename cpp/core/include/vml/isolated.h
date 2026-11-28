// Native GPU code (the Vulkan engine, libvmaf, the GPU's driver) run in a
// process of its own, so that a crash in it ends that process and not the
// run: a port of vmaf_app/core/isolated.py for the work the C++ app does
// that way.
//
// The child is this program again, started with `isolated_argument`,
// "worker" and a folder of its own (main() hands those to
// run_isolated_task). It reads requests on its standard input, a line each
// naming a task and the file that holds its request. While it works on one,
// it sends messages (progress, statuses) on its standard output, each a
// line of JSON after a mark, and its result or its error last. A child that
// ends without either crashed.
#pragma once

#include <nlohmann/json.hpp>

#include <chrono>
#include <filesystem>
#include <functional>
#include <optional>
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

// While at least one of these lives (Scheduler::run holds one for a run,
// in the window and on the command line alike), a child that answered a
// run_isolated call asking for it (KeptRequest) is kept, waiting, and
// answers the next such call: one process scores video after video, and
// each video no longer pays for a process's start, its GPU driver's set-up
// and its end (0.1 to 0.5 s a video). A child that failed, crashed, was
// cancelled, or whose GPU decoding failed even where the work went on
// another way, is never kept. A child that has waited `idle_limit` unused
// ends (the first of these to live sets the limit), and so does every kept
// child when the last of these goes: an idle child holds its GPU memory
// (about 0.5 GB for VMAF on an RTX 5090) and its RAM, which a long other pass
// between two VMAF passes, a paused run, or the end of the run's VMAF passes
// should not keep from other work.
class KeptWorkers {
public:
    explicit KeptWorkers(std::chrono::milliseconds idle_limit = std::chrono::seconds(10));
    ~KeptWorkers();
    KeptWorkers(const KeptWorkers&) = delete;
    KeptWorkers& operator=(const KeptWorkers&) = delete;
};

// A run_isolated call that may be answered by a kept child (KeptWorkers).
struct KeptRequest {
    bool fresh = false;   // in: a new child, even where one is kept
    bool reused = false;  // out: its child had answered an earlier call
};

// Runs `task` in a child, with `request`, and returns its result.
// `on_message` gets each message the child sends while it runs, in order,
// on this thread. `what` names the work in IsolatedCrashError's message
// ("libvmaf crashed (exit code 0xC0000005)"). Throws what the child threw,
// as std::runtime_error with its message; IsolatedCrashError; and
// Cancelled when `cancel` is set, after ending the child and every program
// it started. With `kept`, a kept child may answer it, and the child may be
// kept for the next (KeptWorkers); otherwise the child ends with it.
nlohmann::json run_isolated(std::string_view task, std::string_view what, const nlohmann::json& request,
                            const std::function<void(const nlohmann::json&)>& on_message, const CancelToken& cancel,
                            const IsolatedFiles& on_files = {}, KeptRequest* kept = nullptr);

// The token the GPU probes' children run under (Vship's, VMAF on the GPU's,
// VMAF v1's) outside a run (inside one, a probe asked for again runs under
// the run's own token): cancelled once, by stop_gpu_probes() as the
// window's app ends, which ends the probes still running instead of waiting
// seconds for them (Qt waits for its pool's threads as the app ends), and
// makes later probes throw Cancelled. A cancelled probe is no answer:
// nothing is kept of it.
const CancelToken& gpu_probes_token();
void stop_gpu_probes();

// The child's side, for main(): runs task `task` with the request in
// `request_file` and returns the process's exit code. Task "worker" (how
// run_isolated starts its children, `request_file` then the child's own
// folder) answers requests that come on standard input, a line each, until
// it ends.
int run_isolated_task(std::string_view task, const std::filesystem::path& request_file);

// The child's side: sends a message to the parent. Any thread may call it.
void send_isolated_message(const nlohmann::json& message);

}  // namespace vml
