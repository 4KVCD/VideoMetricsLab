#include "vml/isolated.h"
#include "vml/decode_timing.h"

#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <deque>
#include <exception>
#include <filesystem>
#include <fstream>
#include <functional>
#include <ios>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

#include "isolated_parts.h"
#include "vml/app_log.h"
#include "vml/cancel.h"
#include "vml/decoding_trust.h"
#include "vml/gpu_share.h"
#include "vml/platform/paths.h"
#include "vml/platform/pipe.h"
#include "vml/platform/process.h"
#include "vml/range_seek_proof.h"
#include "vml/temp_files.h"

namespace vml {

using namespace isolated_parts;

namespace isolated_parts {

std::optional<std::filesystem::path>& program() {
    static std::optional<std::filesystem::path> path;
    return path;
}

}  // namespace isolated_parts

namespace {

// Maximum time ~ChildFolder() retries deletion while a child's subprocess (e.g. FFmpeg) releases files.
constexpr std::chrono::seconds folder_wait{5};

// Configured shutdown wait durations (set_child_end_waits).
struct EndWaits {
    std::mutex mutex;
    ChildEndWaits waits;
};
EndWaits& end_waits() {
    static EndWaits waits;
    return waits;
}
ChildEndWaits child_end_waits() {
    const std::lock_guard lock(end_waits().mutex);
    return end_waits().waits;
}

// Tracks GPU children asked to stop that are shutting down asynchronously.
// Intentionally leaked so detached wait threads can decrement safely during process exit.
struct AskedChildren {
    std::mutex mutex;
    std::condition_variable changed;
    int count = 0;
    bool quiet = false;  // Set when wait_for_asked_children() times out during shutdown (suppresses logging).
};
AskedChildren& asked_children() {
    static AskedChildren* const children = new AskedChildren;
    return *children;
}

// Formats elapsed seconds between `from` and `to` for log messages (e.g. "0.62 s").
std::string seconds_between(std::chrono::steady_clock::time_point from, std::chrono::steady_clock::time_point to) {
    char text[32];
    std::snprintf(text, sizeof text, "%.2f s", std::chrono::duration<double>(to - from).count());
    return text;
}

// Formats a log line describing how a gracefully-stopped child exited (on its own or force-terminated).
std::string asked_end_text(std::string_view what, std::chrono::steady_clock::time_point asked,
                           std::optional<std::chrono::steady_clock::time_point> answered, bool forced) {
    const auto now = std::chrono::steady_clock::now();
    const std::string name(what);
    if (forced) {
        return answered ? name + " answered " + seconds_between(asked, *answered) +
                              " after it was asked to stop, but was still running " + seconds_between(*answered, now) +
                              " later; it was ended"
                        : name + " had not stopped " + seconds_between(asked, now) +
                              " after it was asked to; it was ended";
    }
    return answered ? name + " stopped as asked: it answered " + seconds_between(asked, *answered) +
                          " after the ask, and ended after " + seconds_between(asked, now)
                    : name + " ended " + seconds_between(asked, now) + " after it was asked to stop, without answering";
}

// True if a child message JSON contains a final "result" or "error".
bool is_answer(const std::string& text) {
    const nlohmann::json message = nlohmann::json::parse(text, nullptr, false);
    return message.is_object() && (message.contains("result") || message.contains("error"));
}

// RAII temporary directory for a child's request and output files.
class ChildFolder {
public:
    ChildFolder() {
        std::optional<std::filesystem::path> made = make_temp_folder("vml-isolated-");
        if (!made) {
            throw std::runtime_error("A folder for a process of its own could not be made.");
        }
        path_ = std::move(*made);
    }
    // Retry removal briefly in case a cancelled child's subprocess (e.g. FFmpeg) still holds a file handle.
    ~ChildFolder() {
        const auto deadline = std::chrono::steady_clock::now() + folder_wait;
        while (true) {
            std::error_code ignored;
            std::filesystem::remove_all(path_, ignored);
            if (!std::filesystem::exists(path_, ignored) || std::chrono::steady_clock::now() >= deadline) {
                return;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
        }
    }
    ChildFolder(const ChildFolder&) = delete;
    ChildFolder& operator=(const ChildFolder&) = delete;
    const std::filesystem::path& path() const { return path_; }

private:
    std::filesystem::path path_;
};

}  // namespace

IsolatedCrashError::IsolatedCrashError(const std::string& what, int exit_code)
    : std::runtime_error(what + " crashed (" + describe_exit_code(exit_code) + ")"), exit_code_(exit_code) {}

std::string describe_exit_code(int exit_code) {
#ifndef _WIN32
    if (exit_code < 0) {
        return "signal " + std::to_string(-exit_code);  // Negative exit_code encodes a POSIX signal (ChildProcess::wait).
    }
#endif
    const auto code = static_cast<std::uint32_t>(exit_code);
    if (code <= 0xFFFF) {
        return "exit code " + std::to_string(exit_code);
    }
    static constexpr char digits[] = "0123456789ABCDEF";
    std::string hex = "exit code 0x";
    for (int shift = 28; shift >= 0; shift -= 4) {
        hex += digits[(code >> shift) & 0xF];
    }
    return hex;
}

namespace {

// Serializes `request` to request.json inside `folder` and returns its path.
std::filesystem::path write_request(const std::filesystem::path& folder, const nlohmann::json& request,
                                    std::string_view what) {
    const std::filesystem::path request_file = folder / request_name;
    std::ofstream file(request_file, std::ios::binary);
    file << request.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace);
    if (!file) {
        throw std::runtime_error("The request of " + std::string(what) + " could not be written.");
    }
    return request_file;
}

// Shared child process handle and stdout message queue owned by ChildConversation and, if detached
// for slow GPU teardown, by end_on_its_own(). The destructor joins `reader` before destroying `child`.
struct ChildState {
    explicit ChildState(platform::ChildProcess process) : child(std::move(process)) {}
    ~ChildState() {
        if (reader.joinable()) {
            reader.join();
        }
    }
    ChildState(const ChildState&) = delete;
    ChildState& operator=(const ChildState&) = delete;

    // Spawns the stdout reader thread to extract protocol-marked message lines until EOF.
    void start_reading() {
        reader = std::thread([this] {
            while (const std::optional<std::string> line = child.read_line()) {
                // Search anywhere in the line in case a library printed without a trailing newline.
                const std::size_t mark = line->find(message_mark);
                if (mark != std::string::npos) {
                    const std::lock_guard lock(mutex);
                    messages.push_back(line->substr(mark + message_mark.size()));
                    arrived.notify_all();
                }
            }
            const std::lock_guard lock(mutex);
            output_ended = true;
            arrived.notify_all();
        });
    }

    platform::ChildProcess child;
    std::mutex mutex;
    std::condition_variable arrived;
    std::deque<std::string> messages;
    // Set when child stdout reaches EOF (process has exited or is finalizing handle teardown).
    bool output_ended = false;
    std::thread reader;
};

// Parent-side message pump and cancellation monitor for a running child process.
class ChildConversation {
public:
    // `ask`: when true, ask the child to stop gracefully on cancel (for GPU state) instead of terminating immediately.
    ChildConversation(std::shared_ptr<ChildState> state,
                      const std::function<void(const nlohmann::json&)>& on_message, const CancelToken& cancel,
                      std::chrono::milliseconds end_wait, bool ask)
        : state_(std::move(state)), on_message_(on_message), cancel_(cancel), end_wait_(end_wait), ask_(ask) {}

    // Dispatches child messages until stdout closes, or until `end_wait_` elapses after an answer or cancel.
    void run();

    bool output_ended() const {
        const std::lock_guard lock(state_->mutex);
        return state_->output_ended;
    }

    // Final result or error payload from the child, and when it arrived.
    std::optional<nlohmann::json> result;
    std::optional<nlohmann::json> error;
    std::optional<std::chrono::steady_clock::time_point> answered;
    // Set when cancellation stopped the child; `asked` records when a graceful stop was requested.
    bool stopped = false;
    std::optional<std::chrono::steady_clock::time_point> asked;
    // True once a pre-warmed child confirms it accepted the task (distinguishes warm-up crashes).
    bool started = false;

private:
    void take(const std::string& text);
    // Requests graceful stop (if `ask_`) or terminates the child once `cancel_` is set.
    void stop_if_cancelled();

    std::shared_ptr<ChildState> state_;
    const std::function<void(const nlohmann::json&)>& on_message_;
    const CancelToken& cancel_;
    std::chrono::milliseconds end_wait_;
    bool ask_;
};

void ChildConversation::run() {
    ChildState& state = *state_;
    // Timestamp when the child answered or was stopped; bounds how long run() waits for exit.
    std::optional<std::chrono::steady_clock::time_point> done_at;
    std::unique_lock lock(state.mutex);
    while (true) {
        state.arrived.wait_for(lock, std::chrono::milliseconds(100),
                               [&state] { return !state.messages.empty() || state.output_ended; });
        stop_if_cancelled();
        while (!state.messages.empty()) {
            const std::string text = std::move(state.messages.front());
            state.messages.pop_front();
            lock.unlock();
            take(text);
            lock.lock();
        }
        stop_if_cancelled();  // Check immediately in case on_message triggered cancellation.
        if (state.output_ended) {
            return;
        }
        if (stopped || answered) {
            const auto now = std::chrono::steady_clock::now();
            done_at = done_at.value_or(now);
            if (now - *done_at >= end_wait_) {
                return;  // Hand off slow process teardown to end_on_its_own().
            }
        }
    }
}

void ChildConversation::stop_if_cancelled() {
    if (!cancel_.cancelled() || stopped) {
        return;
    }
    // Ask GPU children to close cleanly (hard termination mid-GPU-work causes NVIDIA driver errors);
    // terminate non-GPU children immediately. Children that already answered have closed their GPU work.
    if (ask_ && state_->child.ask_to_stop()) {
        if (!answered) {
            asked = state_->child.asked_at();  // Usually already stamped by CancelToken's attachment.
        }
    } else {
        state_->child.terminate();
    }
    stopped = true;
}

// Parses and dispatches one JSON message line from the child process.
void ChildConversation::take(const std::string& text) {
    auto message = nlohmann::json::parse(text, nullptr, false);
    if (message.is_discarded()) return;
    const auto reply = message.find("result");
    if (reply != message.end() || message.contains("error")) {
        // Let the child finish teardown at normal priority once it has replied.
        state_->child.end_at_normal_priority();
        answered = std::chrono::steady_clock::now();
        if (reply != message.end()) {
            if (decode_timing::enabled && message.contains("decoder")) {
                const auto& timing = message.at("decoder");
                decode_timing::task.measured = {timing.at("pairs").get<long long>(), timing.at("fps").get<double>()};
            }
            result = std::move(*reply);
        } else {
            error = std::move(message);
        }
    } else if (message.contains("started")) {
        started = true;
    } else if (const auto log = message.find("log"); log != message.end() && log->is_object()) {
        const auto& line = *log;
        app_log::write(line.value("level", static_cast<int>(app_log::Level::info)),
                       line.value("name", std::string("vml")), line.value("text", std::string()));
    } else if (const auto proofs = message.find("range_proofs"); proofs != message.end()) {
        take_range_proofs(*proofs);  // Cache for subsequent passes.
    } else if (!stopped && on_message_) {
        on_message_(message);
    }
}

// Logs how a gracefully-stopped child exited (unless shutting down) and decrements the active count.
void asked_child_done(const std::string& line) {
    AskedChildren& children = asked_children();
    const std::lock_guard lock(children.mutex);
    if (!children.quiet) {
        app_log::write(app_log::Level::info, "vml.isolated", line);
    }
    --children.count;
    children.changed.notify_all();
}

// Hands off a slow-exiting child process to a detached cleanup thread so the run does not block on GPU driver
// teardown. Enforces `waits.answered` / `waits.grace` deadlines, tracks ending GPU work for gpu_share.h, and
// cleans up orphan pipes and the temporary folder once the process exits.
void end_on_its_own(std::shared_ptr<ChildState> state, std::shared_ptr<const ChildFolder> folder, ChildGpu gpu,
                    std::string what, std::optional<std::chrono::steady_clock::time_point> answered_at,
                    std::optional<std::chrono::steady_clock::time_point> asked_at, ChildEndWaits waits) {
    const bool counted = gpu == ChildGpu::pass || asked_at;
    if (counted) {
        gpu_work_ending_began();
    }
    if (asked_at) {
        AskedChildren& children = asked_children();
        const std::lock_guard lock(children.mutex);
        ++children.count;
    }
    auto wait_for_end = [state = std::move(state), folder = std::move(folder), counted, what = std::move(what),
                         answered_at, asked_at, waits]() mutable {
        std::optional<std::chrono::steady_clock::time_point> answered = answered_at;
        bool asked_open = asked_at.has_value();  // True while counted in asked_children().
        bool forced = false;
        {
            std::unique_lock lock(state->mutex);
            while (true) {
                // Drain remaining messages solely to detect when an answer arrives.
                while (!state->messages.empty()) {
                    const std::string text = std::move(state->messages.front());
                    state->messages.pop_front();
                    if (!answered && is_answer(text)) {
                        answered = std::chrono::steady_clock::now();
                    }
                }
                if (state->output_ended) {
                    break;
                }
                // Force-terminate deadline; once terminated, wait unconditionally for exit.
                std::optional<std::chrono::steady_clock::time_point> end_by;
                if (!forced && answered) {
                    end_by = *answered + waits.answered;
                } else if (!forced && asked_at) {
                    end_by = *asked_at + waits.grace;
                }
                const auto woken = [&state] { return state->output_ended || !state->messages.empty(); };
                if (!end_by) {
                    state->arrived.wait(lock, woken);
                } else if (!state->arrived.wait_until(lock, *end_by, woken)) {
                    state->child.terminate();  // Kill the child and its job group.
                    forced = true;
                    if (asked_open) {
                        lock.unlock();
                        asked_child_done(asked_end_text(what, *asked_at, answered, true));
                        asked_open = false;
                        lock.lock();
                    }
                }
            }
        }
        if (asked_open) {
            asked_child_done(asked_end_text(what, *asked_at, answered, false));
        }
        state->child.wait_untold();
        platform::OutboundPipe::remove_left_by(state->child.process_id());  // Clean up pipes left by a killed child.
        state.reset();
        if (counted) {
            gpu_work_ending_done();
        }
        folder.reset();  // Remove temp folder now that the process has exited.
    };
    try {
        std::thread(wait_for_end).detach();
    } catch (const std::exception&) {
        wait_for_end();  // Fall back to synchronous wait so GPU-ending counts are always decremented.
    }
}

}  // namespace

namespace isolated_parts {

// Process options for every isolated child (always enables stdin stop signal since pre-warmed children do not know their task yet).
platform::ProcessOptions child_options() {
    platform::ProcessOptions options;
    options.stop_by_input = true;
    return options;
}

}  // namespace isolated_parts

void set_isolation_program(std::optional<std::filesystem::path> path) { program() = std::move(path); }

std::optional<std::filesystem::path> isolation_program() { return program(); }

namespace {

CancelToken& gpu_probes() {
    static CancelToken token;
    return token;
}

}  // namespace

const CancelToken& gpu_probes_token() { return gpu_probes(); }

void stop_gpu_probes() { gpu_probes().cancel(); }

namespace {

// Runs the parent-child conversation for `child` in `folder`. Returns the result JSON, or nullopt if a pre-warmed
// child (`ahead`) died before accepting its task. Pre-warms the next pass's child on the first progress message.
std::optional<nlohmann::json> converse(platform::ChildProcess child, const std::shared_ptr<const ChildFolder>& folder,
                                       std::string_view task, std::string_view what,
                                       const std::function<void(const nlohmann::json&)>& on_message,
                                       const CancelToken& cancel, const IsolatedFiles& on_files, bool ahead,
                                       ChildGpu gpu) {
    bool next_started = false;
    const std::function<void(const nlohmann::json&)> on_pass_message = [&](const nlohmann::json& message) {
        if (!next_started && message.contains("progress")) {
            next_started = true;
            start_child_ahead();
        }
        if (on_message) {
            on_message(message);
        }
    };
    const ChildEndWaits waits = child_end_waits();
    const bool ask = gpu != ChildGpu::none;
    const auto state = std::make_shared<ChildState>(std::move(child));
    state->start_reading();
    ChildConversation conversation(state, is_pass_task(task) ? on_pass_message : on_message, cancel, waits.end, ask);
    // Reap immediately if stdout already closed; otherwise hand off slow teardown to end_on_its_own().
    const auto let_go = [&] {
        if (conversation.output_ended()) {
            state->child.wait_untold();
            platform::OutboundPipe::remove_left_by(state->child.process_id());  // Clean up pipes left by a killed child.
            if (conversation.asked) {
                app_log::write(app_log::Level::info, "vml.isolated",
                               asked_end_text(what, *conversation.asked, conversation.answered, false));
            }
            return;
        }
        const std::string how = conversation.answered ? " has answered"
                                : conversation.asked  ? " was asked to stop"
                                                      : " was ended";
        app_log::write(app_log::Level::info, "vml.isolated",
                       std::string(what) + how + " and is still ending after " + std::to_string(waits.end.count()) +
                           " ms; it is left to end on its own");
        end_on_its_own(state, folder, gpu, std::string(what), conversation.answered, conversation.asked, waits);
    };
    std::exception_ptr thrown;  // Exception thrown by on_message.
    {
        // Attach to `cancel` so Pause suspends the child's job group and Cancel stops/terminates it.
        // Detached before end_on_its_own() takes ownership.
        const CancelToken::Attached attached =
            cancel.attach(state->child, ask ? CancelToken::OnCancel::ask : CancelToken::OnCancel::end);
        try {
            conversation.run();
        } catch (...) {
            thrown = std::current_exception();
            state->child.terminate();  // Ensure the child does not outlive the run.
            conversation.stopped = true;
        }
    }
    let_go();
    if (thrown) {
        std::rethrow_exception(thrown);
    }
    if (conversation.stopped || cancel.cancelled()) {
        throw Cancelled();
    }
    if (conversation.error) {
        throw_child_error(*conversation.error);
    }
    if (!conversation.result) {
        // No result or error: child crashed, or a pre-warmed child exited before accepting its task.
        const int exit_code = state->child.wait_untold();
        if (ahead && !conversation.started) {
            app_log::write(app_log::Level::warning, "vml.isolated",
                           "A process started ahead of its pass ended before it took its task (" +
                               describe_exit_code(exit_code) + "); the pass starts its own");
            return std::nullopt;
        }
        IsolatedCrashError crash(std::string(what), exit_code);
        if (const std::optional<std::string> report = platform::read_file(folder->path() / crash_report_name);
            report && !report->empty()) {
            app_log::write(app_log::Level::error, "vml.isolated",
                           std::string(crash.what()) + "; its stack at the crash:\n" + *report);
        }
        throw crash;
    }
    if (on_files) {
        on_files(*conversation.result, folder->path());
    }
    return std::move(conversation.result);
}

}  // namespace

nlohmann::json run_isolated(std::string_view task, std::string_view what, nlohmann::json request,
                            const std::function<void(const nlohmann::json&)>& on_message, const CancelToken& cancel,
                            const IsolatedFiles& on_files, ChildGpu gpu) {
    cancel.throw_if_cancelled();
    if (!program()) {
        throw std::logic_error("no program to run " + std::string(what) + " in");
    }
    if (decode_timing::enabled && is_pass_task(task)) {
        ++decode_timing::task.requests;
        request["time_decoder"] = true;
    }
    // Propagate run-wide range-seek disablement to the child process.
    if (range_seek_turned_off()) {
        request["range_seek_off"] = true;
    }
    // Forward cached range-seek proofs so the child does not re-probe the videos.
    if (const std::vector<std::filesystem::path> videos = request_videos(request); !videos.empty()) {
        wait_range_proofs_ahead(videos, cancel);
        const auto proofs = range_proofs_of(videos);
        if (proofs.empty()) {
            request.erase("range_proofs");
        } else {
            request["range_proofs"] = range_proofs_json(proofs);
        }
    }
    // Wait for any recently ended GPU child to finish releasing VRAM and hardware decoder slots.
    if (gpu != ChildGpu::none && !wait_for_ended_gpu_work(cancel, ended_gpu_work_wait)) {
        app_log::write(app_log::Level::warning, "vml.isolated",
                       "An ended GPU pass's process is still going after " +
                           std::to_string(ended_gpu_work_wait.count()) + " s; " + std::string(what) +
                           " starts beside it");
        gpu_note_beside_ended_work();  // Allow retrying alone if this pass fails.
    }
    // Shared ownership so the folder outlives a failed pre-warmed child or detached end_on_its_own() thread.
    const auto folder = std::make_shared<const ChildFolder>();
    const std::filesystem::path request_file = write_request(folder->path(), request, what);
    if (is_pass_task(task)) {
        const std::unique_ptr<WaitingChild> waiting = take_child_ahead();
        app_log::Logger("vml.isolated").mark(std::string(task) + (waiting ? " standby handoff" : " fresh launch"));
        if (waiting) {
            waiting->run_hold.reset();  // Replaced by converse()'s cancel attachment.
            if (hand_over(*waiting, task, folder->path(), cancel)) {
                if (std::optional<nlohmann::json> result = converse(std::move(waiting->child), folder, task, what,
                                                                    on_message, cancel, on_files, true, gpu)) {
                    return std::move(*result);
                }
            }
            cancel.throw_if_cancelled();
            // Clear any crash report left by the failed pre-warmed child.
            std::error_code ignored;
            std::filesystem::remove(folder->path() / crash_report_name, ignored);
        }
    }
    // Inherit this process's working directory so relative video paths resolve identically.
    platform::ChildProcess child = platform::ChildProcess::start(
        {platform::path_text(*program()), std::string(isolated_argument), std::string(task),
         platform::path_text(request_file)},
        child_options());
    return *converse(std::move(child), folder, task, what, on_message, cancel, on_files, false, gpu);
}

void set_child_end_waits(ChildEndWaits waits) {
    const std::lock_guard lock(end_waits().mutex);
    end_waits().waits = waits;
}

int asked_children_ending() {
    AskedChildren& children = asked_children();
    const std::lock_guard lock(children.mutex);
    return children.count;
}

bool wait_for_asked_children(std::chrono::steady_clock::time_point deadline) {
    AskedChildren& children = asked_children();
    std::unique_lock lock(children.mutex);
    if (children.changed.wait_until(lock, deadline, [&children] { return children.count == 0; })) {
        return true;
    }
    children.quiet = true;
    return false;
}

}  // namespace vml
