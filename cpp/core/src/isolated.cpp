#include "vml/isolated.h"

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

// How long a child's folder is tried while a program the child started
// (FFmpeg) is still ending with a file in it open.
constexpr std::chrono::seconds folder_wait{5};

// The waits for a child's end (set_child_end_waits).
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

// The children asked to stop that the run left to end on their own and that are still ending (asked_children_ending).
// Never destroyed: the threads waiting for those children count them off, and may still wait while this process
// exits.
struct AskedChildren {
    std::mutex mutex;
    std::condition_variable changed;
    int count = 0;
    bool quiet = false;  // wait_for_asked_children gave up: this process is ending, and its log with it
};
AskedChildren& asked_children() {
    static AskedChildren* const children = new AskedChildren;
    return *children;
}

// How long from `from` to `to`, for the log ("0.62 s").
std::string seconds_between(std::chrono::steady_clock::time_point from, std::chrono::steady_clock::time_point to) {
    char text[32];
    std::snprintf(text, sizeof text, "%.2f s", std::chrono::duration<double>(to - from).count());
    return text;
}

// How a child asked to stop (at `asked`) ended: on its own (`answered` when it did, if it did), or ended by force
// (`forced`) for taking too long.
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

// Whether a child's message is its answer: its result or its error.
bool is_answer(const std::string& text) {
    const nlohmann::json message = nlohmann::json::parse(text, nullptr, false);
    return message.is_object() && (message.contains("result") || message.contains("error"));
}

// A folder of its own for a child's request and files, deleted with it.
class ChildFolder {
public:
    ChildFolder() {
        std::optional<std::filesystem::path> made = make_temp_folder("vml-isolated-");
        if (!made) {
            throw std::runtime_error("A folder for a process of its own could not be made.");
        }
        path_ = std::move(*made);
    }
    // A program the child started can still have a file here open for a
    // moment after the child has ended: FFmpeg, ended with it by a Cancel.
    // Ending a program does not wait for it to end, so the folder is tried
    // again until that program has ended too.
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
        return "signal " + std::to_string(-exit_code);  // as ChildProcess::wait says a killed process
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

// Writes `request`, for the child running `what`, into `folder`; returns
// its file.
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

// A child's process and what its output brings, shared by the run's conversation with it (ChildConversation) and,
// once the run has stopped waiting for the process to end, by the thread left to wait for that (end_on_its_own),
// which lets them go once the process is gone. A thread reads the output; it holds no share of this, which outlives
// it (the destructor waits for it), so it never reads from a process that has been let go.
struct ChildState {
    explicit ChildState(platform::ChildProcess process) : child(std::move(process)) {}
    ~ChildState() {
        if (reader.joinable()) {
            reader.join();
        }
    }
    ChildState(const ChildState&) = delete;
    ChildState& operator=(const ChildState&) = delete;

    // Starts reading the output: each message line, until it ends.
    void start_reading() {
        reader = std::thread([this] {
            while (const std::optional<std::string> line = child.read_line()) {
                // Looked for anywhere in the line: a library may have written text without ending its line.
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
    // The child's output has ended: its process is gone, or all but (the system closes a process's handles last).
    bool output_ended = false;
    std::thread reader;
};

// The parent's side of a child's run: the output's thread (ChildState) reads the child's messages as they come, and
// this one hands them on and watches for Cancel, which the child cannot see.
class ChildConversation {
public:
    // `ask`: a Cancel asks the child to stop (it holds GPU state: ChildGpu) rather than ending it.
    ChildConversation(std::shared_ptr<ChildState> state,
                      const std::function<void(const nlohmann::json&)>& on_message, const CancelToken& cancel,
                      std::chrono::milliseconds end_wait, bool ask)
        : state_(std::move(state)), on_message_(on_message), cancel_(cancel), end_wait_(end_wait), ask_(ask) {}

    // Hands on the child's messages until its output ends, or until end_wait after it answered or was ended by
    // Cancel (output_ended() then says whether it did). Throws what on_message throws.
    void run();

    bool output_ended() const {
        const std::lock_guard lock(state_->mutex);
        return state_->output_ended;
    }

    // Its result, or its error's message (child_error_json), once it said either, and when.
    std::optional<nlohmann::json> result;
    std::optional<nlohmann::json> error;
    std::optional<std::chrono::steady_clock::time_point> answered;
    // Whether Cancel stopped it: ended it, or asked it to stop (`asked`: when it was asked).
    bool stopped = false;
    std::optional<std::chrono::steady_clock::time_point> asked;
    // Whether a child started ahead said it took its task (run_waiting_task): one that ended before is no
    // answer, and its pass starts a child of its own.
    bool started = false;

private:
    void take(const std::string& text);
    // Once Cancel is set: asks the child to stop (`ask_`), else ends it; `stopped` from then.
    void stop_if_cancelled();

    std::shared_ptr<ChildState> state_;
    const std::function<void(const nlohmann::json&)>& on_message_;
    const CancelToken& cancel_;
    std::chrono::milliseconds end_wait_;
    bool ask_;
};

void ChildConversation::run() {
    ChildState& state = *state_;
    // When it answered or was ended: from then on its end is waited for end_wait_ only.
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
        stop_if_cancelled();  // a Cancel that came meanwhile (on_message's own too): seen now, not in 100 ms
        if (state.output_ended) {
            return;
        }
        if (stopped || answered) {
            const auto now = std::chrono::steady_clock::now();
            done_at = done_at.value_or(now);
            if (now - *done_at >= end_wait_) {
                return;  // left to end on its own (end_on_its_own)
            }
        }
    }
}

void ChildConversation::stop_if_cancelled() {
    if (!cancel_.cancelled() || stopped) {
        return;
    }
    // Asked to stop where it holds GPU state (the Cancel asked it already, through its attachment), which it does by
    // closing its GPU work: ended in the middle of that, an NVIDIA GPU logs an error. Else ended, with every program
    // it started (they are in its job). One that has answered has closed its work already: not counted as asked.
    if (ask_ && state_->child.ask_to_stop()) {
        if (!answered) {
            asked = state_->child.asked_at();  // by the Cancel itself, through its attachment, as a rule
        }
    } else {
        state_->child.terminate();
    }
    stopped = true;
}

// One message of the child's: its result or its error kept, a line of its
// log written to this app's under its own name, anything else handed to
// on_message (not once Cancel stopped it).
void ChildConversation::take(const std::string& text) {
    const nlohmann::json message = nlohmann::json::parse(text, nullptr, false);
    const bool answer = message.is_object() && (message.contains("result") || message.contains("error"));
    if (answer) {
        // Its work is done: an Idle run's child (the command line's, under nice) would otherwise end behind every
        // busier program, 2.5 to 19 s a child on a loaded PC, holding what it holds.
        state_->child.end_at_normal_priority();
        answered = std::chrono::steady_clock::now();
    }
    if (message.is_object() && message.contains("result")) {
        result = message["result"];
    } else if (message.is_object() && message.contains("error")) {
        error = message;
    } else if (message.is_object() && message.contains("started")) {
        started = true;
    } else if (message.is_object() && message.contains("log") && message["log"].is_object()) {
        const nlohmann::json& line = message["log"];
        app_log::write(line.value("level", static_cast<int>(app_log::Level::info)),
                       line.value("name", std::string("vml")), line.value("text", std::string()));
    } else if (message.is_object() && message.contains("range_proofs")) {
        take_range_proofs(message["range_proofs"]);  // for the run's later passes
    } else if (!message.is_discarded() && !stopped && on_message_) {
        on_message_(message);
    }
}

// Counts off a child asked to stop that has ended or been ended, saying how (`line`) unless this process is ending.
// The log is written with the count's lock held: wait_for_asked_children, which the process's end waits on, cannot
// give up in the middle of it.
void asked_child_done(const std::string& line) {
    AskedChildren& children = asked_children();
    const std::lock_guard lock(children.mutex);
    if (!children.quiet) {
        app_log::write(app_log::Level::info, "vml.isolated", line);
    }
    --children.count;
    children.changed.notify_all();
}

// Leaves a child that answered, was ended or was asked to stop, and has not ended within end_wait, to end on its own:
// a process that held a GPU can take seconds to go (2.4-14 s, once 30 s, ended mid-pass on an RTX 5090; 1-3 s for
// some that had answered; 0.4-3 s for one asked to stop), which the run does not wait for. A thread of its own waits
// for it, and ends it if it is still running `waits.answered` after its answer (`answered_at`, or the answer it
// sends meanwhile), or if it was asked to stop (`asked_at`) and has not answered `waits.grace` later; then it lets
// its process and its folder go. A GPU pass's child, and any child asked to stop, is counted as ended GPU work until
// it is gone, which the next GPU pass waits for (gpu_share.h); a child asked to stop is also counted in
// asked_children_ending until it has ended or been ended. Both counts are raised here, before the run goes on. That
// thread touches nothing that is destroyed as this process exits (the counts are never destroyed, and it says
// nothing once wait_for_asked_children has given up), so it may still wait then. Where no thread can be started, the
// run waits here instead, as long.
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
        bool asked_open = asked_at.has_value();  // counted in asked_children until it has ended or been ended
        bool forced = false;
        {
            std::unique_lock lock(state->mutex);
            while (true) {
                // Its messages, which the run no longer takes: only its answer matters now.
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
                // When it is ended if it has not ended by then; once ended, its end is waited for.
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
                    state->child.terminate();  // it and what it started go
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
        platform::OutboundPipe::remove_left_by(state->child.process_id());  // a Cancel's kill left them
        state.reset();
        if (counted) {
            gpu_work_ending_done();
        }
        folder.reset();  // its files are let go with the process
    };
    try {
        std::thread(wait_for_end).detach();
    } catch (const std::exception&) {
        wait_for_end();  // no thread to be had: never counted off, every later GPU pass would wait for it
    }
}

// The tasks a run's passes are scored in, which take a child started ahead; the probes and the picture feed start
// their own.
bool is_pass_task(std::string_view task) {
    return task == "gpu-run" || task == "cpu-metrics" || task == "vship-pass" || task == "cpu-perceptual";
}

}  // namespace

namespace isolated_parts {

// How every child starts: with an input it can be asked to stop by (ChildGpu), whatever its task, as a child
// started ahead does not know its task yet.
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

// Talks with `child`, which works in `folder`, until it ends, or until it answered or was ended and has not ended
// within end_wait (it is then left to end on its own, end_on_its_own): its result (`on_files` given its files first;
// the child has closed them before answering), or what it threw. Nothing where it was started ahead (`ahead`) and
// ended before it took its task (its warm-up crashed): its pass then starts one of its own. A pass's first progress
// starts the next pass's child (ChildrenAhead): while this one scores, so that two never load the GPU's drivers at
// once.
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
    // The child's process is waited for once it has ended its output, the rest of its end being short; else (it
    // answered, was ended or was asked to stop, and is still going) it is left to end on its own.
    const auto let_go = [&] {
        if (conversation.output_ended()) {
            state->child.wait_untold();
            platform::OutboundPipe::remove_left_by(state->child.process_id());  // a Cancel's kill left them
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
    std::exception_ptr thrown;  // on_message's
    {
        // Pause holds the child and every program it started (they are in its job), so the work in it waits
        // whatever it is doing. Let go before the child is left to end on its own. A Cancel asks a child holding
        // GPU state to stop (ChildGpu), and ends the others.
        const CancelToken::Attached attached =
            cancel.attach(state->child, ask ? CancelToken::OnCancel::ask : CancelToken::OnCancel::end);
        try {
            conversation.run();
        } catch (...) {
            thrown = std::current_exception();
            state->child.terminate();  // the child must not outlive the run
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
        // No answer: its output ended (a crash, or a child started ahead that never took its task), so it has.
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

nlohmann::json run_isolated(std::string_view task, std::string_view what, const nlohmann::json& request,
                            const std::function<void(const nlohmann::json&)>& on_message, const CancelToken& cancel,
                            const IsolatedFiles& on_files, ChildGpu gpu) {
    cancel.throw_if_cancelled();
    if (!program()) {
        throw std::logic_error("no program to run " + std::string(what) + " in");
    }
    // A process has its own run-wide state: seeks this run turned off stay off in it.
    nlohmann::json sent = request;
    if (range_seek_turned_off()) {
        sent["range_seek_off"] = true;
    }
    // The seeks of its two videos as the run proved them already, ahead or in an earlier pass: not proved again.
    if (const std::vector<std::filesystem::path> videos = request_videos(request); !videos.empty()) {
        wait_range_proofs_ahead(videos, cancel);
        sent["range_proofs"] = range_proofs_json(range_proofs_of(videos));
    }
    // A GPU pass, or a GPU's decoder, does not start beside an ended one's process that is still going: on a GPU of
    // 8 GB with one decoder its memory and decoder could send this pass to another route, whose scores differ.
    if (gpu != ChildGpu::none && !wait_for_ended_gpu_work(cancel, ended_gpu_work_wait)) {
        app_log::write(app_log::Level::warning, "vml.isolated",
                       "An ended GPU pass's process is still going after " +
                           std::to_string(ended_gpu_work_wait.count()) + " s; " + std::string(what) +
                           " starts beside it");
        gpu_note_beside_ended_work();  // a failure runs again alone before any fallback
    }
    // Outlives a child started ahead that failed (its files may be here), and a child left to end on its own.
    const auto folder = std::make_shared<const ChildFolder>();
    const std::filesystem::path request_file = write_request(folder->path(), sent, what);
    if (is_pass_task(task)) {
        if (const std::unique_ptr<WaitingChild> waiting = take_child_ahead()) {
            waiting->run_hold.reset();  // the pass's own hold follows
            if (hand_over(*waiting, task, folder->path(), cancel)) {
                if (std::optional<nlohmann::json> result = converse(std::move(waiting->child), folder, task, what,
                                                                    on_message, cancel, on_files, true, gpu)) {
                    return std::move(*result);
                }
            }
            cancel.throw_if_cancelled();
            // Its crash report, if it left one, is not the next child's.
            std::error_code ignored;
            std::filesystem::remove(folder->path() / crash_report_name, ignored);
        }
    }
    // In this process's working folder: a video named by a relative path is found there (the child finds its own files
    // by the request's path).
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
