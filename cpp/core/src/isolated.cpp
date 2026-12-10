#include "vml/isolated.h"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <fstream>
#include <future>
#include <memory>
#include <mutex>
#include <thread>
#include <utility>

#include "vml/app_log.h"
#include "vml/av2_probe.h"
#include "vml/ffmpeg_run.h"
#include "vml/film_grain_scoring.h"
#include "vml/gpu_frames.h"
#include "vml/gpu_share.h"
#include "vml/grain_feed.h"
#include "vml/memory_fit.h"
#include "vml/perceptual_cpu.h"
#include "vml/platform/console.h"
#include "vml/platform/pipe.h"
#include "vml/platform/process.h"
#include "vml/platform/system.h"
#include "vml/size_changes.h"
#include "vml/temp_files.h"
#include "vml/vmaf_cuda.h"
#include "vml/vship.h"
#include "vml/vship_run.h"
#include "vml/vmaf_v1_gpu.h"
#include "vml/vmaf_vulkan.h"

namespace vml {

namespace {

// RangeProofs (gpu_frames.h) as a request or a message carries them; a file as {"path", "bytes", "time", "codec",
// "rate": [numerator, denominator]}.
nlohmann::json proof_file_json(const RangeProofFile& file) {
    return {{"path", platform::path_text(file.path)},
            {"bytes", file.bytes},
            {"time", file.time},
            {"codec", file.codec},
            {"rate", {file.frame_rate.numerator, file.frame_rate.denominator}}};
}

RangeProofFile proof_file_from(const nlohmann::json& text) {
    const nlohmann::json& rate = text.at("rate");
    return {platform::path_from_text(text.at("path").get<std::string>()), text.at("bytes").get<std::uintmax_t>(),
            text.at("time").get<long long>(), text.at("codec").get<std::string>(),
            Rational{rate.at(0).get<long long>(), rate.at(1).get<long long>()}};
}

nlohmann::json range_proofs_json(const RangeProofs& proofs) {
    nlohmann::json grids = nlohmann::json::array();
    for (const GridProof& proof : proofs.grids) {
        grids.push_back({{"file", proof_file_json(proof.file)},
                         {"whole_file", proof.whole_file},
                         {"proof_of", proof.proof_of},
                         {"grid", proof.grid ? nlohmann::json{proof.grid->first, proof.grid->second.numerator,
                                                              proof.grid->second.denominator}
                                             : nlohmann::json(nullptr)}});
    }
    nlohmann::json landings = nlohmann::json::array();
    for (const LandingProof& proof : proofs.landings) {
        landings.push_back({{"file", proof_file_json(proof.file)},
                            {"decode_start", proof.decode_start},
                            {"refusal", proof.refusal ? nlohmann::json(*proof.refusal) : nlohmann::json(nullptr)},
                            {"grain", proof.grain},
                            {"seconds", proof.seconds},
                            {"landed", proof.landed}});
    }
    return {{"grids", std::move(grids)}, {"landings", std::move(landings)}};
}

RangeProofs range_proofs_from(const nlohmann::json& text) {
    RangeProofs proofs;
    for (const nlohmann::json& proof : text.at("grids")) {
        GridProof grid{proof_file_from(proof.at("file")), proof.at("whole_file").get<bool>(),
                       proof.at("proof_of").get<long long>(), std::nullopt};
        if (const nlohmann::json& found = proof.at("grid"); !found.is_null()) {
            grid.grid = std::pair(found.at(0).get<long long>(),
                                  Rational{found.at(1).get<long long>(), found.at(2).get<long long>()});
        }
        proofs.grids.push_back(std::move(grid));
    }
    for (const nlohmann::json& proof : text.at("landings")) {
        const nlohmann::json& refusal = proof.at("refusal");
        proofs.landings.push_back({proof_file_from(proof.at("file")), proof.at("decode_start").get<long long>(),
                                   refusal.is_null() ? std::nullopt : std::optional(refusal.get<std::string>()),
                                   proof.at("grain").get<unsigned>(), proof.at("seconds").get<double>(),
                                   proof.at("landed").get<long long>()});
    }
    return proofs;
}

// Proofs another process of the run handed over, kept as this process's own; where they cannot be read, the
// proofs are made here as before.
void take_range_proofs(const nlohmann::json& text) {
    try {
        note_range_proofs(range_proofs_from(text));
    } catch (const nlohmann::json::exception&) {
    }
}

// The paths of a request's two videos ("source" and "distorted"), where it names both.
std::vector<std::filesystem::path> request_videos(const nlohmann::json& request) {
    std::vector<std::filesystem::path> videos;
    for (const char* side : {"source", "distorted"}) {
        const auto video = request.find(side);
        if (video == request.end() || !video->is_object() || !video->contains("path") ||
            !(*video)["path"].is_string()) {
            return {};
        }
        videos.push_back(platform::path_from_text((*video)["path"].get<std::string>()));
    }
    return videos;
}

// Starts each message's line, so that whatever else the child's libraries
// write to its standard output is passed over.
constexpr std::string_view message_mark = "\x1E" "vml:";

std::optional<std::filesystem::path>& program() {
    static std::optional<std::filesystem::path> path;
    return path;
}

// How long a child's folder is tried while a program the child started
// (FFmpeg) is still ending with a file in it open.
constexpr std::chrono::seconds folder_wait{5};

// The waits for a child's end (set_child_end_waits).
std::atomic<ChildEndWaits>& end_waits() {
    static std::atomic<ChildEndWaits> waits{ChildEndWaits{}};
    return waits;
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

// The child's side: its parent's ask to stop (isolated_stop_token). Never destroyed: the thread that cancels it may
// do so while this process exits.
CancelToken& stop_token() {
    static CancelToken* const token = new CancelToken;
    return *token;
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

// The file in a child's folder where it reports a crash, and the one its request is in.
constexpr std::string_view crash_report_name = "crash.txt";
constexpr std::string_view request_name = "request.json";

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

// A child's error as its message says it (child_error_json, the child's side), and that message's error thrown in
// the parent (throw_child_error). These keep their type, which the parent's run answers: a video's size changing
// (VideoSizeChanged: the run is made again), with the video and the new size where they were known; a film grain
// refusal (FilmGrainRefusal, which the parent's fallbacks pass on rather than trying another route), with whether
// the app's decoder failed; a pass whose metrics did not fit (MemoryShort), in the GPU's memory or the PC's. Any
// other error is a std::runtime_error with its text.
nlohmann::json child_error_json(const std::exception& error) {
    if (const auto* changed = dynamic_cast<const VideoSizeChanged*>(&error)) {
        nlohmann::json message = {{"error", error.what()}, {"size_changed", true}};
        if (changed->video()) {
            message["changed_video"] = platform::path_text(*changed->video());
        }
        if (changed->new_size()) {
            message["changed_size"] = *changed->new_size();
        }
        return message;
    }
    if (const auto* refusal = dynamic_cast<const FilmGrainRefusal*>(&error)) {
        return {{"error", error.what()}, {"film_grain_refused", true}, {"decode_failed", refusal->decode_failed()}};
    }
    if (const auto* short_of_memory = dynamic_cast<const MemoryShort*>(&error)) {
        return {{"error", error.what()}, {"memory_short", short_of_memory->gpu()}};
    }
    return {{"error", error.what()}};
}

[[noreturn]] void throw_child_error(const nlohmann::json& message) {
    const nlohmann::json& error = message["error"];
    const std::string text = error.is_string() ? error.get<std::string>() : error.dump();
    if (message.value("size_changed", false)) {
        std::optional<std::filesystem::path> video;
        if (const auto found = message.find("changed_video"); found != message.end() && found->is_string()) {
            video = platform::path_from_text(found->get<std::string>());
        }
        std::optional<std::pair<int, int>> size;
        if (const auto found = message.find("changed_size"); found != message.end() && found->is_array()) {
            size = found->get<std::pair<int, int>>();
        }
        throw VideoSizeChanged(text, video, size);
    }
    if (message.value("film_grain_refused", false)) {
        throw FilmGrainRefusal(text, message.value("decode_failed", false));
    }
    if (const auto memory = message.find("memory_short"); memory != message.end() && memory->is_boolean()) {
        throw MemoryShort({memory->get<bool>(), text});
    }
    throw std::runtime_error(text);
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

// A child started ahead's argument for what it warms up, and back.
std::string warm_up_word(ChildWarmUp warm_up) { return warm_up.vulkan ? "vulkan" : "none"; }

ChildWarmUp warm_up_from(std::string_view word) { return {word == "vulkan"}; }

// How much the pipe a task's name comes by holds: a line.
constexpr std::size_t task_pipe_bytes = 4096;

// How every child starts: with an input it can be asked to stop by (ChildGpu), whatever its task, as a child
// started ahead does not know its task yet.
platform::ProcessOptions child_options() {
    platform::ProcessOptions options;
    options.stop_by_input = true;
    return options;
}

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

// The run's child started ahead, while a ChildrenAhead is in force.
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

// Starts a child ahead, where a ChildrenAhead is in force and none waits.
void start_child_ahead() {
    ChildrenAheadState& state = children_ahead();
    const std::lock_guard lock(state.mutex);
    if (!state.in_force || state.waiting || state.run->cancelled()) {
        return;
    }
    try {
        state.waiting = std::make_unique<WaitingChild>(state.warm_up, *state.run);
    } catch (const std::exception& error) {
        app_log::write(app_log::Level::warning, "vml.isolated",
                       std::string("A process could not be started ahead of its pass: ") + error.what());
    }
}

// The child started ahead, for a pass, where one waits and has not ended.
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

// Gives `waiting` its task's name and its folder: true once written (on Windows, once read), false where the child
// ended first. A pipe's writer waits for its reader, so a thread of its own writes while this one watches the
// child: one that ended, or a Cancel, is answered by touching the pipe, which ends the wait.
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

}  // namespace

ChildrenAhead::ChildrenAhead(const CancelToken& run, ChildWarmUp warm_up) {
    if (!program()) {
        return;  // the tests: work is done in this process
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
    // `unused` goes here, outside the lock: its pipe closed, which ends its child.
}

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
    const ChildEndWaits waits = end_waits().load();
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
    // In this process's working folder, as the Python app's child is: a
    // video named by a relative path is found there (the child finds its own
    // files by the request's path).
    platform::ChildProcess child = platform::ChildProcess::start(
        {platform::path_text(*program()), std::string(isolated_argument), std::string(task),
         platform::path_text(request_file)},
        child_options());
    return *converse(std::move(child), folder, task, what, on_message, cancel, on_files, false, gpu);
}

void set_child_end_waits(ChildEndWaits waits) { end_waits().store(waits); }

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

const CancelToken& isolated_stop_token() { return stop_token(); }

void send_isolated_message(const nlohmann::json& message) {
    const std::string line =
        std::string(message_mark) + message.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace) + "\n";
    // One line at a time: the run's threads say their statuses and logs at once (DetectionStatus's thread)
    static std::mutex writing;
    const std::lock_guard lock(writing);
    platform::write_text(platform::Stream::output, line);
}

nlohmann::json timestamps_repeat_json(const std::string& ffprobe, const std::filesystem::path& source,
                                      const std::filesystem::path& distorted) {
    nlohmann::json answers = nlohmann::json::object();
    for (const auto& [side, file] : {std::pair{"source", &source}, std::pair{"distorted", &distorted}}) {
        timestamps_repeat_early(ffprobe, *file);  // remembered here: asked once a file
        const std::optional<bool> known = timestamps_repeat_known(*file);
        answers[side] = known ? nlohmann::json(*known) : nlohmann::json(nullptr);
    }
    return answers;
}

namespace {

// Makes this process a child (its files are given with its task: report_crashes_to).
void become_child() {
    platform::crash_quietly();  // its parent reports a crash; no dialog waits for the user
    // What it starts (FFmpeg) is ended and paused with it, by its parent's
    // Cancel and Pause.
    platform::start_programs_in_this_group();
    // Its log's lines go to the app that started it, which writes them.
    app_log::forward_lines([](int level, std::string_view name, std::string_view text) {
        send_isolated_message({{"log", {{"name", std::string(name)}, {"level", level}, {"text", std::string(text)}}}});
    });
    // Its parent asks it to stop by a line on its standard input (ChildProcess::ask_to_stop), or its end.
    platform::on_standard_input([] { stop_token().cancel(); });
}

// Where a crash happened, for the parent to put in its log (from `folder`): a crash ends this process before it
// could send anything.
void report_crashes_into(const std::filesystem::path& folder) {
    platform::report_crashes_to(folder / crash_report_name);
}

// A child started ahead's warm-up (ChildWarmUp). What fails is left to the task's own first use, which reports it.
void warm_up(ChildWarmUp what) {
    if (what.vulkan) {
        try {
            static_cast<void>(vulkan_devices());
        } catch (const std::exception&) {
        }
    }
    // Whatever the task: a CPU pass may decode with VideoToolbox too. Nothing off a Mac (hardware_decoding.h).
    warm_video_toolbox();
}

int run_task(std::string_view task, const std::filesystem::path& request_file,
             std::span<const IsolatedTask> more_tasks);

}  // namespace

int run_isolated_task(std::string_view task, const std::filesystem::path& request_file,
                      std::span<const IsolatedTask> more_tasks) {
    become_child();
    report_crashes_into(request_file.parent_path());
    return run_task(task, request_file, more_tasks);
}

int run_waiting_task(std::string_view warm_up_argument, const std::string& pipe_path,
                     std::span<const IsolatedTask> more_tasks) {
    become_child();
    // Opened at once: its parent made the pipe before starting it, and holds its writing end.
    std::ifstream tasks(platform::path_from_text(pipe_path), std::ios::binary);
    std::string task;
    std::string folder;
    {
        // The task waits for the warm-up (the future's end), as it would for its own first use of the drivers.
        const std::future<void> warming =
            std::async(std::launch::async, [what = warm_up_from(warm_up_argument)] { warm_up(what); });
        if (!tasks || !std::getline(tasks, task) || task.empty() || !std::getline(tasks, folder) || folder.empty()) {
            return 0;  // its parent closed the pipe: not needed
        }
    }
    const std::filesystem::path files = platform::path_from_text(folder);
    report_crashes_into(files);
    send_isolated_message({{"started", true}});
    return run_task(task, files / request_name, more_tasks);
}

namespace {

// What the parent noted for its child in the request, taken as this process's own.
void apply_parent_notes(const nlohmann::json& request) {
    if (request.value("range_seek_off", false) && !range_seek_turned_off()) {
        turn_off_range_seek("its parent process turned them off");
    }
    // Its parent's answers to whether the videos repeat timestamps (timestamps_repeat_json): not asked again.
    if (const auto repeats = request.find("timestamps_repeat"); repeats != request.end() && repeats->is_object() &&
                                                                request.contains("source") &&
                                                                request.contains("distorted")) {
        for (const char* side : {"source", "distorted"}) {
            if (const auto answer = repeats->find(side); answer != repeats->end() && answer->is_boolean()) {
                note_timestamps_repeat(platform::path_from_text(request[side].value("path", "")), answer->get<bool>());
            }
        }
    }
    // Its parent's proofs of the videos' seeks (range_proofs_of): not made again.
    if (const auto proofs = request.find("range_proofs"); proofs != request.end()) {
        take_range_proofs(*proofs);
    }
    // Its parent's note that the app's decoders can't take the pair (app_decoding_refused): FFmpeg at once.
    if (request.value("app_decoding_refused", false) && request.contains("source") && request.contains("distorted")) {
        note_app_decoding_refused(platform::path_from_text(request["source"].value("path", "")),
                                  platform::path_from_text(request["distorted"].value("path", "")));
    }
}

// The app's tasks: the GPU probes, the passes and the picture feed.
constexpr IsolatedTask app_tasks[] = {
    {"vulkan-probe",
     [](const nlohmann::json&, const std::filesystem::path&) -> nlohmann::json {
         const VulkanProbe probe = probe_vulkan();
         return {{"available", probe.available},
                 {"device", probe.device ? nlohmann::json(*probe.device) : nlohmann::json(nullptr)},
                 {"text", probe.text},
                 {"failed", probe.failed}};
     }},
    {"vmaf-v1-probe",
     [](const nlohmann::json&, const std::filesystem::path&) -> nlohmann::json {
         const V1Probe probe = probe_v1();
         return {{"available", probe.available},
                 {"text", probe.text},
                 {"failed", probe.failed},
                 {"lasting", probe.lasting}};
     }},
    {"cuda-probe",
     [](const nlohmann::json&, const std::filesystem::path&) -> nlohmann::json {
         const CudaProbe probe = probe_cuda();
         return {{"available", probe.available}, {"text", probe.text}};
     }},
    {"cpu-perceptual", cpu_perceptual_task},
    {"vship-pass", vship_pass_task},
    {"av2-probe", [](const nlohmann::json& request, const std::filesystem::path&) { return av2_probe_task(request); }},
    {"gpu-kind",
     [](const nlohmann::json&, const std::filesystem::path&) -> nlohmann::json {
         const std::optional<bool> small = chosen_gpu_small_integrated();
         return {{"available", small.has_value()}, {"small_integrated", small.value_or(false)}};
     }},
    {"nvdec-probe",
     [](const nlohmann::json&, const std::filesystem::path&) -> nlohmann::json {
         return {{"h264_10bit", nvidia_decodes_10bit_h264()}};
     }},
    {"vship-probe",
     [](const nlohmann::json& request, const std::filesystem::path&) {
         SkippedGpus skipped;
         for (const nlohmann::json& skip : request.value("skip", nlohmann::json::array())) {
             skipped.emplace_back(skip.at(0).get<int>(), skip.at(1).get<std::string>());
         }
         return vship_probe_result(probe_vship_device(
             vship_build_from(request.value("vship_build", std::string())), skipped,
             [](int gpu_id, const std::string& name) { send_isolated_message({{"checking", {gpu_id, name}}}); }));
     }},
    {"gpu-run", scoring_task},
    {"cpu-metrics", scoring_task},
    {"grain-feed",
     [](const nlohmann::json& request, const std::filesystem::path&) {
         return picture_feed_task(request, [](const nlohmann::json& message) { send_isolated_message(message); });
     }},
    // For the window's self-test: that a process of its own starts.
    {"process-id",
     [](const nlohmann::json&, const std::filesystem::path&) -> nlohmann::json { return platform::process_id(); }},
};

// The task named `name`: the app's, else one of `more_tasks`.
const IsolatedTask* find_task(std::string_view name, std::span<const IsolatedTask> more_tasks) {
    for (const std::span<const IsolatedTask> tasks : {std::span<const IsolatedTask>(app_tasks), more_tasks}) {
        for (const IsolatedTask& task : tasks) {
            if (task.name == name) {
                return &task;
            }
        }
    }
    return nullptr;
}

int run_task(std::string_view task, const std::filesystem::path& request_file,
             std::span<const IsolatedTask> more_tasks) {
    int exit_code = 0;
    try {
        std::ifstream file(request_file, std::ios::binary);
        const nlohmann::json request = nlohmann::json::parse(file);
        apply_parent_notes(request);
        const IsolatedTask* found = find_task(task, more_tasks);
        if (found == nullptr) {
            throw std::invalid_argument("there is no task " + std::string(task));
        }
        stop_token().throw_if_cancelled();  // asked to stop before its task began
        const nlohmann::json result = found->run(request, request_file.parent_path());
        // The seeks' proofs it made, for its parent's later passes: before its result, after which it is ended.
        if (const std::vector<std::filesystem::path> videos = request_videos(request); !videos.empty()) {
            send_isolated_message({{"range_proofs", range_proofs_json(range_proofs_of(videos))}});
        }
        send_isolated_message({{"result", result}});
    } catch (const std::exception& error) {
        send_isolated_message(child_error_json(error));
        exit_code = 1;
    }
    if (stuck_decoders() > 0) {
        // A decoder never finished closing, and its thread holds the
        // driver's locks, which a normal exit, unloading every library in
        // turn, could wait on forever. What the parent needs has been sent.
        platform::end_process_now(exit_code);
    }
    return exit_code;
}

}  // namespace

}  // namespace vml
