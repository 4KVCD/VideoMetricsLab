#include "vml/isolated.h"

#include <chrono>
#include <condition_variable>
#include <cstdint>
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

// How long a child that has sent its answer is given to end, before it is
// ended: one that hangs as it ends (a GPU driver unloading) would hold the
// run for good, and its answer is all that is wanted (the Python app's
// join(timeout=5)).
constexpr std::chrono::seconds answered_wait{5};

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

// The parent's side of a child's run: a thread reads the child's messages as
// they come, and this one hands them on and watches for Cancel, which the
// child cannot see.
class ChildConversation {
public:
    ChildConversation(platform::ChildProcess& child, const std::function<void(const nlohmann::json&)>& on_message,
                      const CancelToken& cancel)
        : child_(child), on_message_(on_message), cancel_(cancel), reader_([this] { read(); }) {}
    ~ChildConversation() {
        if (reader_.joinable()) {
            reader_.join();
        }
    }
    ChildConversation(const ChildConversation&) = delete;
    ChildConversation& operator=(const ChildConversation&) = delete;

    // Hands on the child's messages until its output ends. Throws what
    // on_message throws, the child ended first.
    void run();

    // Its result, or its error, once it said either, and whether the error
    // was a video's size changing (VideoSizeChanged, which the parent's run
    // answers by making the run again), with the video and the new size where
    // they were known.
    std::optional<nlohmann::json> result;
    std::optional<std::string> failure;
    bool size_changed = false;
    std::optional<std::filesystem::path> changed_video;
    std::optional<std::pair<int, int>> changed_size;
    // Whether the error was a film grain refusal (FilmGrainRefusal), which
    // the parent's fallbacks pass on rather than trying another route.
    bool film_grain_refused = false;
    bool decode_failed = false;  // ... and the app's decoder could not decode the pictures (decode_failed())
    // Where the error was a pass whose metrics did not fit (MemoryShort):
    // whether in the GPU's memory, else the PC's.
    std::optional<bool> memory_short_on_gpu;
    // Whether Cancel ended it, and whether it was ended for not ending by
    // itself once it had answered.
    bool stopped = false;
    bool ended_after_answer = false;
    // Whether a child started ahead said it took its task (run_waiting_task): one that ended before is no
    // answer, and its pass starts a child of its own.
    bool started = false;

private:
    void read();
    void take(const std::string& text);
    void end_if_answered_long_ago();

    platform::ChildProcess& child_;
    const std::function<void(const nlohmann::json&)>& on_message_;
    const CancelToken& cancel_;
    std::mutex mutex_;
    std::condition_variable arrived_;
    std::deque<std::string> messages_;
    bool ended_ = false;
    std::optional<std::chrono::steady_clock::time_point> answered_;  // when its result or error came
    std::thread reader_;  // last: it starts once the rest is set up
};

void ChildConversation::run() {
    try {
        std::unique_lock lock(mutex_);
        while (true) {
            arrived_.wait_for(lock, std::chrono::milliseconds(100), [this] { return !messages_.empty() || ended_; });
            if (cancel_.cancelled() && !stopped) {
                child_.terminate();  // the child, and every program it started (they are in its job)
                stopped = true;
            }
            while (!messages_.empty()) {
                const std::string text = std::move(messages_.front());
                messages_.pop_front();
                lock.unlock();
                take(text);
                lock.lock();
            }
            if (ended_) {
                break;
            }
            end_if_answered_long_ago();
        }
    } catch (...) {
        child_.terminate();  // on_message threw: the child must not outlive the run
        reader_.join();
        throw;
    }
    reader_.join();
}

// The reader's thread: each message line the child writes, until its output
// ends.
void ChildConversation::read() {
    while (const std::optional<std::string> line = child_.read_line()) {
        // Looked for anywhere in the line: a library may have written text
        // without ending its line.
        const std::size_t mark = line->find(message_mark);
        if (mark != std::string::npos) {
            const std::lock_guard lock(mutex_);
            messages_.push_back(line->substr(mark + message_mark.size()));
            arrived_.notify_one();
        }
    }
    const std::lock_guard lock(mutex_);
    ended_ = true;
    arrived_.notify_one();
}

// One message of the child's: its result or its error kept, a line of its
// log written to this app's under its own name, anything else handed to
// on_message (not once Cancel stopped it).
void ChildConversation::take(const std::string& text) {
    const nlohmann::json message = nlohmann::json::parse(text, nullptr, false);
    const bool answer = message.is_object() && (message.contains("result") || message.contains("error"));
    if (answer) {
        // Its work is done and the run waits for it to end: an Idle run's
        // child (the command line's, under nice) would otherwise end behind
        // every busier program, 2.5 to 19 s a child on a loaded PC.
        child_.end_at_normal_priority();
    }
    if (message.is_object() && message.contains("result")) {
        result = message["result"];
    } else if (message.is_object() && message.contains("error")) {
        failure = message["error"].is_string() ? message["error"].get<std::string>() : message["error"].dump();
        size_changed = message.value("size_changed", false);
        film_grain_refused = message.value("film_grain_refused", false);
        decode_failed = message.value("decode_failed", false);
        if (const auto memory = message.find("memory_short"); memory != message.end() && memory->is_boolean()) {
            memory_short_on_gpu = memory->get<bool>();
        }
        if (const auto video = message.find("changed_video"); video != message.end() && video->is_string()) {
            changed_video = platform::path_from_text(video->get<std::string>());
        }
        if (const auto size = message.find("changed_size"); size != message.end() && size->is_array()) {
            changed_size = size->get<std::pair<int, int>>();
        }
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

// Ends a child that has answered and not ended within answered_wait.
void ChildConversation::end_if_answered_long_ago() {
    if (!(result || failure) || ended_after_answer) {
        return;
    }
    const auto now = std::chrono::steady_clock::now();
    if (!answered_) {
        answered_ = now;
    } else if (now - *answered_ >= answered_wait) {
        child_.terminate();  // its answer is here; it and what it started go
        ended_after_answer = true;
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

// A child started ahead of its pass, waiting on a pipe of its own for its task's name and its folder. The folder
// is made by the pass that takes it: a command ended at once before its run (Ctrl+C during the reads), which ends
// the child with it, leaves none behind. The run holds the child (Cancel ends it, Pause holds it) until its pass
// takes it.
struct WaitingChild {
    WaitingChild(ChildWarmUp warm_up, const CancelToken& run)
        : pipe_path(platform::OutboundPipe::unique_path("task")),
          pipe(pipe_path, task_pipe_bytes),
          child(platform::ChildProcess::start({platform::path_text(*program()), std::string(isolated_argument),
                                               std::string(waiting_task), warm_up_word(warm_up), pipe_path})) {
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

// Talks with `child`, which works in `folder`, until it ends: its result (`on_files` given its files first), or
// what it threw. Nothing where it was started ahead (`ahead`) and ended before it took its task (its warm-up
// crashed): its pass then starts one of its own. A pass's first progress starts the next pass's child
// (ChildrenAhead): while this one scores, so that two never load the GPU's drivers at once.
std::optional<nlohmann::json> converse(platform::ChildProcess& child, const std::filesystem::path& folder,
                                       std::string_view task, std::string_view what,
                                       const std::function<void(const nlohmann::json&)>& on_message,
                                       const CancelToken& cancel, const IsolatedFiles& on_files, bool ahead) {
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
    // Pause holds the child and every program it started (they are in its
    // job), so the work in it waits whatever it is doing.
    const CancelToken::Attached attached = cancel.attach(child);
    ChildConversation conversation(child, is_pass_task(task) ? on_pass_message : on_message, cancel);
    conversation.run();
    const int exit_code = child.wait();
    platform::OutboundPipe::remove_left_by(child.process_id());  // a Cancel's kill left them
    if (conversation.ended_after_answer) {
        app_log::write(app_log::Level::warning, "vml.isolated",
                       std::string(what) + " did not end within " + std::to_string(answered_wait.count()) +
                           " s of its answer, and was ended");
    }
    if (conversation.stopped || cancel.cancelled()) {
        throw Cancelled();
    }
    if (conversation.failure) {
        if (conversation.size_changed) {
            throw VideoSizeChanged(*conversation.failure, conversation.changed_video, conversation.changed_size);
        }
        if (conversation.film_grain_refused) {
            throw FilmGrainRefusal(*conversation.failure, conversation.decode_failed);
        }
        if (conversation.memory_short_on_gpu) {
            throw MemoryShort({*conversation.memory_short_on_gpu, *conversation.failure});
        }
        throw std::runtime_error(*conversation.failure);
    }
    if (!conversation.result) {
        if (ahead && !conversation.started) {
            app_log::write(app_log::Level::warning, "vml.isolated",
                           "A process started ahead of its pass ended before it took its task (" +
                               describe_exit_code(exit_code) + "); the pass starts its own");
            return std::nullopt;
        }
        IsolatedCrashError crash(std::string(what), exit_code);
        if (const std::optional<std::string> report = platform::read_file(folder / crash_report_name);
            report && !report->empty()) {
            app_log::write(app_log::Level::error, "vml.isolated",
                           std::string(crash.what()) + "; its stack at the crash:\n" + *report);
        }
        throw crash;
    }
    if (on_files) {
        on_files(*conversation.result, folder);
    }
    return std::move(conversation.result);
}

}  // namespace

nlohmann::json run_isolated(std::string_view task, std::string_view what, const nlohmann::json& request,
                            const std::function<void(const nlohmann::json&)>& on_message, const CancelToken& cancel,
                            const IsolatedFiles& on_files) {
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
    const ChildFolder folder;  // outlives a child started ahead that failed (its files may be here)
    const std::filesystem::path request_file = write_request(folder.path(), sent, what);
    if (is_pass_task(task)) {
        if (const std::unique_ptr<WaitingChild> waiting = take_child_ahead()) {
            waiting->run_hold.reset();  // the pass's own hold follows
            if (hand_over(*waiting, task, folder.path(), cancel)) {
                if (std::optional<nlohmann::json> result = converse(waiting->child, folder.path(), task, what,
                                                                    on_message, cancel, on_files, true)) {
                    return std::move(*result);
                }
            }
            cancel.throw_if_cancelled();
            // Its crash report, if it left one, is not the next child's.
            std::error_code ignored;
            std::filesystem::remove(folder.path() / crash_report_name, ignored);
        }
    }
    // In this process's working folder, as the Python app's child is: a
    // video named by a relative path is found there (the child finds its own
    // files by the request's path).
    platform::ChildProcess child = platform::ChildProcess::start(
        {platform::path_text(*program()), std::string(isolated_argument), std::string(task),
         platform::path_text(request_file)});
    return *converse(child, folder.path(), task, what, on_message, cancel, on_files, false);
}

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

int run_task(std::string_view task, const std::filesystem::path& request_file);

}  // namespace

int run_isolated_task(std::string_view task, const std::filesystem::path& request_file) {
    become_child();
    report_crashes_into(request_file.parent_path());
    return run_task(task, request_file);
}

int run_waiting_task(std::string_view warm_up_argument, const std::string& pipe_path) {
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
    return run_task(task, files / request_name);
}

namespace {

int run_task(std::string_view task, const std::filesystem::path& request_file) {
    int exit_code = 0;
    try {
        std::ifstream file(request_file, std::ios::binary);
        const nlohmann::json request = nlohmann::json::parse(file);
        if (request.value("range_seek_off", false) && !range_seek_turned_off()) {
            turn_off_range_seek("its parent process turned them off");
        }
        // Its parent's answers to whether the videos repeat timestamps (timestamps_repeat_json): not asked again.
        if (const auto repeats = request.find("timestamps_repeat");
            repeats != request.end() && repeats->is_object() && request.contains("source") &&
            request.contains("distorted")) {
            for (const char* side : {"source", "distorted"}) {
                if (const auto answer = repeats->find(side); answer != repeats->end() && answer->is_boolean()) {
                    note_timestamps_repeat(platform::path_from_text(request[side].value("path", "")),
                                           answer->get<bool>());
                }
            }
        }
        // Its parent's proofs of the videos' seeks (range_proofs_of): not made again.
        if (const auto proofs = request.find("range_proofs"); proofs != request.end()) {
            take_range_proofs(*proofs);
        }
        // Its parent's note that the app's decoders can't take the pair (app_decoding_refused): FFmpeg at once.
        if (request.value("app_decoding_refused", false) && request.contains("source") &&
            request.contains("distorted")) {
            note_app_decoding_refused(platform::path_from_text(request["source"].value("path", "")),
                                      platform::path_from_text(request["distorted"].value("path", "")));
        }
        nlohmann::json result;
        if (task == "vulkan-probe") {
            const VulkanProbe probe = probe_vulkan();
            result = {{"available", probe.available},
                      {"device", probe.device ? nlohmann::json(*probe.device) : nlohmann::json(nullptr)},
                      {"text", probe.text},
                      {"failed", probe.failed}};
        } else if (task == "vmaf-v1-probe") {
            const V1Probe probe = probe_v1();
            result = {{"available", probe.available}, {"text", probe.text}, {"failed", probe.failed}};
        } else if (task == "cuda-probe") {
            const CudaProbe probe = probe_cuda();
            result = {{"available", probe.available}, {"text", probe.text}};
        } else if (task == "cpu-perceptual") {
            result = cpu_perceptual_task(request, request_file.parent_path());
        } else if (task == "vship-pass") {
            result = vship_pass_task(request, request_file.parent_path());
        } else if (task == "av2-probe") {
            result = av2_probe_task(request);
        } else if (task == "gpu-kind") {
            const std::optional<bool> small = chosen_gpu_small_integrated();
            result = {{"available", small.has_value()}, {"small_integrated", small.value_or(false)}};
        } else if (task == "nvdec-probe") {
            result = {{"h264_10bit", nvidia_decodes_10bit_h264()}};
        } else if (task == "vship-probe") {
            SkippedGpus skipped;
            for (const nlohmann::json& skip : request.value("skip", nlohmann::json::array())) {
                skipped.emplace_back(skip.at(0).get<int>(), skip.at(1).get<std::string>());
            }
            result = vship_probe_result(probe_vship_device(
                vship_build_from(request.value("vship_build", std::string())), skipped,
                [](int gpu_id, const std::string& name) { send_isolated_message({{"checking", {gpu_id, name}}}); }));
        } else if (task == "gpu-run" || task == "cpu-metrics") {
            result = scoring_task(request, request_file.parent_path());
        } else if (task == "grain-feed") {
            result = picture_feed_task(request, [](const nlohmann::json& message) { send_isolated_message(message); });
        } else if (task == "process-id") {
            // For the window's self-test: that a process of its own starts.
            result = platform::process_id();
        } else if (task == "test-echo") {
            // For the tests of run_isolated: two messages, a file (the
            // request's text, then the folder the child works in), and the
            // request back as the result.
            send_isolated_message({{"progress", {1, 2, 3.5}}});
            send_isolated_message({{"status", "on its way"}});
            std::ofstream(request_file.parent_path() / "echo.txt", std::ios::binary)
                << request.value("file", "") << "\n"
                << platform::path_text(std::filesystem::current_path());
            result = request;
        } else if (task == "test-film-grain-refusal") {
            // For the tests: a FilmGrainRefusal, which comes back as one, with whether decoding failed.
            throw FilmGrainRefusal(request.value("message", ""), request.value("decode_failed", false));
        } else if (task == "test-fault") {
            // For the tests: a real crash, which the process reports before
            // it ends: an access violation on Windows, an abort elsewhere
            // (AddressSanitizer keeps SIGSEGV to itself, not SIGABRT).
#ifdef _WIN32
            volatile int* nowhere = nullptr;
            *nowhere = 1;
#else
            std::abort();
#endif
        } else if (task == "test-hold") {
            // For the tests: a program this one starts holds a file in this
            // one's folder open, as FFmpeg holds its timestamps, and this
            // waits to be cancelled.
            const std::filesystem::path folder = request_file.parent_path();
            const std::filesystem::path hold_request = folder / "hold.json";
            std::ofstream(hold_request, std::ios::binary)
                << nlohmann::json{{"file", platform::path_text(folder / "held.txt")}}.dump();
            platform::ChildProcess holder = platform::ChildProcess::start(
                {platform::path_text(platform::executable_path()), std::string(isolated_argument), "test-hold-file",
                 platform::path_text(hold_request)});
            holder.read_line();  // the file is open
            send_isolated_message({{"waiting", true}, {"folder", platform::path_text(folder)}});
            std::this_thread::sleep_for(std::chrono::minutes(1));
        } else if (task == "test-hold-file") {
            // For the tests: holds the request's file open.
            const std::ofstream held(platform::path_from_text(request.at("file").get<std::string>()),
                                     std::ios::binary);
            send_isolated_message({{"holding", true}});
            std::this_thread::sleep_for(std::chrono::minutes(1));
        } else {
            throw std::invalid_argument("there is no task " + std::string(task));
        }
        // The seeks' proofs it made, for its parent's later passes: before its result, after which it is ended.
        if (const std::vector<std::filesystem::path> videos = request_videos(request); !videos.empty()) {
            send_isolated_message({{"range_proofs", range_proofs_json(range_proofs_of(videos))}});
        }
        send_isolated_message({{"result", result}});
    } catch (const VideoSizeChanged& error) {
        nlohmann::json message = {{"error", error.what()}, {"size_changed", true}};
        if (error.video()) {
            message["changed_video"] = platform::path_text(*error.video());
        }
        if (error.new_size()) {
            message["changed_size"] = *error.new_size();
        }
        send_isolated_message(message);
        exit_code = 1;
    } catch (const FilmGrainRefusal& error) {
        send_isolated_message(
            {{"error", error.what()}, {"film_grain_refused", true}, {"decode_failed", error.decode_failed()}});
        exit_code = 1;
    } catch (const MemoryShort& error) {
        send_isolated_message({{"error", error.what()}, {"memory_short", error.gpu()}});
        exit_code = 1;
    } catch (const std::exception& error) {
        send_isolated_message({{"error", error.what()}});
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
