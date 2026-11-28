#include "vml/isolated.h"

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <deque>
#include <fstream>
#include <memory>
#include <mutex>
#include <thread>
#include <utility>
#include <vector>

#include "vml/app_log.h"
#include "vml/av2_probe.h"
#include "vml/ffmpeg_run.h"
#include "vml/film_grain_scoring.h"
#include "vml/gpu_frames.h"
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

// The file in a child's folder where it reports a crash.
constexpr std::string_view crash_report_name = "crash.txt";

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
    const std::filesystem::path request_file = folder / "request.json";
    std::ofstream file(request_file, std::ios::binary);
    file << request.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace);
    if (!file) {
        throw std::runtime_error("The request of " + std::string(what) + " could not be written.");
    }
    return request_file;
}

// What a child said of one request: its result, or its error, and whether
// the error was a video's size changing (VideoSizeChanged, which the
// parent's run answers by making the run again), with the video and the new
// size where they were known.
struct ChildAnswer {
    std::optional<nlohmann::json> result;
    std::optional<std::string> failure;
    bool size_changed = false;
    std::optional<std::filesystem::path> changed_video;
    std::optional<std::pair<int, int>> changed_size;
    // Whether the error was a film grain refusal (FilmGrainRefusal), which
    // the parent's fallbacks pass on rather than trying another route.
    bool film_grain_refused = false;
    // Where the error was a pass whose metrics did not fit (MemoryShort):
    // whether in the GPU's memory, else the PC's.
    std::optional<bool> memory_short_on_gpu;
    // Whether the child, having answered, waits for another request (only
    // where its run-wide state is still a fresh process's).
    bool kept = false;
    // Whether Cancel ended it.
    bool stopped = false;

    bool answered() const { return result || failure; }
};

// The program's command line for a child: a worker, with `folder` its own.
platform::ChildProcess start_worker(const std::filesystem::path& folder) {
    platform::ProcessOptions options;
    options.input_pipe = true;  // its requests
    // In this process's working folder, as the Python app's child is: a
    // video named by a relative path is found there (the child finds its own
    // files by the request's path).
    return platform::ChildProcess::start(
        {platform::path_text(*program()), std::string(isolated_argument), "worker", platform::path_text(folder)},
        options);
}

// A child of this program's (task "worker"): it answers the requests sent
// on its standard input, one at a time, until that is closed. A thread reads
// its messages as they come, for as long as it lives; ask() hands them on
// and watches for Cancel, which the child cannot see.
class Worker {
public:
    Worker() : child_(start_worker(folder_.path())), reader_([this] { read(); }) {}
    ~Worker() { end(std::chrono::steady_clock::now() + answered_wait); }
    Worker(const Worker&) = delete;
    Worker& operator=(const Worker&) = delete;

    // Has the child run `task` with the request in `request_file`, handing
    // `on_message` its messages until its answer, its end (no answer: it
    // crashed), or Cancel, which ends it and every program it started. Pause
    // holds it and them meanwhile. Throws what on_message throws, the child
    // ended first.
    ChildAnswer ask(std::string_view task, std::string_view what, const std::filesystem::path& request_file,
                    const std::function<void(const nlohmann::json&)>& on_message, const CancelToken& cancel);

    // Ends the child: its input closed, it is given until `deadline` to end
    // by itself, then ended. Its exit code; again the same, once ended.
    int end(std::chrono::steady_clock::time_point deadline);

    // Closes the child's input, which ends it once it has answered: for
    // ending many at once (KeptWorkers), before end() waits for each.
    void close_input() { child_.close_input(); }

    // The child's report of its crash, if it wrote one.
    std::optional<std::string> crash_report() const {
        return platform::read_file(folder_.path() / crash_report_name);
    }

    const std::string& last_task() const { return task_; }
    const std::string& what() const { return what_; }

private:
    void read();
    void take(const std::string& text, ChildAnswer& answer,
              const std::function<void(const nlohmann::json&)>& on_message);
    void take_left_lines();

    ChildFolder folder_;  // its crash report
    platform::ChildProcess child_;
    std::mutex mutex_;
    std::condition_variable arrived_;
    std::deque<std::string> messages_;
    bool ended_ = false;
    std::string task_;  // its last request's
    std::string what_;
    int answers_ = 0;
    bool stopped_ = false;  // Cancel, or a failure here, ended it
    std::optional<int> exit_code_;
    std::thread reader_;  // last: it starts once the rest is set up
};

ChildAnswer Worker::ask(std::string_view task, std::string_view what, const std::filesystem::path& request_file,
                        const std::function<void(const nlohmann::json&)>& on_message, const CancelToken& cancel) {
    task_ = std::string(task);
    what_ = std::string(what);
    ChildAnswer answer;
    take_left_lines();
    const CancelToken::Attached attached = cancel.attach(child_);
    // A child that has gone gives no answer: its output has ended, as below.
    child_.write_input(nlohmann::json{{"task", task_}, {"request", platform::path_text(request_file)}}.dump(
                           -1, ' ', false, nlohmann::json::error_handler_t::replace) +
                       "\n");
    try {
        std::unique_lock lock(mutex_);
        while (!answer.answered()) {
            arrived_.wait_for(lock, std::chrono::milliseconds(100), [this] { return !messages_.empty() || ended_; });
            if (cancel.cancelled() && !answer.stopped) {
                child_.terminate();  // the child, and every program it started (they are in its job)
                answer.stopped = stopped_ = true;
            }
            while (!messages_.empty() && !answer.answered()) {
                const std::string text = std::move(messages_.front());
                messages_.pop_front();
                lock.unlock();
                take(text, answer, on_message);
                lock.lock();
            }
            if (ended_ && messages_.empty()) {
                break;
            }
        }
    } catch (...) {
        child_.terminate();  // on_message threw: the child must not outlive the run
        stopped_ = true;
        throw;
    }
    if (answer.answered()) {
        ++answers_;
    }
    return answer;
}

int Worker::end(std::chrono::steady_clock::time_point deadline) {
    if (exit_code_) {
        return *exit_code_;
    }
    // Its work is done and whoever ends it waits for it: an Idle run's child
    // (the command line's, under nice) would otherwise end behind every
    // busier program, 2.5 to 19 s a child on a loaded PC.
    child_.end_at_normal_priority();
    child_.close_input();
    const auto left = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - std::chrono::steady_clock::now());
    // One that hangs as it ends (a GPU driver unloading) would hold the run
    // for good, and its answers are all that is wanted.
    if (!child_.wait_for(std::max(left, std::chrono::milliseconds(0)))) {
        child_.terminate();  // it and what it started go
        if (answers_ > 0 && !stopped_) {
            app_log::write(app_log::Level::warning, "vml.isolated",
                           what_ + " did not end within " + std::to_string(answered_wait.count()) +
                               " s of its answer, and was ended");
        }
    }
    exit_code_ = child_.wait();
    reader_.join();
    take_left_lines();  // its last lines of log
    platform::OutboundPipe::remove_left_by(child_.process_id());  // a Cancel's kill left them
    return *exit_code_;
}

// The reader's thread: each message line the child writes, until its output
// ends.
void Worker::read() {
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
void Worker::take(const std::string& text, ChildAnswer& answer,
                  const std::function<void(const nlohmann::json&)>& on_message) {
    const nlohmann::json message = nlohmann::json::parse(text, nullptr, false);
    if (message.is_object() && message.contains("result")) {
        answer.result = message["result"];
        answer.kept = message.value("kept", false);
    } else if (message.is_object() && message.contains("error")) {
        answer.failure = message["error"].is_string() ? message["error"].get<std::string>() : message["error"].dump();
        answer.size_changed = message.value("size_changed", false);
        answer.film_grain_refused = message.value("film_grain_refused", false);
        if (const auto memory = message.find("memory_short"); memory != message.end() && memory->is_boolean()) {
            answer.memory_short_on_gpu = memory->get<bool>();
        }
        if (const auto video = message.find("changed_video"); video != message.end() && video->is_string()) {
            answer.changed_video = platform::path_from_text(video->get<std::string>());
        }
        if (const auto size = message.find("changed_size"); size != message.end() && size->is_array()) {
            answer.changed_size = size->get<std::pair<int, int>>();
        }
    } else if (message.is_object() && message.contains("log") && message["log"].is_object()) {
        const nlohmann::json& line = message["log"];
        app_log::write(line.value("level", static_cast<int>(app_log::Level::info)),
                       line.value("name", std::string("vml")), line.value("text", std::string()));
    } else if (!message.is_discarded() && !answer.stopped && on_message) {
        on_message(message);
    }
}

// The lines the child wrote between requests (after its last answer): its
// log's are written, anything else belonged to no request and is passed over.
void Worker::take_left_lines() {
    std::deque<std::string> left;
    {
        const std::lock_guard lock(mutex_);
        left.swap(messages_);
    }
    ChildAnswer none;
    none.stopped = true;  // nothing is handed on
    for (const std::string& text : left) {
        const nlohmann::json message = nlohmann::json::parse(text, nullptr, false);
        if (message.is_object() && message.contains("log")) {
            take(text, none, {});
        }
    }
}

// The kept children (KeptWorkers): those waiting for a request, each with
// when it began to wait, while at least one KeptWorkers lives; and the
// thread (the reaper) that ends those that wait longer than the limit.
struct KeptPool {
    struct Waiting {
        std::unique_ptr<Worker> worker;
        std::chrono::steady_clock::time_point since;
    };
    std::mutex mutex;
    std::condition_variable changed;  // a child kept, or the last KeptWorkers gone
    int scopes = 0;
    std::chrono::milliseconds idle_limit{0};
    std::vector<Waiting> waiting;
    // Held while the reaper starts or stops: a run that starts as the last
    // one ends must not start a reaper over the one being stopped.
    std::mutex lifetime;
    std::thread reaper;

    bool idle_too_long(const Waiting& child, std::chrono::steady_clock::time_point now) const {
        return now - child.since >= idle_limit;
    }
};

// Never destroyed: a run still going as the program ends (its reaper not
// stopped) would otherwise end it with std::terminate. Its children end with
// the program, which closes their input.
KeptPool& kept_pool() {
    static KeptPool* const pool = new KeptPool;
    return *pool;
}

// Ends `workers` side by side: all are told to end first, then each is
// waited for, until one shared deadline.
void end_workers(const std::vector<std::unique_ptr<Worker>>& workers) {
    for (const std::unique_ptr<Worker>& worker : workers) {
        worker->close_input();
    }
    const auto deadline = std::chrono::steady_clock::now() + answered_wait;
    for (const std::unique_ptr<Worker>& worker : workers) {
        worker->end(deadline);
    }
}

// The reaper's thread: ends each kept child that has waited the pool's idle
// limit unused, until the last KeptWorkers goes.
void end_idle_workers(KeptPool& pool) {
    std::unique_lock lock(pool.mutex);
    while (pool.scopes > 0) {
        const auto now = std::chrono::steady_clock::now();
        std::vector<std::unique_ptr<Worker>> idle;
        std::optional<std::chrono::steady_clock::time_point> next;  // when the next one is due
        for (auto child = pool.waiting.begin(); child != pool.waiting.end();) {
            if (pool.idle_too_long(*child, now)) {
                idle.push_back(std::move(child->worker));
                child = pool.waiting.erase(child);
            } else {
                const auto due = child->since + pool.idle_limit;
                next = next ? std::min(*next, due) : due;
                ++child;
            }
        }
        if (!idle.empty()) {
            const auto limit = std::chrono::duration_cast<std::chrono::seconds>(pool.idle_limit).count();
            lock.unlock();  // ending them takes a while; requests go on meanwhile
            for (const std::unique_ptr<Worker>& worker : idle) {
                app_log::write(app_log::Level::info, "vml.isolated",
                               "The process kept for the next " + worker->what() + " pass waited " +
                                   std::to_string(limit) + " s unused; ending it");
            }
            end_workers(idle);
            lock.lock();
        } else if (next) {
            pool.changed.wait_until(lock, *next);
        } else {
            pool.changed.wait(lock);
        }
    }
}

// A kept child for `task` (one whose last request was that task's first),
// or nothing: none waits that has not waited too long (the reaper ends
// those), none may be kept, or `kept` asks for a new one.
std::unique_ptr<Worker> take_kept_worker(std::string_view task, KeptRequest& kept) {
    KeptPool& pool = kept_pool();
    const std::lock_guard lock(pool.mutex);
    if (kept.fresh || pool.scopes == 0) {
        return nullptr;
    }
    const auto now = std::chrono::steady_clock::now();
    const auto usable = [&](const KeptPool::Waiting& child) { return !pool.idle_too_long(child, now); };
    auto chosen = std::find_if(pool.waiting.begin(), pool.waiting.end(), [&](const KeptPool::Waiting& child) {
        return usable(child) && child.worker->last_task() == task;
    });
    if (chosen == pool.waiting.end()) {
        chosen = std::find_if(pool.waiting.begin(), pool.waiting.end(), usable);
    }
    if (chosen == pool.waiting.end()) {
        return nullptr;
    }
    std::unique_ptr<Worker> worker = std::move(chosen->worker);
    pool.waiting.erase(chosen);
    return worker;
}

// Keeps `worker` waiting for the next request, where children may be kept;
// otherwise it ends.
void keep_worker(std::unique_ptr<Worker> worker) {
    KeptPool& pool = kept_pool();
    {
        const std::lock_guard lock(pool.mutex);
        if (pool.scopes > 0) {
            pool.waiting.push_back({std::move(worker), std::chrono::steady_clock::now()});
            pool.changed.notify_all();
            return;
        }
    }
    worker.reset();  // ends it, outside the lock
}

}  // namespace

KeptWorkers::KeptWorkers(std::chrono::milliseconds idle_limit) {
    KeptPool& pool = kept_pool();
    const std::lock_guard lifetime(pool.lifetime);
    const std::lock_guard lock(pool.mutex);
    if (pool.scopes++ == 0) {
        pool.idle_limit = idle_limit;
        pool.reaper = std::thread([&pool] { end_idle_workers(pool); });
    }
}

KeptWorkers::~KeptWorkers() {
    KeptPool& pool = kept_pool();
    std::vector<std::unique_ptr<Worker>> ending;
    {
        const std::lock_guard lifetime(pool.lifetime);
        {
            const std::lock_guard lock(pool.mutex);
            if (--pool.scopes > 0) {
                return;
            }
            pool.changed.notify_all();
        }
        pool.reaper.join();
        // None is kept from here on (keep_worker ends them itself).
        const std::lock_guard lock(pool.mutex);
        for (KeptPool::Waiting& child : pool.waiting) {
            ending.push_back(std::move(child.worker));
        }
        pool.waiting.clear();
    }
    end_workers(ending);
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

nlohmann::json run_isolated(std::string_view task, std::string_view what, const nlohmann::json& request,
                            const std::function<void(const nlohmann::json&)>& on_message, const CancelToken& cancel,
                            const IsolatedFiles& on_files, KeptRequest* kept) {
    cancel.throw_if_cancelled();
    if (!program()) {
        throw std::logic_error("no program to run " + std::string(what) + " in");
    }
    const ChildFolder folder;
    // A process has its own run-wide state: seeks this run turned off stay off in it.
    nlohmann::json sent = request;
    if (range_seek_turned_off()) {
        sent["range_seek_off"] = true;
    }
    const std::filesystem::path request_file = write_request(folder.path(), sent, what);
    std::unique_ptr<Worker> worker = kept ? take_kept_worker(task, *kept) : nullptr;
    if (kept) {
        kept->reused = worker != nullptr;
    }
    if (!worker) {
        worker = std::make_unique<Worker>();
    }
    const ChildAnswer answer = worker->ask(task, what, request_file, on_message, cancel);
    std::optional<int> exit_code;
    if (kept && answer.result && answer.kept && !answer.stopped && !cancel.cancelled()) {
        keep_worker(std::move(worker));
    } else {
        exit_code = worker->end(std::chrono::steady_clock::now() + answered_wait);
    }
    if (answer.stopped || cancel.cancelled()) {
        throw Cancelled();
    }
    if (answer.failure) {
        if (answer.size_changed) {
            throw VideoSizeChanged(*answer.failure, answer.changed_video, answer.changed_size);
        }
        if (answer.film_grain_refused) {
            throw FilmGrainRefusal(*answer.failure);
        }
        if (answer.memory_short_on_gpu) {
            throw MemoryShort({*answer.memory_short_on_gpu, *answer.failure});
        }
        throw std::runtime_error(*answer.failure);
    }
    if (!answer.result) {
        IsolatedCrashError crash(std::string(what), *exit_code);
        if (const std::optional<std::string> report = worker->crash_report(); report && !report->empty()) {
            app_log::write(app_log::Level::error, "vml.isolated",
                           std::string(crash.what()) + "; its stack at the crash:\n" + *report);
        }
        throw crash;
    }
    if (on_files) {
        on_files(*answer.result, folder.path());
    }
    return *answer.result;
}

void send_isolated_message(const nlohmann::json& message) {
    platform::write_text(platform::Stream::output,
                         std::string(message_mark) +
                             message.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace) + "\n");
}

namespace {

// A child's set-up, once for its process: `crash_file` is where it reports
// a crash.
void set_up_child(const std::filesystem::path& crash_file) {
    platform::crash_quietly();  // its parent reports a crash; no dialog waits for the user
    // What it starts (FFmpeg) is ended and paused with it, by its parent's
    // Cancel and Pause.
    platform::start_programs_in_this_group();
    // Where a crash happened, for the parent to put in its log: a crash ends
    // this process before it could send anything.
    platform::report_crashes_to(crash_file);
    // Its log's lines go to the app that started it, which writes them.
    app_log::forward_lines([](int level, std::string_view name, std::string_view text) {
        send_isolated_message({{"log", {{"name", std::string(name)}, {"level", level}, {"text", std::string(text)}}}});
    });
}

// How many requests this process has answered (run_worker).
int requests_answered = 0;

// The result of task `task` with the request in `request_file`; throws what
// the task throws. `seek_off_asked` says whether the request had range seeks
// turned off.
nlohmann::json task_result(std::string_view task, const std::filesystem::path& request_file, bool& seek_off_asked) {
    std::ifstream file(request_file, std::ios::binary);
    const nlohmann::json request = nlohmann::json::parse(file);
    seek_off_asked = request.value("range_seek_off", false);
    if (seek_off_asked && !range_seek_turned_off()) {
        turn_off_range_seek("its parent process turned them off");
    }
    if (task == "vulkan-probe") {
        const VulkanProbe probe = probe_vulkan();
        return {{"available", probe.available},
                {"device", probe.device ? nlohmann::json(*probe.device) : nlohmann::json(nullptr)},
                {"text", probe.text},
                {"failed", probe.failed}};
    }
    if (task == "vmaf-v1-probe") {
        const V1Probe probe = probe_v1();
        return {{"available", probe.available}, {"text", probe.text}, {"failed", probe.failed}};
    }
    if (task == "cuda-probe") {
        const CudaProbe probe = probe_cuda();
        return {{"available", probe.available}, {"text", probe.text}};
    }
    if (task == "cpu-perceptual") {
        return cpu_perceptual_task(request, request_file.parent_path());
    }
    if (task == "vship-pass") {
        return vship_pass_task(request, request_file.parent_path());
    }
    if (task == "av2-probe") {
        return av2_probe_task(request);
    }
    if (task == "nvdec-probe") {
        return {{"h264_10bit", nvidia_decodes_10bit_h264()}};
    }
    if (task == "vship-probe") {
        SkippedGpus skipped;
        for (const nlohmann::json& skip : request.value("skip", nlohmann::json::array())) {
            skipped.emplace_back(skip.at(0).get<int>(), skip.at(1).get<std::string>());
        }
        return vship_probe_result(probe_vship_device(
            vship_build_from(request.value("vship_build", std::string())), skipped,
            [](int gpu_id, const std::string& name) { send_isolated_message({{"checking", {gpu_id, name}}}); }));
    }
    if (task == "gpu-run" || task == "cpu-metrics") {
        return scoring_task(request, request_file.parent_path());
    }
    if (task == "grain-feed") {
        return picture_feed_task(request, [](const nlohmann::json& message) { send_isolated_message(message); });
    }
    if (task == "process-id") {
        // For the window's self-test, that a process of its own starts; for
        // the tests, which process answered.
        return platform::process_id();
    }
    if (task == "test-echo") {
        // For the tests of run_isolated: two messages, a file (the
        // request's text, then the folder the child works in), and the
        // request back as the result.
        send_isolated_message({{"progress", {1, 2, 3.5}}});
        send_isolated_message({{"status", "on its way"}});
        std::ofstream(request_file.parent_path() / "echo.txt", std::ios::binary)
            << request.value("file", "") << "\n"
            << platform::path_text(std::filesystem::current_path());
        return request;
    }
    if (task == "test-fault" || (task == "test-fault-when-kept" && requests_answered > 0)) {
        // For the tests: a real crash, which the process reports before
        // it ends: an access violation on Windows, an abort elsewhere
        // (AddressSanitizer keeps SIGSEGV to itself, not SIGABRT).
        // "test-fault-when-kept" crashes only in a process that has
        // answered a request before.
#ifdef _WIN32
        volatile int* nowhere = nullptr;
        *nowhere = 1;
#else
        std::abort();
#endif
    }
    if (task == "test-fault-when-kept") {
        return platform::process_id();
    }
    if (task == "test-hold") {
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
        return nullptr;
    }
    if (task == "test-hold-file") {
        // For the tests: holds the request's file open.
        const std::ofstream held(platform::path_from_text(request.at("file").get<std::string>()), std::ios::binary);
        send_isolated_message({{"holding", true}});
        std::this_thread::sleep_for(std::chrono::minutes(1));
        return nullptr;
    }
    throw std::invalid_argument("there is no task " + std::string(task));
}

// The message that answers a request: its result, or its error.
nlohmann::json answer_message(std::string_view task, const std::filesystem::path& request_file, bool& seek_off_asked) {
    try {
        return {{"result", task_result(task, request_file, seek_off_asked)}};
    } catch (const VideoSizeChanged& error) {
        nlohmann::json message = {{"error", error.what()}, {"size_changed", true}};
        if (error.video()) {
            message["changed_video"] = platform::path_text(*error.video());
        }
        if (error.new_size()) {
            message["changed_size"] = *error.new_size();
        }
        return message;
    } catch (const FilmGrainRefusal& error) {
        return {{"error", error.what()}, {"film_grain_refused", true}};
    } catch (const MemoryShort& error) {
        return {{"error", error.what()}, {"memory_short", error.gpu()}};
    } catch (const std::exception& error) {
        return {{"error", error.what()}};
    }
}

// Ends this process at once where a decoder never finished closing: its
// thread holds the driver's locks, which a normal exit, unloading every
// library in turn, could wait on forever. What the parent needs has been
// sent.
void end_if_decoders_stuck(int exit_code) {
    if (stuck_decoders() > 0) {
        platform::end_process_now(exit_code);
    }
}

// Whether this process's run-wide state is still what a new process starts
// with, after a request (`seek_off_asked`: whether it asked for range seeks
// off): not where its GPU decoding failed, vvdec-vulkan was turned off or
// seeks were refused, even where the work went on another way, or a decoder
// is stuck closing. Only then may it answer another request.
bool still_like_new(bool seek_off_asked) {
    return !gpu_decoding_distrusted() && !vvdec_turned_off() && (seek_off_asked || !range_seek_turned_off()) &&
           stuck_decoders() == 0;
}

// Task "worker": the requests on standard input, a line each ({"task",
// "request": its file}), answered one at a time until it ends, or until an
// answer leaves this process unlike a new one.
int run_worker(const std::filesystem::path& folder) {
    set_up_child(folder / crash_report_name);
    while (const std::optional<std::string> line = platform::read_input_line()) {
        const nlohmann::json order = nlohmann::json::parse(*line, nullptr, false);
        if (!order.is_object() || !order.value("task", nlohmann::json()).is_string() ||
            !order.value("request", nlohmann::json()).is_string()) {
            return 2;  // not a line of its parent's
        }
        // Each request starts from a new process's run-wide state (still
        // so: the last request left it so), and its own range_seek_off.
        trust_gpu_decoding();
        bool seek_off_asked = false;
        nlohmann::json message = answer_message(order["task"].get<std::string>(),
                                                platform::path_from_text(order["request"].get<std::string>()),
                                                seek_off_asked);
        const bool failed = message.contains("error");
        const bool kept = !failed && still_like_new(seek_off_asked);
        if (!failed) {
            message["kept"] = kept;
        }
        send_isolated_message(message);
        ++requests_answered;
        if (!kept) {
            end_if_decoders_stuck(failed ? 1 : 0);
            return failed ? 1 : 0;
        }
    }
    return 0;
}

}  // namespace

int run_isolated_task(std::string_view task, const std::filesystem::path& request_file) {
    if (task == "worker") {
        return run_worker(request_file);
    }
    // Started with a task and its request's file (the tests' test-hold-file).
    set_up_child(request_file.parent_path() / crash_report_name);
    bool seek_off_asked = false;
    const nlohmann::json message = answer_message(task, request_file, seek_off_asked);
    send_isolated_message(message);
    const int exit_code = message.contains("error") ? 1 : 0;
    end_if_decoders_stuck(exit_code);
    return exit_code;
}

}  // namespace vml
