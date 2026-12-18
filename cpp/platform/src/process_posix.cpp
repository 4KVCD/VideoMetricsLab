// POSIX ChildProcess implementation via posix_spawnp.
// Each child runs in its own process group so terminate() kills its entire
// subtree (unless start_programs_in_this_group() was called in an isolated
// worker). A helper `/bin/sh` reaper watches a pipe from this process and
// SIGKILLs all active process groups if this process dies unexpectedly,
// matching Windows Job Object KILL_ON_JOB_CLOSE semantics.
#include "vml/platform/process.h"

#include <fcntl.h>
#include <signal.h>
#include <spawn.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <map>
#include <mutex>
#include <string>
#include <thread>
#include <utility>

#include "error_lines.h"
#include "pipes_posix.h"
#include "read_ahead.h"

extern char** environ;

namespace vml::platform {

namespace {

[[noreturn]] void fail(const std::string& what, int error = errno) {
    throw ProcessError(what + " (" + std::strerror(error) + ")");
}

// RAII wrapper for a POSIX file descriptor.
class Descriptor {
public:
    Descriptor() = default;
    explicit Descriptor(int fd) : fd_(fd) {}
    Descriptor(Descriptor&& other) noexcept : fd_(std::exchange(other.fd_, -1)) {}
    Descriptor& operator=(Descriptor&& other) noexcept {
        if (this != &other) {
            reset(std::exchange(other.fd_, -1));
        }
        return *this;
    }
    ~Descriptor() { reset(); }

    int get() const { return fd_; }
    void reset(int fd = -1) {
        if (fd_ >= 0) {
            close(fd_);
        }
        fd_ = fd;
    }

private:
    int fd_ = -1;
};

struct Pipe {
    Descriptor read;
    Descriptor write;
};

// Creates a private FD_CLOEXEC pipe; child inheritance is configured explicitly during spawn.
Pipe make_pipe() {
    int ends[2];
    if (!make_private_pipe(ends)) {
        fail("a pipe could not be made");
    }
    return Pipe{Descriptor(ends[0]), Descriptor(ends[1])};
}

// If true, spawned children join this process's group (start_programs_in_this_group()).
std::atomic<bool> programs_in_this_group{false};

// POSIX sh reaper script: reads "+<pgid>" / "-<pgid>" lines from stdin and
// SIGKILLs all remaining process groups when stdin hits EOF (parent exited/crashed).
// Ignores HUP/INT/TERM/PIPE so only stdin EOF triggers teardown.
constexpr const char* reaper_script =
    "trap '' HUP INT TERM PIPE; groups=; "
    "while IFS= read -r line; do case $line in "
    "+*) groups=\"$groups ${line#+}\";; "
    "-*) rest=; for g in $groups; do [ \"$g\" = \"${line#-}\" ] || rest=\"$rest $g\"; done; groups=$rest;; "
    "esac; done; "
    "for g in $groups; do kill -s KILL -- \"-$g\" 2>/dev/null; done";

// Process-wide reaper handle: `input` stays open until process exit so EOF
// signals parent death. Intentionally leaked so late ChildProcess destructors
// during shutdown can still unregister groups.
struct Reaper {
    int input = -1;
    pid_t id = -1;
};
Reaper& reaper() {
    static Reaper* const made = new Reaper;
    return *made;
}

// Spawns the reaper shell once; if `/bin/sh` fails, children still run without it.
void start_reaper() {
    // Keep both ends FD_CLOEXEC so no child holds the write end open after we exit.
    int ends[2];
    if (!make_private_pipe(ends)) {
        return;
    }
    // Non-blocking + EPIPE so a stalled/dead reaper never blocks or kills us.
    fcntl(ends[1], F_SETFL, fcntl(ends[1], F_GETFL) | O_NONBLOCK);
    fail_writes_without_reader(ends[1]);
    posix_spawn_file_actions_t actions;
    posix_spawn_file_actions_init(&actions);
    posix_spawn_file_actions_adddup2(&actions, ends[0], STDIN_FILENO);
    posix_spawn_file_actions_addopen(&actions, STDOUT_FILENO, "/dev/null", O_WRONLY, 0);
    posix_spawn_file_actions_addopen(&actions, STDERR_FILENO, "/dev/null", O_WRONLY, 0);
    // Close all other fds and place the reaper in its own process group so
    // terminal Ctrl+C or child group kills do not hit it.
    short flags = POSIX_SPAWN_SETPGROUP;
#ifdef __APPLE__
    flags |= POSIX_SPAWN_CLOEXEC_DEFAULT;
#elif defined(__GLIBC__) && (__GLIBC__ > 2 || (__GLIBC__ == 2 && __GLIBC_MINOR__ >= 34))
    posix_spawn_file_actions_addclosefrom_np(&actions, STDERR_FILENO + 1);
#endif
    posix_spawnattr_t attributes;
    posix_spawnattr_init(&attributes);
    posix_spawnattr_setflags(&attributes, flags);
    posix_spawnattr_setpgroup(&attributes, 0);
    char shell[] = "/bin/sh";
    char option[] = "-c";
    char* argv[] = {shell, option, const_cast<char*>(reaper_script), nullptr};  // posix_spawn does not modify argv.
    pid_t id = -1;
    const int spawned = posix_spawn(&id, shell, &actions, &attributes, argv, environ);
    posix_spawn_file_actions_destroy(&actions);
    posix_spawnattr_destroy(&attributes);
    close(ends[0]);
    if (spawned != 0) {
        close(ends[1]);
        return;
    }
    reaper().input = ends[1];
    reaper().id = id;
}

// Notifies the reaper that process group `id` started ('+') or ended ('-').
// Must be called with running_mutex() held to preserve ordering. If a write
// fails or is partial, kills the reaper so it cannot later kill a recycled PGID.
void tell_reaper(char what, pid_t id) {
    Reaper& known = reaper();
    if (known.input < 0) {
        return;
    }
    const std::string line = what + std::to_string(id) + "\n";  // < PIPE_BUF: atomic write.
    ssize_t written = -1;
    do {
        written = ::write(known.input, line.data(), line.size());
    } while (written < 0 && errno == EINTR);
    if (written != static_cast<ssize_t>(line.size())) {
        kill(known.id, SIGKILL);  // Keep unreaped so its PID is not recycled.
        known.input = -1;         // Keep pipe open so EOF does not trigger kills before SIGKILL lands.
    }
}

// Returns true if waitid() reported actual termination (not SIGSTOP, which
// macOS waitid can report even with WEXITED).
bool exited(const siginfo_t& info) {
    return info.si_code == CLD_EXITED || info.si_code == CLD_KILLED || info.si_code == CLD_DUMPED;
}

// Tracks live child PIDs -> own_group flag for end_programs_now(). Intentionally
// leaked so detached threads reaping children during shutdown remain safe.
std::mutex& running_mutex() {
    static std::mutex* const mutex = new std::mutex;
    return *mutex;
}
std::map<pid_t, bool>& running_programs() {
    static std::map<pid_t, bool>* const running = new std::map<pid_t, bool>;
    return *running;
}

// Converts waitpid status to a single int: exit code (>= 0) or -signal (< 0).
int exit_code_of(int status) {
    if (WIFEXITED(status)) {
        return WEXITSTATUS(status);
    }
    if (WIFSIGNALED(status)) {
        return -WTERMSIG(status);
    }
    return -1;
}

}  // namespace

struct ChildProcess::State {
    pid_t id = -1;
    bool own_group = true;  // True when child leads its own process group.
    std::mutex wait_mutex;
    bool ended = false;
    int exit_code = -1;
    // Reference-counted suspend() state, guarded by `hold_mutex`.
    std::mutex hold_mutex;
    int holds = 0;
    bool stopped = false;
    // Write end of stop_by_input stdin pipe and ask_to_stop() timestamp (guarded by hold_mutex).
    Descriptor stop_input;
    bool asked = false;
    std::chrono::steady_clock::time_point asked_time;
    Descriptor output;
    std::string unread;
    bool output_ended = false;
    int output_error = 0;  // errno from failed stdout read (0 on clean EOF).

    std::thread error_reader;
    std::mutex error_mutex;
    std::condition_variable error_ended_signal;
    std::string error_text;
    bool error_ended = false;

    // Reaps the child if it has exited (blocking until exit if `block` is true).
    // Uses waitid(WNOWAIT) before reaping so orphaned grandchildren in the same
    // process group can be SIGKILLed while the leader's PID/PGID cannot be recycled.
    // Releases wait_mutex while blocking so suspend()/resume()/terminate() can proceed.
    bool reap(bool block) {
        std::unique_lock lock(wait_mutex);
        while (true) {
            if (ended) {
                return true;
            }
            siginfo_t info{};
            int waited = 0;
            do {
                waited = waitid(P_PID, static_cast<id_t>(id), &info, WEXITED | WNOWAIT | WNOHANG);
            } while (waited < 0 && errno == EINTR);
            if (waited == 0 && info.si_pid == id && exited(info)) {
                finish(true, block);
                return ended;
            }
            if (waited < 0) {
                finish(false, block);  // Fall back to waitpid if waitid fails.
                return ended;
            }
            if (!block) {
                return false;  // Still running or SIGSTOPped.
            }
            lock.unlock();
            info = siginfo_t{};
            do {
                waited = waitid(P_PID, static_cast<id_t>(id), &info, WEXITED | WNOWAIT);
            } while (waited < 0 && errno == EINTR);
            if (waited == 0 && info.si_pid == id && !exited(info)) {
                std::this_thread::sleep_for(std::chrono::milliseconds(10));  // macOS waitid returned for SIGSTOP.
            }
            lock.lock();  // Re-check `ended` in case another thread reaped it.
        }
    }

    // Kills remaining process-group members, notifies the reaper, and reaps the
    // child with waitpid() (caller must hold wait_mutex).
    void finish(bool seen, bool block) {
        if (seen && own_group) {
            kill(-id, SIGKILL);
            const std::lock_guard running_lock(running_mutex());
            tell_reaper('-', id);
        }
        int status = 0;
        const int options = seen || block ? 0 : WNOHANG;
        pid_t done = waitpid(id, &status, options);
        while (done < 0 && errno == EINTR) {  // Retry if interrupted by a signal (e.g. Ctrl+C).
            done = waitpid(id, &status, options);
        }
        if (done == id || (done < 0 && errno == ECHILD)) {
            // ECHILD: already reaped externally; no longer safe to signal.
            ended = true;
            exit_code = done == id ? exit_code_of(status) : -1;
            const std::lock_guard running_lock(running_mutex());
            running_programs().erase(id);
            if (!seen && own_group) {
                tell_reaper('-', id);  // Unregister now that we know the child exited.
            }
        }
    }

    // Sends `signal` to the child's process group (or PID if not own_group) while
    // unreaped so the PID/PGID cannot have been recycled. Returns false if already reaped.
    bool signal_group(int signal) {
        const std::lock_guard lock(wait_mutex);
        if (ended) {
            return false;
        }
        kill(own_group ? -id : id, signal);
        return true;
    }

    ~State() {
        signal_group(SIGKILL);
        reap(true);
        if (error_reader.joinable()) {
            error_reader.join();
        }
    }
};

ChildProcess ChildProcess::start(const std::vector<std::string>& arguments, const ProcessOptions& options) {
    // Always close this process's copies of inherited_descriptors on return (success or throw).
    const struct InheritedDescriptors {
        const std::vector<int>& descriptors;
        ~InheritedDescriptors() {
            for (const int descriptor : descriptors) {
                ::close(descriptor);
            }
        }
    } closed_at_the_end{options.inherited_descriptors};
    if (arguments.empty()) {
        throw ProcessError("no program to start");
    }
    Pipe output = make_pipe();
    Pipe error = make_pipe();
#ifdef F_SETPIPE_SZ
    if (options.output_pipe_bytes > 0) {  // Best-effort pipe resize on Linux (clamped/rejected above pipe-max-size).
        const std::size_t bytes = std::min<std::size_t>(options.output_pipe_bytes, 1u << 30);
        fcntl(output.write.get(), F_SETPIPE_SZ, static_cast<int>(bytes));
    }
#endif

    // Optional stdin pipe for ask_to_stop(): non-blocking + EPIPE on write end.
    std::optional<Pipe> stop;
    if (options.stop_by_input) {
        stop = make_pipe();
        fcntl(stop->write.get(), F_SETFL, fcntl(stop->write.get(), F_GETFL) | O_NONBLOCK);
        fail_writes_without_reader(stop->write.get());
    }

    posix_spawn_file_actions_t actions;
    posix_spawn_file_actions_init(&actions);
    if (stop) {
        posix_spawn_file_actions_adddup2(&actions, stop->read.get(), STDIN_FILENO);
    } else {
        posix_spawn_file_actions_addopen(&actions, STDIN_FILENO, "/dev/null", O_RDONLY, 0);
    }
    posix_spawn_file_actions_adddup2(&actions, output.write.get(), STDOUT_FILENO);
    posix_spawn_file_actions_adddup2(&actions, error.write.get(), STDERR_FILENO);
    const std::string folder = options.working_directory.string();
    if (!folder.empty()) {
        posix_spawn_file_actions_addchdir_np(&actions, folder.c_str());
    }
    // Close all unrelated file descriptors in the child so it cannot hold
    // another child's pipes open. Place it in its own process group unless
    // start_programs_in_this_group() was enabled.
    const bool own_group = !programs_in_this_group.load();
    if (own_group) {
        static std::once_flag started;
        std::call_once(started, [] { start_reaper(); });
    }
    short flags = own_group ? POSIX_SPAWN_SETPGROUP : 0;
#ifdef __APPLE__
    flags |= POSIX_SPAWN_CLOEXEC_DEFAULT;
    for (const int descriptor : options.inherited_descriptors) {
        posix_spawn_file_actions_addinherit_np(&actions, descriptor);
    }
#else
    // File actions execute in order: close every fd except inherited_descriptors,
    // then dup2 each inherited fd onto itself to clear FD_CLOEXEC.
    std::vector<int> inherited = options.inherited_descriptors;
    std::sort(inherited.begin(), inherited.end());
#if defined(__GLIBC__) && (__GLIBC__ > 2 || (__GLIBC__ == 2 && __GLIBC_MINOR__ >= 34))
    int next_to_close = STDERR_FILENO + 1;
    for (const int descriptor : inherited) {
        for (; next_to_close < descriptor; ++next_to_close) {
            posix_spawn_file_actions_addclose(&actions, next_to_close);
        }
        next_to_close = descriptor + 1;
    }
    posix_spawn_file_actions_addclosefrom_np(&actions, next_to_close);
#endif
    for (const int descriptor : inherited) {
        posix_spawn_file_actions_adddup2(&actions, descriptor, descriptor);
    }
#endif
    posix_spawnattr_t attributes;
    posix_spawnattr_init(&attributes);
    // Restore default SIGPIPE handling in the child (ignored signals are inherited
    // across exec, which would stop the child from exiting on broken pipe).
    sigset_t defaults;
    sigemptyset(&defaults);
    sigaddset(&defaults, SIGPIPE);
    posix_spawnattr_setsigdefault(&attributes, &defaults);
    flags |= POSIX_SPAWN_SETSIGDEF;
    posix_spawnattr_setflags(&attributes, flags);
    posix_spawnattr_setpgroup(&attributes, 0);

    std::vector<char*> argv;
    for (const std::string& argument : arguments) {
        argv.push_back(const_cast<char*>(argument.c_str()));
    }
    argv.push_back(nullptr);
    pid_t id = -1;
    // Safe to pass `environ` because this process never mutates env vars after startup (vml/process_start.h).
    const int spawned = posix_spawnp(&id, argv.front(), &actions, &attributes, argv.data(), environ);
    posix_spawn_file_actions_destroy(&actions);
    posix_spawnattr_destroy(&attributes);
    if (spawned == ENOENT) {
        throw ProgramNotFound("could not start " + arguments.front() + " (" + std::strerror(spawned) + ")");
    }
    if (spawned != 0) {
        fail("could not start " + arguments.front(), spawned);
    }

    auto state = std::make_unique<State>();
    state->id = id;
    state->own_group = own_group;
    {
        const std::lock_guard running_lock(running_mutex());
        running_programs()[id] = own_group;
        if (own_group) {
            tell_reaper('+', id);
        }
    }
    // Close the child-side pipe ends in the parent so readers observe EOF when the child exits.
    output.write.reset();
    error.write.reset();
    if (stop) {
        stop->read.reset();
        state->stop_input = std::move(stop->write);
    }
    state->output = std::move(output.read);
    state->error_reader = std::thread([raw = state.get(), pipe = std::move(error.read),
                                       lines = ErrorLines(options.on_error_line)]() mutable {
        char buffer[4096];
        ssize_t count = 0;
        while ((count = ::read(pipe.get(), buffer, sizeof buffer)) > 0 || (count < 0 && errno == EINTR)) {
            if (count > 0) {
                const std::string_view written(buffer, static_cast<std::size_t>(count));
                lines.add(written);
                const std::lock_guard lock(raw->error_mutex);
                keep_error_tail(raw->error_text, written);
            }
        }
        lines.finish();
        const std::lock_guard lock(raw->error_mutex);
        raw->error_ended = true;
        raw->error_ended_signal.notify_all();
    });
    return ChildProcess(std::move(state));
}

ChildProcess::ChildProcess(std::unique_ptr<State> state) : state_(std::move(state)) {}
ChildProcess::ChildProcess(ChildProcess&&) noexcept = default;
ChildProcess& ChildProcess::operator=(ChildProcess&&) noexcept = default;
ChildProcess::~ChildProcess() = default;

std::optional<std::string> ChildProcess::read_line() {
    while (true) {
        if (std::optional<std::string> line = take_line(state_->unread)) {
            return line;
        }
        if (state_->output_ended) {
            if (state_->unread.empty()) {
                return std::nullopt;
            }
            return std::exchange(state_->unread, std::string());
        }
        char buffer[4096];
        const ssize_t count = ::read(state_->output.get(), buffer, sizeof buffer);
        if (count > 0) {
            state_->unread.append(buffer, static_cast<std::size_t>(count));
        } else if (count == 0 || errno != EINTR) {
            state_->output_ended = true;
            state_->output_error = count == 0 ? 0 : errno;
        }
    }
}

std::size_t ChildProcess::read(void* into, std::size_t bytes) {
    if (bytes == 0) {
        return 0;
    }
    if (!state_->unread.empty()) {  // Drain bytes buffered by an earlier read_line().
        return take_bytes(state_->unread, into, bytes);
    }
    while (!state_->output_ended) {
        const ssize_t count = ::read(state_->output.get(), into, bytes);
        if (count > 0) {
            return static_cast<std::size_t>(count);
        }
        if (count == 0 || errno != EINTR) {
            state_->output_ended = true;
            state_->output_error = count == 0 ? 0 : errno;
        }
    }
    return 0;
}

int ChildProcess::output_error() const { return state_->output_error; }

std::string exit_code_text(int exit_code) { return std::to_string(exit_code); }

int ChildProcess::wait_untold() {
    state_->reap(true);
    return state_->exit_code;
}

bool ChildProcess::wait_for(std::chrono::milliseconds timeout) {
    const auto start = std::chrono::steady_clock::now();
    while (!state_->reap(false)) {
        const auto waited = std::chrono::steady_clock::now() - start;
        if (waited >= timeout) {
            return false;
        }
        // Poll every 1 ms for the first 20 ms (most ffprobe calls exit right after stdout EOF), then 10 ms.
        std::this_thread::sleep_for(std::chrono::milliseconds(waited < std::chrono::milliseconds(20) ? 1 : 10));
    }
    return true;
}

void ChildProcess::terminate() { state_->signal_group(SIGKILL); }

bool ChildProcess::ask_to_stop() {
    const std::lock_guard lock(state_->hold_mutex);
    if (state_->asked) {
        return true;
    }
    if (state_->stop_input.get() < 0) {
        return false;
    }
    state_->asked = true;
    state_->asked_time = std::chrono::steady_clock::now();
    // Release all suspend holds so the child can wake up and read the stop signal.
    if (state_->stopped) {
        state_->signal_group(SIGCONT);
    }
    state_->stopped = false;
    state_->holds = 0;
    // Write a byte before closing so the child wakes up even if another fd copy delayed EOF.
    static constexpr char line[] = "stop\n";
    ssize_t written = 0;
    do {
        written = ::write(state_->stop_input.get(), line, sizeof line - 1);
    } while (written < 0 && errno == EINTR);
    state_->stop_input.reset();
    return true;
}

std::optional<std::chrono::steady_clock::time_point> ChildProcess::asked_at() const {
    const std::lock_guard lock(state_->hold_mutex);
    return state_->asked ? std::optional(state_->asked_time) : std::nullopt;
}

void ChildProcess::suspend() {
    // Re-send SIGSTOP on nested holds so newly spawned group members are also stopped.
    const std::lock_guard lock(state_->hold_mutex);
    if (state_->asked) {
        return;  // Already stopping gracefully; do not freeze it.
    }
    ++state_->holds;
    if (state_->signal_group(SIGSTOP)) {
        state_->stopped = true;
    }
}

void ChildProcess::resume() {
    const std::lock_guard lock(state_->hold_mutex);
    if (state_->holds == 0 || --state_->holds > 0) {
        return;  // Not suspended, or another hold is still active.
    }
    if (state_->stopped) {
        state_->signal_group(SIGCONT);
    }
    state_->stopped = false;
}

// Raising process priority (lowering niceness) requires root privileges on POSIX.
void ChildProcess::end_at_normal_priority() {}

std::string ChildProcess::standard_error() {
    std::unique_lock lock(state_->error_mutex);
    state_->error_ended_signal.wait_for(lock, std::chrono::seconds(5), [this] { return state_->error_ended; });
    return universal_newlines(error_tail(state_->error_text));
}

int ChildProcess::process_id() const { return static_cast<int>(state_->id); }

void start_programs_in_this_group() { programs_in_this_group = true; }

void end_programs_now() {
    // Try-lock only: we are exiting immediately and a stuck thread may hold the mutex.
    std::unique_lock lock(running_mutex(), std::try_to_lock);
    for (const auto& [id, own_group] : running_programs()) {
        kill(own_group ? -id : id, SIGKILL);
    }
}

}  // namespace vml::platform
