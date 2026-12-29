// Subprocess execution (FFmpeg, ffprobe, isolated workers) and pipe I/O.
//
// Child processes launch without a console window. terminate() kills the child
// and all of its descendants (via a Windows Job Object with KILL_ON_JOB_CLOSE
// or a POSIX process group + reaper shell so children also die if this process
// crashes).
#pragma once

#include <chrono>
#include <cstddef>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace vml::platform {

#ifdef _WIN32
// Each immediate child owns a Windows job containing its descendants.
// Report the largest single job peak, never a sum of unrelated peaks.
struct ChildUsage {
    double cpu_seconds = 0;
    std::size_t largest_peak_bytes = 0;
    bool cpu_available = true;
    bool peak_available = true;
};
void measure_child_jobs(bool enable);
ChildUsage child_usage();
#endif

// Thrown when a child process cannot be started.
class ProcessError : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

// Thrown when the target executable does not exist at the resolved path.
class ProgramNotFound : public ProcessError {
public:
    using ProcessError::ProcessError;
};

// Maximum stderr tail retained per process (64 KB). Prevents unbounded memory
// growth when FFmpeg logs per-frame warnings over long videos.
inline constexpr std::size_t error_tail_bytes = 64 * 1024;

// Appends `written` to `kept`, trimming back to error_tail_bytes whenever
// `kept` reaches 2 * error_tail_bytes to amortize copies.
void keep_error_tail(std::string& kept, std::string_view written);

// Returns at most the last error_tail_bytes of `kept`, aligned to a line
// boundary unless the final line alone exceeds the limit.
std::string error_tail(const std::string& kept);

// Normalizes "\r\n" and lone "\r" line endings in `text` to "\n".
std::string universal_newlines(std::string_view text);

struct ProcessOptions {
    // Working directory for the child; empty inherits this process's cwd.
    std::filesystem::path working_directory;
    // Requested stdout pipe buffer size in bytes (0 uses OS default; capped by
    // /proc/sys/fs/pipe-max-size on Linux and ignored on macOS).
    std::size_t output_pipe_bytes = 0;
    // Optional streaming callback invoked on the stderr reader thread for each
    // complete stderr line (without trailing newline); stderr tail is still kept.
    std::function<void(std::string_view)> on_error_line = nullptr;
    // Extra POSIX file descriptors inherited under their existing fd numbers
    // (ignored on Windows). Closed in this process after spawn (or on failure)
    // so the reader sees EOF exactly when the child exits.
    std::vector<int> inherited_descriptors = {};
    // On Windows, forces NORMAL_PRIORITY_CLASS if this process runs at Idle or
    // Below Normal; no-op on POSIX (lowering niceness requires privileges).
    bool at_least_normal_priority = false;
    // Connects child stdin to a private pipe for graceful ask_to_stop()
    // signaling instead of NUL / /dev/null.
    bool stop_by_input = false;
};

// Collected result of a completed run_program() call.
struct ProcessOutput {
    int exit_code = -1;
    std::string standard_output;
    std::string standard_error;
    bool timed_out = false;  // Terminated after exceeding timeout.
    bool stopped = false;    // Terminated because the caller's `stop` callback returned true.
};

// Formats an exit code for logs/UI: unsigned 32-bit on Windows (e.g.
// 3221225477 for 0xC0000005 access violation), signed on POSIX (negative = signal).
std::string exit_code_text(int exit_code);

// Running subprocess with readable stdout and background-drained stderr.
// Destroying kills the child and all of its descendants.
class ChildProcess {
public:
    // Spawns `arguments[0]` (path or PATH lookup) with `arguments[1..]`.
    // Throws ProgramNotFound or ProcessError on failure.
    static ChildProcess start(const std::vector<std::string>& arguments, const ProcessOptions& options = {});

    ChildProcess(ChildProcess&&) noexcept;
    ChildProcess& operator=(ChildProcess&&) noexcept;
    ~ChildProcess();

    // Reads the next stdout line (without trailing \r\n or \n), or std::nullopt on EOF.
    std::optional<std::string> read_line();

    // Reads up to `bytes` of raw stdout into `into`; returns bytes read (0 on EOF/error).
    std::size_t read(void* into, std::size_t bytes);

    // Returns the OS error code if stdout ended due to a read error (0 on clean EOF).
    int output_error() const;

    // Loops read() until `bytes` are filled into `into` or stdout hits EOF.
    std::size_t read_full(void* into, std::size_t bytes);

    // Blocks until the child exits and returns its exit code (reported via blocking_call()).
    int wait();

    // Like wait(), without reporting to blocking_call() (for waits expected to
    // return immediately, e.g. after wait_for() returned true or after terminate()).
    int wait_untold();

    // Waits up to `timeout` for the child to exit; returns true if it exited.
    bool wait_for(std::chrono::milliseconds timeout);

    // Force-kills the child and every descendant process it spawned.
    void terminate();

    // Requests graceful shutdown of a child started with `stop_by_input` by
    // resuming any suspend() holds, writing a line to stdin, and closing stdin.
    // Returns true if asked (or already asked), false if `stop_by_input` was not set.
    bool ask_to_stop();
    // Timestamp of the first ask_to_stop() call, or std::nullopt if never asked.
    std::optional<std::chrono::steady_clock::time_point> asked_at() const;

    // Reference-counted suspension of the child and its descendants (each
    // suspend() requires a matching resume(), allowing CPU flow-control and
    // user Pause to nest independently). Re-suspends newly spawned descendants
    // on Windows (excluding conhost.exe) or sends SIGSTOP to the process group
    // on POSIX. Ignored once ask_to_stop() has been called.
    void suspend();

    // Releases one suspend() hold. When the last hold is released, resumes all
    // suspended processes (LIFO on Windows so launchers resume after children;
    // SIGCONT to the process group on POSIX).
    void resume();

    // Raises an Idle or Below Normal child to Normal priority on Windows so its
    // teardown is not starved behind busy normal-priority processes. No-op on POSIX.
    void end_at_normal_priority();

    // Returns the normalized stderr tail (waits up to 5 s for the stderr reader
    // thread to finish draining).
    std::string standard_error();

    int process_id() const;

private:
    struct State;
    explicit ChildProcess(std::unique_ptr<State> state);
    std::unique_ptr<State> state_;
};

// On POSIX, places subsequently spawned children in this process's own process
// group (used by isolated worker processes so the parent's group kill reaches
// grandchildren too). No-op on Windows where Job Objects handle hierarchy.
void start_programs_in_this_group();

// Immediately SIGKILLs all tracked child processes/groups (called by
// end_process_now() on POSIX; no-op on Windows where Job Objects kill children).
void end_programs_now();

// Runs a program to completion, capturing stdout and stderr tail. Kills the
// child if `timeout` expires or `stop` returns true (polled every 100 ms).
// Throws ProgramNotFound or ProcessError if spawning fails.
ProcessOutput run_program(const std::vector<std::string>& arguments, std::chrono::milliseconds timeout,
                          const ProcessOptions& options = {}, const std::function<bool()>& stop = nullptr);

// Runs `arguments` with `timeout`, returning std::nullopt if spawning fails or
// the program times out.
std::optional<ProcessOutput> finished_program(const std::vector<std::string>& arguments,
                                              std::chrono::milliseconds timeout);

// Reads all remaining bytes from `process`'s stdout until EOF.
std::string read_to_end(ChildProcess& process);

}  // namespace vml::platform
