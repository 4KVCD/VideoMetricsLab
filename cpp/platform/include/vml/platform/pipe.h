// IPC pipes for streaming raw video frames between this process and child
// processes (FFmpeg).
// - InboundPipe (read here): named pipe (\\.\pipe\...) on Windows, Unix socket
//   pair (inherited fd) on POSIX.
// - OutboundPipe (written here, opened by path as an FFmpeg rawvideo input):
//   named pipe on Windows, FIFO in the temp directory on POSIX.
#pragma once

#include <cstddef>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>

namespace vml::platform {

// Thrown when creating, opening, connecting, or writing to a pipe fails.
class PipeError : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

// Buffer size for raw video frame pipes (both InboundPipe and ChildProcess stdout).
// On Windows, buffered pipe data consumes nonpaged pool; 8 MB avoids frequent
// transient ERROR_NO_SYSTEM_RESOURCES (1450) write failures seen with 64 MB pipes
// under heavy system load.
inline constexpr std::size_t frame_pipe_bytes = 8 * 1024 * 1024;

class InboundPipe {
public:
    // Creates a new inbound pipe with a process-unique name ending in `name`
    // and requested buffer size `buffer_bytes` (clamped to OS limits such as
    // macOS's 8 MB kern.ipc.maxsockbuf). Throws PipeError on failure.
    InboundPipe(std::string_view name, std::size_t buffer_bytes);
    // Opens the reading end of an existing OutboundPipe at `path` without
    // blocking if the writer has already exited. Supports only read(),
    // read_full(), and close(). Throws PipeError if the pipe does not exist.
    explicit InboundPipe(const std::string& path);
    ~InboundPipe();
    InboundPipe(const InboundPipe&) = delete;
    InboundPipe& operator=(const InboundPipe&) = delete;

    // Destination string passed to the writer: named pipe path on Windows, or
    // "pipe:<fd>" for the inherited socket descriptor on POSIX.
    const std::string& path() const { return path_; }

    // Transfers ownership of the writing fd (for ProcessOptions::inherited_descriptors).
    // Returns -1 if already taken, closed by no_writer_will_come(), or on Windows.
    int take_writer();

    // Blocks until the writer connects (succeeds immediately if the writer
    // already connected/wrote/closed, or on POSIX socket pairs). Throws PipeError.
    void connect();

    // Reads up to `bytes` into `into`; returns bytes read (0 on EOF or error).
    std::size_t read(void* into, std::size_t bytes);

    // Loops read() until `bytes` are filled or EOF is reached; returns total bytes read.
    std::size_t read_full(void* into, std::size_t bytes);

    // Closes the reading end so any active writer immediately sees a broken pipe.
    void close();

    // Unblocks a reader waiting in connect() when no writer will ever open the
    // pipe (e.g. FFmpeg exited before opening output). Safe to call repeatedly.
    void no_writer_will_come();

private:
    std::string path_;
    struct State;  // Platform-specific state (pipe_windows.cpp, pipe_posix.cpp).
    std::unique_ptr<State> state_;
};

// Classification of a failed Windows named-pipe write:
// - reader_gone: reader closed its end (ERROR_BROKEN_PIPE / ERROR_NO_DATA)
// - try_again: transient nonpaged pool / quota pressure (backoff and retry)
// - failed: any other unrecoverable error
enum class PipeWriteError { reader_gone, try_again, failed };
// Maps a Windows GetLastError() code from a pipe write to PipeWriteError.
PipeWriteError pipe_write_error(unsigned long code);

// Strips per-run PID and random hex tokens from pipe names ("vml-vmaf-<pid>-<hex>-",
// "vml-feed-<pid>-<hex>-") so error messages in saved results are deterministic
// across runs. Leaves POSIX "pipe:<fd>" names untouched.
std::string without_pipe_ids(std::string_view text);

// Pipe written by this process and opened by path as an input by a child process
// (named pipe on Windows, FIFO in temp dir on POSIX).
class OutboundPipe {
public:
    // Generates a process-unique pipe path ending in `name` before creating the pipe.
    static std::string unique_path(std::string_view name);

    // Creates a new outbound pipe at `path` with `buffer_bytes` buffer. Throws PipeError.
    OutboundPipe(const std::string& path, std::size_t buffer_bytes);
    ~OutboundPipe();
    OutboundPipe(const OutboundPipe&) = delete;
    OutboundPipe& operator=(const OutboundPipe&) = delete;

    // Blocks until the reader opens the pipe (or touch() cancels the wait). Throws PipeError.
    void connect();

    // Writes `bytes` from `data` in <= 1 MB chunks, retrying transient memory
    // pressure. Returns false if the reader closed its end, true if all bytes
    // were written. Throws PipeError on other errors.
    bool write(const void* data, std::size_t bytes);

    // Flushes buffered data to the reader (on Windows) and closes the write end
    // so the reader observes EOF. Returns false if the reader closed early.
    bool finish();

    // Unblocks a writer waiting in connect() when no reader will arrive (e.g.
    // FFmpeg failed before opening its inputs). On POSIX this unlinks the FIFO,
    // so call only after the reader has exited or failed to start.
    static void touch(const std::string& path);

    // Cleans up leftover temp FIFOs created by `process_id` (e.g. after SIGKILL
    // on cancel). No-op on Windows where named pipes disappear with their last handle.
    static void remove_left_by(int process_id);

private:
    struct State;  // Platform-specific state (pipe_windows.cpp, pipe_posix.cpp).
    std::unique_ptr<State> state_;
};

}  // namespace vml::platform
