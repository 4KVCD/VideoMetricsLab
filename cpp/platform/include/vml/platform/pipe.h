// Pipes between this process and a program it starts. InboundPipe, which this
// process reads: how FFmpeg hands its frames over for VMAF on the GPU; a named
// pipe (\\.\pipe\...) on Windows, a socket pair elsewhere, whose writing end
// the program inherits. OutboundPipe, which this process writes: how FFmpeg
// gets pictures the app decodes itself, opening it by its path as it opens a
// file; a named pipe on Windows, a FIFO elsewhere.
#pragma once

#include <cstddef>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>

namespace vml::platform {

// The pipe could not be made, or its writer could not be waited for.
class PipeError : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

// How much a pipe that brings an FFmpeg's decoded frames holds (this one's,
// or a ChildProcess's standard output). On Windows what waits in a pipe is
// the writer's nonpaged memory, and a busy PC refuses FFmpeg's writes now
// and then (ERROR_NO_SYSTEM_RESOURCES, FFmpeg's "Invalid argument"
// mid-frame): with whole frames waiting in 64 MB pipes, far more often than
// with 8 MB.
inline constexpr std::size_t frame_pipe_bytes = 8 * 1024 * 1024;

class InboundPipe {
public:
    // A new pipe. `buffer_bytes` is how much a named pipe holds, its path
    // unique to this process and ending in `name`. A socket pair holds that
    // much in each direction's buffer or the most the system gives (macOS: 8
    // MB, kern.ipc.maxsockbuf). Throws PipeError.
    InboundPipe(std::string_view name, std::size_t buffer_bytes);
    // The reading end of another process's OutboundPipe at `path`, connected:
    // only read, read_full and close are for it. It does not wait where that
    // process has ended. Throws PipeError where there is no such pipe (left).
    explicit InboundPipe(const std::string& path);
    ~InboundPipe();
    InboundPipe(const InboundPipe&) = delete;
    InboundPipe& operator=(const InboundPipe&) = delete;

    // What the writer is told to write to: a named pipe's path, which it
    // opens as a file; elsewhere FFmpeg's name for the inherited writing end,
    // "pipe:N".
    const std::string& path() const { return path_; }

    // The writing end, for the program that writes (ProcessOptions::
    // inherited_descriptors, which closes this process's copy): once only.
    // -1 after that, once no_writer_will_come closed it, and always on
    // Windows, whose writer opens the path.
    int take_writer();

    // Waits for the writer to open the pipe. A writer that opened it, wrote
    // and closed it already counts: what it wrote is still there to read.
    // Throws PipeError. A socket pair is connected from the start.
    void connect();

    // Reads up to `bytes` into `into`: how many were read, 0 at the end.
    std::size_t read(void* into, std::size_t bytes);

    // Fills `bytes` at `into`, each read taking what has come so far, however
    // much bigger than the pipe they are. How many were read: fewer only at
    // the end.
    std::size_t read_full(void* into, std::size_t bytes);

    // Closes this end of the pipe, once the reading is over: a writer still
    // writing then fails, instead of waiting for room that would never come.
    void close();

    // Says no writer may come, so that a reader waiting for one finds the
    // pipe empty: FFmpeg opens no output that gets no frame, and one that
    // never started never will. A named pipe is opened to write and closed
    // at once, which does nothing to one whose writer has it; a socket
    // pair's writing end is closed, unless it was taken (whoever took it
    // then holds the reader's end of the stream). Can be called repeatedly.
    void no_writer_will_come();

private:
    std::string path_;
    struct State;  // each system's own (pipe_windows.cpp, pipe_posix.cpp)
    std::unique_ptr<State> state_;
};

// What a write that failed means: the reader closed its end (FFmpeg stopped
// reading), the system is short of memory for a moment (on Windows what
// waits in a pipe is nonpaged memory, refused now and then on a busy PC:
// worth waiting for and writing again), or anything else.
enum class PipeWriteError { reader_gone, try_again, failed };
// The meaning of Windows' error `code` from a write into a named pipe.
PipeWriteError pipe_write_error(unsigned long code);

// `text` with each of the app's pipe names ("vml-vmaf-<process>-<random>-
// name", "vml-feed-...") without its process number and random part, which
// differ from run to run: what a pipe's error says, and FFmpeg's about one,
// can end up in a video's results, which two runs must give alike. (On macOS
// an inbound pipe is "pipe:<descriptor>", which is kept as it is.)
std::string without_pipe_ids(std::string_view text);

// A pipe this process writes and another program reads, opening it by its
// path as it opens a file: how pictures the app decodes itself reach an
// FFmpeg as a rawvideo input. A named pipe on Windows, a FIFO in the
// temporary folder elsewhere.
class OutboundPipe {
public:
    // A path unique to this process for a pipe ending in `name`, made before
    // the pipe: by the process that starts the reader, for the writer to make.
    static std::string unique_path(std::string_view name);

    // A new pipe at `path` (unique_path), holding `buffer_bytes`. Throws
    // PipeError.
    OutboundPipe(const std::string& path, std::size_t buffer_bytes);
    ~OutboundPipe();
    OutboundPipe(const OutboundPipe&) = delete;
    OutboundPipe& operator=(const OutboundPipe&) = delete;

    // Waits for the reader to open the pipe; one that opened it and closed
    // it already (touch) counts, and the next write finds it gone. Throws
    // PipeError.
    void connect();

    // Writes `bytes` at `data`, in pieces of at most a megabyte, waiting and
    // writing again what the system refused for a moment: false once the
    // reader has closed its end, true when everything was written. Throws
    // PipeError on any other failure.
    bool write(const void* data, std::size_t bytes);

    // Waits until the reader has read everything written (false when it
    // closed its end first), then closes this end: the reader then finds the
    // end of its input.
    bool finish();

    // Opens the pipe at `path` to read and closes it at once: a writer
    // waiting in connect() for a reader that never comes (an FFmpeg that
    // failed before opening its inputs) goes on, and finds it gone. Does
    // nothing to a pipe whose reader has it. A FIFO's name goes with it:
    // only once its reader is done (or never came) may it be touched.
    static void touch(const std::string& path);

    // Removes the pipes a process that has ended left: its FIFOs (named by
    // its id), which an ending it did not choose (a Cancel's SIGKILL) left in
    // the temporary folder. Windows' pipes go with their last handle: there
    // it does nothing.
    static void remove_left_by(int process_id);

private:
    struct State;  // each system's own (pipe_windows.cpp, pipe_posix.cpp)
    std::unique_ptr<State> state_;
};

}  // namespace vml::platform
