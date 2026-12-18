// POSIX InboundPipe (Unix socket pair) and OutboundPipe (temp-dir FIFO).
// InboundPipe uses a socket pair instead of a FIFO because macOS FIFOs only
// deliver 8 KB per read, capping dual-4K frame throughput at ~48 pairs/s.
#include "vml/platform/pipe.h"

#include "pipe_name.h"
#include "pipes_posix.h"

#include <fcntl.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <limits>
#include <thread>

namespace vml::platform {

struct InboundPipe::State {
    int descriptor = -1;          // Read end fd.
    std::atomic<int> writer{-1};  // Write end fd until taken by child or closed.
};

namespace {

// Filename prefix for temp FIFOs created by `process_id` (OutboundPipe::unique_path).
std::string feed_prefix(int process_id) { return "vml-feed-" + std::to_string(process_id) + "-"; }

// Requests socket buffer size `bytes` for `option` (SO_SNDBUF or SO_RCVBUF),
// halving on failure until accepted (macOS rejects values above kern.ipc.maxsockbuf;
// Linux clamps silently). Smaller buffers are safe, just slower.
void ask_for_buffer(int end, int option, std::size_t bytes) {
    int asked = static_cast<int>(std::min<std::size_t>(bytes, std::numeric_limits<int>::max()));
    while (asked > 0 && setsockopt(end, SOL_SOCKET, option, &asked, sizeof asked) != 0) {
        asked /= 2;
    }
}

}  // namespace

InboundPipe::InboundPipe(std::string_view, std::size_t buffer_bytes) : state_(std::make_unique<State>()) {
    int ends[2];
    if (socketpair(AF_UNIX, SOCK_STREAM, 0, ends) != 0) {
        throw PipeError(std::string("The pipe could not be made: ") + std::strerror(errno));
    }
    // Mark both ends FD_CLOEXEC so unrelated child processes never inherit them
    // (a leaked write end prevents EOF; a leaked read end prevents EPIPE).
    for (const int end : ends) {
        fcntl(end, F_SETFD, FD_CLOEXEC);
    }
    ask_for_buffer(ends[1], SO_SNDBUF, buffer_bytes);
    ask_for_buffer(ends[0], SO_RCVBUF, buffer_bytes);
    state_->descriptor = ends[0];
    state_->writer = ends[1];
    path_ = "pipe:" + std::to_string(ends[1]);
}

InboundPipe::InboundPipe(const std::string& path) : path_(path), state_(std::make_unique<State>()) {
    // Open non-blocking first so we do not hang forever if the writer was killed
    // right before unlinking the FIFO; then restore blocking mode for reads.
    const int reader = open(path.c_str(), O_RDONLY | O_NONBLOCK | O_CLOEXEC);
    if (reader < 0) {
        throw PipeError("The pipe " + without_pipe_ids(path) + " could not be opened: " + std::strerror(errno));
    }
    fcntl(reader, F_SETFL, fcntl(reader, F_GETFL) & ~O_NONBLOCK);
    state_->descriptor = reader;
}

InboundPipe::~InboundPipe() {
    close();
    no_writer_will_come();
}

int InboundPipe::take_writer() { return state_->writer.exchange(-1); }

void InboundPipe::connect() {}

std::size_t InboundPipe::read(void* into, std::size_t bytes) {
    if (state_->descriptor < 0) {
        return 0;
    }
    while (true) {
        const ssize_t got = ::read(state_->descriptor, into, bytes);
        if (got >= 0) {
            return static_cast<std::size_t>(got);
        }
        if (errno != EINTR) {
            return 0;
        }
    }
}

void InboundPipe::close() {
    if (state_->descriptor >= 0) {
        ::close(state_->descriptor);
        state_->descriptor = -1;
    }
}

void InboundPipe::no_writer_will_come() {
    const int writer = state_->writer.exchange(-1);
    if (writer >= 0) {
        ::close(writer);
    }
}

void OutboundPipe::remove_left_by(int process_id) {
    const std::string feeds = feed_prefix(process_id);
    // Best-effort cleanup: never throw if the temp directory cannot be enumerated.
    std::error_code error;
    const std::filesystem::path folder = std::filesystem::temp_directory_path(error);
    if (error) {
        return;
    }
    for (std::filesystem::directory_iterator entry(folder, error), end; !error && entry != end;
         entry.increment(error)) {
        const std::string name = entry->path().filename().string();
        std::error_code type_error;
        if (name.starts_with(feeds) && entry->is_fifo(type_error)) {
            unlink(entry->path().c_str());
        }
    }
}

// OutboundPipe uses a temp FIFO (OS-sized buffer; macOS delivers 8 KB chunks).
// Its write end is opened immediately in the constructor so a reader's open()
// never blocks forever on macOS if the writer fails or touches the pipe before
// the reader arrives. connect() polls for the reader without blocking in open().
struct OutboundPipe::State {
    std::string path;
    int descriptor = -1;     // Write end fd until finish() or touch().
    bool connected = false;  // True once connect() detects a reader.
};

namespace {

// Poll interval while connect() waits for the reader to open the FIFO.
constexpr std::chrono::milliseconds reader_poll(2);

// Grace delay before closing an unconnected FIFO's write end after unlinking,
// so a reader that resolved the path just before unlink() does not block forever
// in open() after the last writer closes.
constexpr std::chrono::milliseconds late_reader_grace(50);

}  // namespace

std::string OutboundPipe::unique_path(std::string_view name) {
    return (std::filesystem::temp_directory_path() / (feed_prefix(getpid()) + random_part() + "-" + std::string(name)))
        .string();
}

OutboundPipe::OutboundPipe(const std::string& path, std::size_t) : state_(std::make_unique<State>()) {
    state_->path = path;
    if (mkfifo(path.c_str(), 0600) != 0) {
        throw PipeError("The pipe " + without_pipe_ids(path) + " could not be made: " + std::strerror(errno));
    }
    // Temporarily open a local read end so O_WRONLY | O_NONBLOCK succeeds
    // without blocking; both fds are FD_CLOEXEC so children never inherit them.
    const int own_reader = open(path.c_str(), O_RDONLY | O_NONBLOCK | O_CLOEXEC);
    const int writer = own_reader >= 0 ? open(path.c_str(), O_WRONLY | O_NONBLOCK | O_CLOEXEC) : -1;
    const int error = errno;
    if (own_reader >= 0) {
        ::close(own_reader);
    }
    if (writer < 0) {
        unlink(path.c_str());
        throw PipeError("The pipe " + without_pipe_ids(path) + " could not be opened: " + std::strerror(error));
    }
    // Switch to blocking writes and return EPIPE (not SIGPIPE) if the reader exits.
    fcntl(writer, F_SETFL, fcntl(writer, F_GETFL) & ~O_NONBLOCK);
    fail_writes_without_reader(writer);
    state_->descriptor = writer;
}

OutboundPipe::~OutboundPipe() {
    // Unlink before closing so new readers fail immediately and already-opened
    // readers see EOF (wait late_reader_grace if connect() never saw a reader).
    unlink(state_->path.c_str());
    if (state_->descriptor >= 0) {
        if (!state_->connected) {
            std::this_thread::sleep_for(late_reader_grace);
        }
        ::close(state_->descriptor);
    }
}

void OutboundPipe::connect() {
    // Poll with non-blocking O_WRONLY: succeeds once a reader has opened the
    // FIFO, or returns ENOENT if touch() unlinked it because no reader will come.
    while (true) {
        const int probe = open(state_->path.c_str(), O_WRONLY | O_NONBLOCK | O_CLOEXEC);
        if (probe >= 0) {
            ::close(probe);
            state_->connected = true;
            return;
        }
        if (errno == ENOENT) {
            ::close(state_->descriptor);
            state_->descriptor = -1;
            return;
        }
        if (errno != ENXIO && errno != EINTR) {
            throw PipeError("Waiting for the reader of " + without_pipe_ids(state_->path) +
                            " failed: " + std::strerror(errno));
        }
        std::this_thread::sleep_for(reader_poll);
    }
}

bool OutboundPipe::write(const void* data, std::size_t bytes) {
    if (state_->descriptor < 0) {
        return false;  // Unlinked by touch() before connect() saw a reader.
    }
    // Write in <= 1 MB chunks to match Windows behavior.
    constexpr std::size_t piece = 1 << 20;
    const auto* next = static_cast<const std::uint8_t*>(data);
    std::size_t left = bytes;
    while (left > 0) {
        const ssize_t written = ::write(state_->descriptor, next, std::min(left, piece));
        if (written >= 0) {
            next += written;
            left -= static_cast<std::size_t>(written);
            continue;
        }
        if (errno == EINTR) {
            continue;
        }
        if (errno == EPIPE) {
            return false;
        }
        throw PipeError("Writing into " + without_pipe_ids(state_->path) + " failed: " + std::strerror(errno));
    }
    return true;
}

bool OutboundPipe::finish() {
    // Closing the write end preserves buffered FIFO data for the reader and then
    // delivers EOF (cannot detect if the reader closed after our final write).
    if (state_->descriptor < 0) {
        return false;
    }
    ::close(state_->descriptor);
    state_->descriptor = -1;
    return true;
}

void OutboundPipe::touch(const std::string& path) {
    // Unlinking causes the writer's connect() loop to observe ENOENT and stop.
    unlink(path.c_str());
}

}  // namespace vml::platform
