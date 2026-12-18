// Windows InboundPipe and OutboundPipe implementations using named pipes.
#include "vml/platform/pipe.h"

#include "text_windows.h"  // Must precede Windows headers.

#include "pipe_name.h"

#include <algorithm>
#include <cstdint>

#ifndef CREATE_WAITABLE_TIMER_HIGH_RESOLUTION
#define CREATE_WAITABLE_TIMER_HIGH_RESOLUTION 0x00000002
#endif

namespace vml::platform {

struct InboundPipe::State {
    HANDLE pipe = nullptr;
};

namespace {

}  // namespace

InboundPipe::InboundPipe(std::string_view name, std::size_t buffer_bytes)
    : path_(R"(\\.\pipe\vml-vmaf-)" + std::to_string(GetCurrentProcessId()) + "-" + random_part() + "-" +
            std::string(name)),
      state_(std::make_unique<State>()) {
    const DWORD size = static_cast<DWORD>(std::min<std::size_t>(buffer_bytes, 1u << 30));
    const HANDLE pipe =
        CreateNamedPipeW(widen(path_).c_str(), PIPE_ACCESS_INBOUND, PIPE_TYPE_BYTE | PIPE_WAIT, 1, size, size, 0, nullptr);
    if (pipe == INVALID_HANDLE_VALUE) {
        throw PipeError("The pipe " + without_pipe_ids(path_) + " could not be made (Windows error " +
                        std::to_string(GetLastError()) + ")");
    }
    state_->pipe = pipe;
}

InboundPipe::InboundPipe(const std::string& path) : path_(path), state_(std::make_unique<State>()) {
    const HANDLE reader = CreateFileW(widen(path).c_str(), GENERIC_READ, 0, nullptr, OPEN_EXISTING, 0, nullptr);
    if (reader == INVALID_HANDLE_VALUE) {
        throw PipeError("The pipe " + without_pipe_ids(path) + " could not be opened (Windows error " +
                        std::to_string(GetLastError()) + ")");
    }
    state_->pipe = reader;
}

InboundPipe::~InboundPipe() {
    close();
}

void InboundPipe::connect() {
    if (ConnectNamedPipe(state_->pipe, nullptr)) {
        return;
    }
    // ERROR_PIPE_CONNECTED: writer connected before ConnectNamedPipe().
    // ERROR_NO_DATA: writer connected, wrote, and closed already (data is still readable).
    const DWORD error = GetLastError();
    if (error != ERROR_PIPE_CONNECTED && error != ERROR_NO_DATA) {
        throw PipeError("Waiting for the writer of " + without_pipe_ids(path_) + " failed (Windows error " +
                        std::to_string(error) + ")");
    }
}

std::size_t InboundPipe::read(void* into, std::size_t bytes) {
    DWORD got = 0;
    const DWORD asked = static_cast<DWORD>(std::min<std::size_t>(bytes, 1u << 30));
    // ReadFile returns FALSE with ERROR_BROKEN_PIPE once the writer closes and drains the pipe.
    if (state_->pipe == nullptr || !ReadFile(state_->pipe, into, asked, &got, nullptr)) {
        return 0;
    }
    return got;
}

void InboundPipe::close() {
    if (state_->pipe != nullptr) {
        CloseHandle(state_->pipe);
        state_->pipe = nullptr;
    }
}

int InboundPipe::take_writer() { return -1; }

void InboundPipe::no_writer_will_come() {
    const HANDLE writer = CreateFileW(widen(path_).c_str(), GENERIC_WRITE, 0, nullptr, OPEN_EXISTING, 0, nullptr);
    if (writer != INVALID_HANDLE_VALUE) {
        CloseHandle(writer);
    }
}

void OutboundPipe::remove_left_by(int) {}

struct OutboundPipe::State {
    HANDLE pipe = nullptr;
    std::string path;
};

std::string OutboundPipe::unique_path(std::string_view name) {
    return R"(\\.\pipe\vml-feed-)" + std::to_string(GetCurrentProcessId()) + "-" + random_part() + "-" +
           std::string(name);
}

OutboundPipe::OutboundPipe(const std::string& path, std::size_t buffer_bytes) : state_(std::make_unique<State>()) {
    state_->path = path;
    const DWORD size = static_cast<DWORD>(std::min<std::size_t>(buffer_bytes, 1u << 30));
    const HANDLE pipe = CreateNamedPipeW(widen(path).c_str(), PIPE_ACCESS_OUTBOUND, PIPE_TYPE_BYTE | PIPE_WAIT, 1,
                                         size, size, 0, nullptr);
    if (pipe == INVALID_HANDLE_VALUE) {
        throw PipeError("The pipe " + without_pipe_ids(path) + " could not be made (Windows error " +
                        std::to_string(GetLastError()) + ")");
    }
    state_->pipe = pipe;
}

OutboundPipe::~OutboundPipe() {
    if (state_->pipe != nullptr) {
        CloseHandle(state_->pipe);
    }
}

void OutboundPipe::connect() {
    if (ConnectNamedPipe(state_->pipe, nullptr)) {
        return;
    }
    // ERROR_PIPE_CONNECTED: reader already connected; ERROR_NO_DATA: reader opened and closed (touch).
    const DWORD error = GetLastError();
    if (error != ERROR_PIPE_CONNECTED && error != ERROR_NO_DATA) {
        throw PipeError("Waiting for the reader of " + without_pipe_ids(state_->path) + " failed (Windows error " +
                        std::to_string(error) + ")");
    }
}

bool OutboundPipe::write(const void* data, std::size_t bytes) {
    // Cap chunks at 1 MB to reduce transient nonpaged-pool write failures.
    constexpr std::size_t piece = 1 << 20;
    // Exponential backoff (1 ms to 100 ms, up to 60 s total) for transient memory pressure.
    constexpr DWORD longest_wait_ms = 100;
    constexpr DWORD patience_ms = 60'000;
    const auto* next = static_cast<const std::uint8_t*>(data);
    std::size_t left = bytes;
    DWORD wait_ms = 1;
    DWORD waited_ms = 0;
    while (left > 0) {
        DWORD written = 0;
        if (WriteFile(state_->pipe, next, static_cast<DWORD>(std::min(left, piece)), &written, nullptr)) {
            next += written;
            left -= written;
            wait_ms = 1;
            continue;
        }
        const DWORD error = GetLastError();
        switch (pipe_write_error(error)) {
            case PipeWriteError::reader_gone: return false;
            case PipeWriteError::try_again:
                if (waited_ms < patience_ms) {
                    Sleep(wait_ms);
                    waited_ms += wait_ms;
                    wait_ms = std::min(wait_ms * 2, longest_wait_ms);
                    continue;
                }
                [[fallthrough]];
            case PipeWriteError::failed:
                throw PipeError("Writing into " + without_pipe_ids(state_->path) + " failed (Windows error " +
                                std::to_string(error) + ")");
        }
    }
    return true;
}

bool OutboundPipe::finish() {
    // Wait for the reader to drain buffered data before closing the pipe handle.
    const bool read = FlushFileBuffers(state_->pipe) != 0;
    CloseHandle(state_->pipe);
    state_->pipe = nullptr;
    return read;
}

void OutboundPipe::touch(const std::string& path) {
    const HANDLE reader = CreateFileW(widen(path).c_str(), GENERIC_READ, 0, nullptr, OPEN_EXISTING, 0, nullptr);
    if (reader != INVALID_HANDLE_VALUE) {
        CloseHandle(reader);
    }
}

}  // namespace vml::platform
