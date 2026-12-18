// Windows console I/O, UTF-8 argv conversion, and Ctrl+C/stdin interrupt handling.
#include "vml/platform/console.h"

#include "text_windows.h"  // Must precede Windows headers (defines WIN32_LEAN_AND_MEAN, NOMINMAX).

#include <shellapi.h>

#include <mutex>
#include <thread>

namespace vml::platform {

namespace {

std::function<void()>& interrupt_handler() {
    static std::function<void()> handler;
    return handler;
}

BOOL WINAPI console_event(DWORD event) {
    if (event == CTRL_C_EVENT || event == CTRL_BREAK_EVENT || event == CTRL_CLOSE_EVENT) {
        if (interrupt_handler()) {
            interrupt_handler()();
        }
        if (event == CTRL_CLOSE_EVENT) {
            // Returning from CTRL_CLOSE_EVENT terminates the process immediately.
            // Block here so the main thread has Windows' ~5 s grace window
            // (SPI_GETHUNGAPPTIMEOUT) to flush cancelled results before exiting.
            Sleep(INFINITE);
        }
        return TRUE;  // Handled; let the run clean up and exit on its own.
    }
    return FALSE;
}

HANDLE handle_of(Stream stream) {
    return GetStdHandle(stream == Stream::output ? STD_OUTPUT_HANDLE : STD_ERROR_HANDLE);
}

}  // namespace

bool write_text(Stream stream, std::string_view text) {
    static std::mutex writing;
    const std::lock_guard lock(writing);
    const HANDLE handle = handle_of(stream);
    DWORD mode = 0;
    if (GetConsoleMode(handle, &mode)) {
        // Attached to a console: write UTF-16 so Unicode renders regardless of code page.
        const std::wstring wide = widen(text);
        DWORD written = 0;
        return WriteConsoleW(handle, wide.data(), static_cast<DWORD>(wide.size()), &written, nullptr) != 0;
    }
    // Redirected to a file or pipe: write UTF-8 with CRLF line endings.
    std::string bytes;
    bytes.reserve(text.size());
    for (const char c : text) {
        if (c == '\n') {
            bytes += '\r';
        }
        bytes += c;
    }
    for (std::size_t done = 0; done < bytes.size();) {
        DWORD written = 0;
        if (!WriteFile(handle, bytes.data() + done, static_cast<DWORD>(bytes.size() - done), &written, nullptr) ||
            written == 0) {
            return false;
        }
        done += written;
    }
    return true;
}

bool is_terminal(Stream stream) {
    DWORD mode = 0;
    return GetConsoleMode(handle_of(stream), &mode) != 0;
}

std::vector<std::string> utf8_arguments(int, char**) {
    int count = 0;
    LPWSTR* wide = CommandLineToArgvW(GetCommandLineW(), &count);
    std::vector<std::string> arguments;
    for (int i = 1; i < count; ++i) {
        arguments.push_back(narrow(wide[i]));
    }
    LocalFree(wide);
    return arguments;
}

void on_interrupt(std::function<void()> handler) {
    interrupt_handler() = std::move(handler);
    SetConsoleCtrlHandler(console_event, TRUE);
}

void on_standard_input(std::function<void()> handler) {
    const HANDLE input = GetStdHandle(STD_INPUT_HANDLE);
    SetHandleInformation(input, HANDLE_FLAG_INHERIT, 0);
    // Detached so process exit does not block waiting on stdin.
    std::thread([input, handler = std::move(handler)] {
        char byte = 0;
        DWORD count = 0;
        ReadFile(input, &byte, 1, &count, nullptr);  // Returns on first byte, EOF, or closed stdin.
        handler();
    }).detach();
}

}  // namespace vml::platform
