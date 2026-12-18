// POSIX console I/O and signal/stdin interrupt handling (Linux and macOS).
#include "vml/platform/console.h"

#include <fcntl.h>
#include <signal.h>
#include <unistd.h>

#include <cerrno>
#include <cstdio>
#include <mutex>
#include <thread>

namespace vml::platform {

namespace {

std::function<void()>& interrupt_handler() {
    static std::function<void()> handler;
    return handler;
}

// Self-pipe for async-signal-safe interrupt delivery: the signal handler writes
// a byte here, and a dedicated thread reads it and invokes interrupt_handler().
int interrupt_pipe[2] = {-1, -1};

extern "C" void on_signal(int) {
    const char byte = 1;
    [[maybe_unused]] const ssize_t written = write(interrupt_pipe[1], &byte, 1);
}

bool is_ignored(int signal) {
    struct sigaction now {};
    sigaction(signal, nullptr, &now);
    return now.sa_handler == SIG_IGN;
}

}  // namespace

bool write_text(Stream stream, std::string_view text) {
    static std::mutex writing;
    const std::lock_guard lock(writing);
    FILE* file = stream == Stream::output ? stdout : stderr;
    const std::size_t written = std::fwrite(text.data(), 1, text.size(), file);
    return std::fflush(file) == 0 && written == text.size();
}

bool is_terminal(Stream stream) { return isatty(stream == Stream::output ? STDOUT_FILENO : STDERR_FILENO) != 0; }

std::vector<std::string> utf8_arguments(int argc, char** argv) {
    return std::vector<std::string>(argv + (argc > 0 ? 1 : 0), argv + argc);
}

void on_standard_input(std::function<void()> handler) {
    // Detached so process exit does not block waiting on stdin.
    std::thread([handler = std::move(handler)] {
        char byte = 0;
        ssize_t count = 0;
        do {
            count = read(STDIN_FILENO, &byte, 1);  // Returns on first byte, EOF, or closed stdin.
        } while (count < 0 && errno == EINTR);
        handler();
    }).detach();
}

void on_interrupt(std::function<void()> handler) {
    interrupt_handler() = std::move(handler);
    if (interrupt_pipe[0] < 0) {
        if (pipe(interrupt_pipe) != 0) {
            return;  // Keep default Ctrl+C termination if pipe creation fails.
        }
        // Prevent child processes from inheriting either end of the self-pipe.
        for (const int end : interrupt_pipe) {
            fcntl(end, F_SETFD, FD_CLOEXEC);
        }
        std::thread([] {
            char byte = 0;
            while (true) {
                const ssize_t count = read(interrupt_pipe[0], &byte, 1);
                if (count == 1 && interrupt_handler()) {
                    interrupt_handler()();
                } else if (count < 0 && errno != EINTR) {
                    return;
                }
            }
        }).detach();
    }
    struct sigaction action {};
    action.sa_handler = on_signal;
    sigemptyset(&action.sa_mask);
    action.sa_flags = SA_RESTART;  // Restart interrupted syscalls automatically.
    // Intercept SIGINT (Ctrl+C), SIGHUP (closed terminal), and SIGTERM (timeout/cancel)
    // so the run cancels cleanly and terminates child processes. Preserve any
    // signal that was already SIG_IGN at startup (e.g. under nohup or background shells).
    constexpr int signals[] = {SIGINT, SIGHUP, SIGTERM};
    static const bool ignored_at_start[] = {is_ignored(signals[0]), is_ignored(signals[1]), is_ignored(signals[2])};
    for (int i = 0; i < 3; ++i) {
        if (!ignored_at_start[i]) {
            sigaction(signals[i], &action, nullptr);
        }
    }
}

}  // namespace vml::platform
