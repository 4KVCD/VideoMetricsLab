// POSIX console I/O and signal/stdin interrupt handling (Linux and macOS).
#include "vml/platform/console.h"

#include <fcntl.h>
#include <poll.h>
#include <signal.h>
#include <sys/ioctl.h>
#include <termios.h>
#include <unistd.h>

#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <thread>

namespace vml::platform {

namespace {

std::mutex interrupt_mutex;
std::function<void()> interrupt_handler;

// The picker hands Ctrl+C to the run. Copy under the lock and call outside it.
void dispatch_interrupt() {
    std::function<void()> handler;
    {
        const std::lock_guard lock(interrupt_mutex);
        handler = interrupt_handler;
    }
    if (handler) handler();
}

// Self-pipe for async-signal-safe interrupt delivery: the signal handler writes
// a byte here, and a dedicated thread reads it and invokes dispatch_interrupt().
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

bool terminal_input() {
    return isatty(STDIN_FILENO) != 0 && tcgetpgrp(STDIN_FILENO) == getpgrp();
}

TerminalSize terminal_size(Stream stream) {
    winsize size{};
    if (ioctl(stream == Stream::output ? STDOUT_FILENO : STDERR_FILENO, TIOCGWINSZ, &size) != 0 ||
        !size.ws_col || !size.ws_row) return {};
    return {size.ws_col, size.ws_row};
}

TerminalOutput::TerminalOutput(Stream stream) {
    const char* term = std::getenv("TERM");
    active_ = is_terminal(stream) && (!term || std::string_view(term) != "dumb");
}
TerminalOutput::~TerminalOutput() = default;

namespace {
std::mutex mode_mutex;
termios original_mode{};
bool changed_input = false;
}  // namespace

TerminalInput::TerminalInput() {
    const std::lock_guard lock(mode_mutex);
    if (changed_input || !terminal_input() || tcgetattr(STDIN_FILENO, &original_mode) != 0) return;
    termios mode = original_mode;
    mode.c_lflag &= ~static_cast<tcflag_t>(ICANON | ECHO);
    mode.c_cc[VMIN] = 0;
    mode.c_cc[VTIME] = 0;
    active_ = changed_input = tcsetattr(STDIN_FILENO, TCSANOW, &mode) == 0;
}

void restore_terminal() {
    const std::lock_guard lock(mode_mutex);
    if (!changed_input) return;
    while (tcsetattr(STDIN_FILENO, TCSANOW, &original_mode) < 0 && errno == EINTR) {}
    changed_input = false;
}

TerminalInput::~TerminalInput() {
    if (active_) restore_terminal();
}

Key TerminalInput::poll() {
    if (!active_) return Key::end;
    pollfd input{STDIN_FILENO, POLLIN, 0};
    const int ready = ::poll(&input, 1, 0);
    if (ready == 0 || (ready < 0 && errno == EINTR)) return Key::none;
    if (ready < 0 || !(input.revents & POLLIN)) return Key::end;
    char key = 0;
    if (read(STDIN_FILENO, &key, 1) != 1) return Key::none;
    switch (key) {
    case ' ': return Key::space;
    case 'p':
    case 'P': return Key::p;
    case '\r':
    case '\n': return Key::enter;
    case '\x1b':
        // An arrow is ESC [ A-D (or ESC O A-D in application cursor mode).
        if (::poll(&input, 1, 25) < 1 || read(STDIN_FILENO, &key, 1) != 1) return Key::escape;
        if (key != '[' && key != 'O') return Key::none;
        if (::poll(&input, 1, 25) < 1 || read(STDIN_FILENO, &key, 1) != 1) return Key::none;
        switch (key) {
        case 'A': return Key::up;
        case 'B': return Key::down;
        case 'C': return Key::right;
        case 'D': return Key::left;
        }
    }
    return Key::none;
}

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
    const std::lock_guard lock(interrupt_mutex);
    interrupt_handler = std::move(handler);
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
                if (count == 1) {
                    dispatch_interrupt();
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
