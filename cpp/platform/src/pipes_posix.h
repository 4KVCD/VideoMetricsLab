// Shared POSIX pipe helpers for process_posix.cpp, http_posix.cpp, and pipe_posix.cpp.
#pragma once

#include <fcntl.h>
#include <signal.h>
#include <unistd.h>

namespace vml::platform {

// Creates a pipe with FD_CLOEXEC set on both ends (atomically via pipe2 on
// Linux; via fcntl on macOS, where ChildProcess::start also uses
// POSIX_SPAWN_CLOEXEC_DEFAULT). Returns false with errno set on failure.
inline bool make_private_pipe(int (&ends)[2]) {
#ifdef __linux__
    return pipe2(ends, O_CLOEXEC) == 0;
#else
    if (pipe(ends) != 0) {
        return false;
    }
    for (const int end : ends) {
        fcntl(end, F_SETFD, FD_CLOEXEC);
    }
    return true;
#endif
}

// Configures `writer` so writing to a broken pipe returns EPIPE instead of
// killing the process with SIGPIPE (uses F_SETNOSIGPIPE on macOS; ignores
// SIGPIPE process-wide on Linux, with ChildProcess restoring SIGPIPE default).
inline void fail_writes_without_reader([[maybe_unused]] int writer) {
#ifdef F_SETNOSIGPIPE
    fcntl(writer, F_SETNOSIGPIPE, 1);
#else
    signal(SIGPIPE, SIG_IGN);
#endif
}

}  // namespace vml::platform
