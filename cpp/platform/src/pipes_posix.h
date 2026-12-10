// What process_posix.cpp, http_posix.cpp and pipe_posix.cpp need of a pipe's
// ends on Linux and macOS.
#pragma once

#include <fcntl.h>
#include <signal.h>
#include <unistd.h>

namespace vml::platform {

// pipe(), neither of whose ends survives into another program (close on
// exec). On Linux the pipe is made so; elsewhere it is so a moment later,
// and a program started meanwhile gets none of this process's descriptors
// but those meant for it (ChildProcess::start). False, with errno set, where
// none could be made.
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

// A write to `writer` once its reader is gone fails (EPIPE) instead of ending
// this process with SIGPIPE. Where a descriptor has no such flag (Linux), the
// signal is ignored in the whole process; programs get it back
// (posix_spawnattr_setsigdefault).
inline void fail_writes_without_reader([[maybe_unused]] int writer) {
#ifdef F_SETNOSIGPIPE
    fcntl(writer, F_SETNOSIGPIPE, 1);
#else
    signal(SIGPIPE, SIG_IGN);
#endif
}

}  // namespace vml::platform
