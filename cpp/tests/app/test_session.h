#pragma once

// The tests' Session (session.h): one for the test program, as each
// program has one, and main's, as the app's is (app/main.cpp): made after
// the QApplication and ended before it. Its pools' work (a Bitrate scan,
// Video Compare's black bars) is then joined before main returns, before
// the libraries that work runs in are unloaded by the statics holding them.
// A function's static Session ended after them: a scan still running in
// software_frames.dll crashed the program after its tests had passed.

#include <cstdio>
#include <cstdlib>

#include "vml/session.h"

namespace vml::app {

// The Session main made, while it is there.
inline Session*& main_test_session() {
    static Session* session = nullptr;
    return session;
}

// main's Session, for as long as this lives.
class MainTestSession {
public:
    MainTestSession() { main_test_session() = &session_; }
    ~MainTestSession() { main_test_session() = nullptr; }
    MainTestSession(const MainTestSession&) = delete;
    MainTestSession& operator=(const MainTestSession&) = delete;

private:
    Session session_;
};

// The tests' Session. Asked for when main's is not there (before main made
// it, or after it ended), the program stops at once.
inline Session& test_session() {
    Session* session = main_test_session();
    if (session == nullptr) {
        std::fputs("test_session() used outside main's MainTestSession\n", stderr);
        std::abort();
    }
    return *session;
}

}  // namespace vml::app
