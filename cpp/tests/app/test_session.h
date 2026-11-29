#pragma once

// The tests' Session (session.h): one for the test program, as each
// program has one.

#include "vml/session.h"

namespace vml::app {

inline Session& test_session() {
    static Session session;
    return session;
}

}  // namespace vml::app
