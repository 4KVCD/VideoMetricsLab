// A thread joined as it goes out of scope, as std::jthread is (without its
// stop token): the macOS CI's standard library has no std::jthread.
#pragma once

#include <thread>
#include <utility>

namespace vml {

class JoiningThread {
public:
    template <typename Function>
    explicit JoiningThread(Function function) : thread_(std::move(function)) {}
    JoiningThread(JoiningThread&&) noexcept = default;  // so it can be kept in a vector
    JoiningThread& operator=(JoiningThread&&) = delete;
    JoiningThread(const JoiningThread&) = delete;
    JoiningThread& operator=(const JoiningThread&) = delete;
    ~JoiningThread() {
        if (thread_.joinable()) {  // not when moved from
            thread_.join();
        }
    }

private:
    std::thread thread_;
};

}  // namespace vml
