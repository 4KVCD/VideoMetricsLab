// A thread joined as it goes out of scope, as std::jthread is (without its
// stop token): the macOS CI's standard library has no std::jthread.
#pragma once

#include <cstddef>
#include <functional>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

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

// Starts `work` on `count` threads, for work that any number of them finishes:
// on as many as start where the system gives no more, which the log says as
// `what`'s. Throws only where none started, so never with a thread running
// that its caller could no longer tell to end.
std::vector<JoiningThread> start_threads(std::size_t count, const std::function<void()>& work, std::string_view what);

}  // namespace vml
