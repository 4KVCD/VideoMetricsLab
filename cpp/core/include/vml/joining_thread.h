// RAII joining thread wrapper (minimal std::jthread substitute for macOS CI's
// standard library, which lacks std::jthread).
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
    JoiningThread(JoiningThread&&) noexcept = default;  // movable for storage in std::vector
    JoiningThread& operator=(JoiningThread&&) = delete;
    JoiningThread(const JoiningThread&) = delete;
    JoiningThread& operator=(const JoiningThread&) = delete;
    ~JoiningThread() {
        if (thread_.joinable()) {  // skip if moved-from
            thread_.join();
        }
    }

private:
    std::thread thread_;
};

// Launches up to `count` worker threads running `work`, tolerating OS thread
// limits by logging a warning for `what` if fewer start. Throws only if zero
// threads could be started (preventing leaked uncoordinated workers).
std::vector<JoiningThread> start_threads(std::size_t count, const std::function<void()>& work, std::string_view what);

}  // namespace vml
