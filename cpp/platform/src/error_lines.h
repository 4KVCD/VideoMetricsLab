// Drains a child's stderr independently of stdout, keeping a bounded tail for diagnostics.
#pragma once

#include <chrono>
#include <condition_variable>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>
#include <utility>

#include "vml/platform/process.h"

namespace vml::platform {

class ErrorLines {
public:
    // The reader owns the pipe. State stops the child before this member joins the reader.
    ~ErrorLines() {
        if (reader_.joinable()) {
            reader_.join();
        }
    }

    void start(const ProcessOptions& options, auto read) {
        reader_ = std::thread([this, read = std::move(read), on_line = options.on_error_line] {
            const auto send = [&](std::string_view line) {
                if (line.ends_with('\r')) line.remove_suffix(1);
                on_line(line);
            };
            std::string partial;
            char buffer[4096];
            while (const std::size_t count = read(buffer)) {
                const std::string_view written(buffer, count);
                if (on_line) {
                    auto rest = written;
                    for (auto end = rest.find('\n'); end != rest.npos; end = rest.find('\n')) {
                        const auto line = rest.substr(0, end);
                        if (partial.empty()) {
                            send(line);
                        } else {
                            partial.append(line);
                            send(partial);
                            partial.clear();
                        }
                        rest.remove_prefix(end + 1);
                    }
                    partial.append(rest);
                }
                const std::lock_guard lock(mutex_);
                keep_error_tail(text_, written);
            }
            if (!partial.empty()) send(partial);
            const std::lock_guard lock(mutex_);
            ended_ = true;
            signal_.notify_all();
        });
    }

    std::string tail() {
        std::unique_lock lock(mutex_);
        // A grandchild can keep the pipe open after the child exits.
        signal_.wait_for(lock, std::chrono::seconds(5), [this] { return ended_; });
        return universal_newlines(error_tail(text_));
    }

private:
    std::mutex mutex_;
    std::condition_variable signal_;
    std::string text_;
    bool ended_ = false;
    std::thread reader_;
};

}  // namespace vml::platform
