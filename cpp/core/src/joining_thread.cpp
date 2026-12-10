#include "vml/joining_thread.h"

#include <exception>
#include <string>

#include "vml/app_log.h"

namespace vml {

std::vector<JoiningThread> start_threads(std::size_t count, const std::function<void()>& work, std::string_view what) {
    std::vector<JoiningThread> threads;
    threads.reserve(count);
    try {
        while (threads.size() < count) {
            threads.emplace_back(work);
        }
    } catch (const std::exception& error) {
        if (threads.empty()) {
            throw;
        }
        try {
            app_log::write(app_log::Level::warning, "vml.threads",
                           std::string(what) + ": " + std::to_string(threads.size()) + " of " + std::to_string(count) +
                               " threads started: " + error.what());
        } catch (const std::exception&) {
            // No memory for the line: the work goes on without it.
        }
    }
    return threads;
}

}  // namespace vml
