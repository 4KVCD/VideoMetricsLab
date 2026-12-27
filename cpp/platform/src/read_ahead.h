// Shared reads for child stdout and inbound pipes.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstring>
#include <optional>
#include <string>
#include <utility>

namespace vml::platform {

std::optional<std::string> read_output_line(auto* state) {
    std::string& unread = state->unread;
    std::size_t searched = 0;
    while (true) {
        const std::size_t end = unread.find('\n', searched);
        if (end != std::string::npos) {
            std::string line = unread.substr(0, end);
            unread.erase(0, end + 1);
            if (!line.empty() && line.back() == '\r') {
                line.pop_back();
            }
            return line;
        }
        searched = unread.size();
        char buffer[4096];
        const std::size_t count = state->read_raw(buffer, sizeof buffer);
        if (count == 0) {
            if (unread.empty()) {
                return std::nullopt;
            }
            return std::exchange(unread, std::string());
        }
        unread.append(buffer, count);
    }
}

std::size_t read_output(auto* state, void* into, std::size_t bytes) {
    if (bytes == 0) {
        return 0;
    }
    if (state->unread.empty()) {
        return state->read_raw(into, bytes);
    }
    // Return what read_line() buffered without waiting for more output.
    const std::size_t count = std::min(bytes, state->unread.size());
    std::memcpy(into, state->unread.data(), count);
    state->unread.erase(0, count);
    return count;
}

std::size_t read_fully(auto& source, void* into, std::size_t bytes) {
    auto* const start = static_cast<char*>(into);
    std::size_t filled = 0;
    while (filled < bytes) {
        const std::size_t got = source.read(start + filled, bytes - filled);
        if (got == 0) {
            break;
        }
        filled += got;
    }
    return filled;
}

}  // namespace vml::platform
