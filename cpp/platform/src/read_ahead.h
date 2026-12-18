// Read-ahead buffer helpers shared by ChildProcess implementations (Windows and POSIX).
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstring>
#include <optional>
#include <string>

namespace vml::platform {

// Extracts the first complete line from `unread` (stripping \r\n or \n), or
// returns std::nullopt if no newline is buffered yet.
inline std::optional<std::string> take_line(std::string& unread) {
    const std::size_t end = unread.find('\n');
    if (end == std::string::npos) {
        return std::nullopt;
    }
    std::string line = unread.substr(0, end);
    unread.erase(0, end + 1);
    if (!line.empty() && line.back() == '\r') {
        line.pop_back();
    }
    return line;
}

// Copies up to `bytes` from the front of `unread` into `into` and removes them;
// returns the number of bytes copied.
inline std::size_t take_bytes(std::string& unread, void* into, std::size_t bytes) {
    const std::size_t count = std::min(bytes, unread.size());
    std::memcpy(into, unread.data(), count);
    unread.erase(0, count);
    return count;
}

}  // namespace vml::platform
