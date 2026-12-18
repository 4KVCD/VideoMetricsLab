// Shared cross-platform pipe helpers.
#include "vml/platform/pipe.h"

#include <algorithm>
#include <cstdint>
#include <random>
#include <string>

#include "pipe_name.h"

namespace vml::platform {

std::string random_part() {
    std::random_device random;
    static constexpr char digits[] = "0123456789abcdef";
    std::string text;
    for (int i = 0; i < 12; ++i) {
        text += digits[random() & 0xF];
    }
    return text;
}

std::string without_pipe_ids(std::string_view text) {
    static constexpr std::string_view prefixes[] = {"vml-vmaf-", "vml-feed-"};
    const auto is_hex = [](char c) { return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'); };
    std::string kept;
    std::size_t at = 0;
    while (at < text.size()) {
        std::size_t found = std::string_view::npos;
        std::size_t prefix_size = 0;
        for (const std::string_view prefix : prefixes) {
            if (const std::size_t where = text.find(prefix, at); where < found) {
                found = where;
                prefix_size = prefix.size();
            }
        }
        if (found == std::string_view::npos) {
            break;
        }
        std::size_t next = found + prefix_size;
        kept.append(text.substr(at, next - at));
        // Match "<pid>-" followed by 12 lowercase hex chars from random_part() and "-".
        std::size_t digits = next;
        while (digits < text.size() && text[digits] >= '0' && text[digits] <= '9') {
            ++digits;
        }
        bool unique = digits > next && digits < text.size() && text[digits] == '-' && digits + 13 < text.size() &&
                      text[digits + 13] == '-';
        for (std::size_t i = digits + 1; unique && i < digits + 13; ++i) {
            unique = is_hex(text[i]);
        }
        at = unique ? digits + 14 : next;
    }
    kept.append(text.substr(std::min(at, text.size())));
    return kept;
}

PipeWriteError pipe_write_error(unsigned long code) {
    // Hardcoded Win32 error codes so pipe_write_error() can be unit-tested on all platforms.
    constexpr unsigned long broken_pipe = 109;           // ERROR_BROKEN_PIPE
    constexpr unsigned long no_data = 232;               // ERROR_NO_DATA (pipe closing)
    constexpr unsigned long no_system_resources = 1450;  // ERROR_NO_SYSTEM_RESOURCES
    constexpr unsigned long working_set_quota = 1453;    // ERROR_WORKING_SET_QUOTA
    constexpr unsigned long not_enough_quota = 1816;     // ERROR_NOT_ENOUGH_QUOTA
    if (code == broken_pipe || code == no_data) {
        return PipeWriteError::reader_gone;
    }
    if (code == no_system_resources || code == working_set_quota || code == not_enough_quota) {
        return PipeWriteError::try_again;
    }
    return PipeWriteError::failed;
}

std::size_t InboundPipe::read_full(void* into, std::size_t bytes) {
    auto* const start = static_cast<std::uint8_t*>(into);
    std::size_t filled = 0;
    while (filled < bytes) {
        const std::size_t got = read(start + filled, bytes - filled);
        if (got == 0) {
            break;
        }
        filled += got;
    }
    return filled;
}

}  // namespace vml::platform
