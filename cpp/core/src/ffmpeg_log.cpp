#include "vml/ffmpeg_log.h"

#include "vml/platform/pipe.h"

namespace vml {

namespace {

// Returns true if `text` is a hexadecimal pointer address (with optional 0x prefix).
bool is_address(std::string_view text) {
    if (text.starts_with("0x") || text.starts_with("0X")) {
        text.remove_prefix(2);
    }
    return !text.empty() && text.find_first_not_of("0123456789abcdefABCDEF") == std::string_view::npos;
}

// Matches FFmpeg's final progress summary line (printed even with -nostats).
bool is_progress_line(std::string_view line) {
    return (line.starts_with("frame=") || line.starts_with("size=")) && line.find(" speed=") != std::string_view::npos;
}

}  // namespace

std::string without_log_addresses(std::string_view line) {
    // Strip leading "[name @ 0xADDR]" context prefixes; stop at any other bracket.
    std::string kept;
    while (line.starts_with('[')) {
        const std::size_t end = line.find(']');
        if (end == std::string_view::npos) {
            break;
        }
        const std::string_view inside = line.substr(1, end - 1);
        const std::size_t at = inside.rfind(" @ ");
        if (at == std::string_view::npos || !is_address(inside.substr(at + 3)) ||
            (end + 1 < line.size() && line[end + 1] != ' ')) {
            break;
        }
        kept.append("[").append(inside.substr(0, at)).append("]");
        if (end + 1 == line.size()) {
            return kept;  // only contexts
        }
        kept += ' ';
        line.remove_prefix(end + 2);
    }
    return kept.append(line);
}

std::string repeatable_ffmpeg_text(std::string_view text) {
    std::string kept;
    kept.reserve(text.size());
    while (!text.empty()) {
        const std::size_t end = text.find('\n');
        const std::string_view line = text.substr(0, end);
        if (!is_progress_line(line)) {
            kept.append(without_log_addresses(line));
            if (end != std::string_view::npos) {
                kept += '\n';
            }
        }
        if (end == std::string_view::npos) {
            break;
        }
        text.remove_prefix(end + 1);
    }
    return platform::without_pipe_ids(kept);
}

}  // namespace vml
