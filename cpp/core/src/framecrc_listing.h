// Parser for FFmpeg `framecrc` packet listings (header `#tb 0: N/D` followed by
// per-packet CSV lines). Private to vml_core.
#pragma once

#include <array>
#include <charconv>
#include <cstddef>
#include <istream>
#include <limits>
#include <optional>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>

#include "vml/python_text.h"

namespace vml::framecrc {

// The timestamp FFmpeg writes for none (AV_NOPTS_VALUE).
inline constexpr long long no_time = std::numeric_limits<long long>::min();

// Reads the next complete LF-terminated line. Rejects a truncated final line
// (without '\n') because a cut-off line missing "F=0x0" would look like a keyframe.
inline bool next_line(std::istream& listing, std::string& line) {
    return std::getline(listing, line) && !listing.eof();
}

// Parsed fields of a stream-0 packet line ("0, dts, pts, duration, size, 0xcrc [, F=flags]").
struct Packet {
    std::string_view dts, pts, duration, size;
    std::optional<std::string_view> flags;  // hex flags (e.g. "0x4"), or nullopt for plain keyframes
};

// Parses a stream-0 packet line; returns nullopt for headers or other streams.
inline std::optional<Packet> packet_of(std::string_view line) {
    std::array<std::string_view, 6> fields;
    const auto next_field = [&line]() -> std::optional<std::string_view> {
        if (line.data() == nullptr) {
            return std::nullopt;
        }
        const std::size_t comma = line.find(',');
        const std::string_view field = python_strip(line.substr(0, comma));
        line = comma == std::string_view::npos ? std::string_view() : line.substr(comma + 1);
        return field;
    };
    for (std::string_view& field : fields) {
        const std::optional<std::string_view> found = next_field();
        if (!found) {
            return std::nullopt;
        }
        field = *found;
    }
    if (fields[0] != "0") {
        return std::nullopt;
    }
    Packet packet{fields[1], fields[2], fields[3], fields[4], std::nullopt};
    while (const std::optional<std::string_view> field = next_field()) {
        if (field->starts_with("F=")) {
            packet.flags = field->substr(2);
            break;
        }
    }
    return packet;
}

// The numerator and denominator of the header's time base line, "#tb 0: 1/1000"; nothing for any other line.
inline std::optional<std::pair<std::string_view, std::string_view>> time_base_of(std::string_view line) {
    constexpr std::string_view start = "#tb 0:";
    line = python_strip(line);
    const std::size_t slash = line.find('/');
    if (!line.starts_with(start) || slash == std::string_view::npos) {
        return std::nullopt;
    }
    return std::pair{python_strip(line.substr(start.size(), slash - start.size())),
                     python_strip(line.substr(slash + 1))};
}

// The time of a line's dts or pts; nothing where the packet has none.
inline std::optional<long long> time_in(std::string_view text) {
    const std::optional<long long> time = python_int(text);
    return time == no_time ? std::nullopt : time;
}

// Parses a base-16 integer with optional "0x" prefix (for FFmpeg flags/CRCs).
inline std::optional<long long> hex_int(std::string_view text) {
    text = python_strip(text);
    if (text.starts_with("0x") || text.starts_with("0X")) {
        text.remove_prefix(2);
    }
    long long value = 0;
    const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value, 16);
    if (text.empty() || error != std::errc() || end != text.data() + text.size()) {
        return std::nullopt;
    }
    return value;
}

}  // namespace vml::framecrc
