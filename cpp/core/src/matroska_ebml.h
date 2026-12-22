#pragma once
// Internal Matroska (EBML) parsing helpers shared by av2_stream.cpp and matroska.cpp.

#include <cstdint>
#include <istream>
#include <optional>
#include <string_view>

namespace vml::matroska {

// EBML element IDs and constants (IDs preserve the VINT length marker; sizes strip it; all-ones size = unknown).
namespace mkv {
constexpr std::uint64_t ebml = 0x1A45DFA3, segment = 0x18538067, info = 0x1549A966, timecode_scale = 0x2AD7B1,
                        writing_app = 0x5741,
                        tracks = 0x1654AE6B, track_entry = 0xAE, track_number = 0xD7, codec_id = 0x86, video = 0xE0,
                        default_duration = 0x23E383, content_encodings = 0x6D80, pixel_width = 0xB0,
                        pixel_height = 0xBA, colour = 0x55B0, matrix_coefficients = 0x55B1, colour_range = 0x55B9,
                        transfer_characteristics = 0x55BA, primaries = 0x55BB,
                        cluster = 0x1F43B675, timecode = 0xE7,
                        block_group = 0xA0, block = 0xA1, simple_block = 0xA3;
constexpr std::uint64_t unknown_size = ~0ULL;
constexpr std::string_view av2_codec = "V_AV2";
constexpr long long default_timecode_scale = 1'000'000;  // 1 ms per tick (in nanoseconds).
}  // namespace mkv

// Reads an EBML variable-length integer up to `longest` bytes from `next` (-1 on EOF).
// Keeps the VINT marker for IDs; strips it for sizes and maps all-ones sizes to mkv::unknown_size.
template <typename NextByte>
std::optional<std::uint64_t> ebml_number(NextByte next, bool is_id, int longest) {
    const int first = next();
    if (first <= 0) {
        return std::nullopt;  // EOF or invalid >8-byte VINT.
    }
    int length = 1;
    while (!(first & (0x80 >> (length - 1)))) {
        length++;
    }
    if (length > longest) {
        return std::nullopt;
    }
    const std::uint64_t value_bits = static_cast<std::uint64_t>(first) & (0xFFu >> length);
    std::uint64_t value = is_id ? static_cast<std::uint64_t>(first) : value_bits;
    bool all_ones = value_bits == (0xFFu >> length);
    for (int i = 1; i < length; i++) {
        const int byte = next();
        if (byte < 0) {
            return std::nullopt;
        }
        value = (value << 8) | static_cast<std::uint64_t>(byte);
        all_ones = all_ones && byte == 0xFF;
    }
    return !is_id && all_ones ? mkv::unknown_size : value;
}

struct Element {
    std::uint64_t id = 0;
    std::uint64_t size = 0;  // mkv::unknown_size if unspecified.
};

inline std::optional<Element> read_element(std::istream& in) {
    const auto next = [&in] {
        const int byte = in.get();
        return byte == std::char_traits<char>::eof() ? -1 : byte;
    };
    const std::optional<std::uint64_t> id = ebml_number(next, true, 4);
    const std::optional<std::uint64_t> size = id ? ebml_number(next, false, 8) : std::nullopt;
    if (!size) {
        return std::nullopt;
    }
    return Element{*id, *size};
}

// Reads a big-endian unsigned integer element payload (up to 8 bytes).
inline std::optional<std::uint64_t> read_unsigned(std::istream& in, std::uint64_t size) {
    if (size > 8) {
        return std::nullopt;
    }
    std::uint64_t value = 0;
    for (std::uint64_t i = 0; i < size; i++) {
        const int byte = in.get();
        if (byte == std::char_traits<char>::eof()) {
            return std::nullopt;
        }
        value = (value << 8) | static_cast<std::uint64_t>(byte);
    }
    return value;
}

inline std::int64_t position(std::istream& in) { return static_cast<std::int64_t>(in.tellg()); }

// Stream offset immediately after `element`'s payload.
inline std::int64_t end_of(std::istream& in, const Element& element) {
    return position(in) + static_cast<std::int64_t>(element.size);
}


// Invokes `read(child)` for each child element up to `end`, seeking past each child afterward.
// Returns false on malformed elements or if `read` returns false.
template <typename Read>
bool each_child(std::istream& in, std::int64_t end, Read read) {
    while (in && position(in) < end) {
        const std::optional<Element> child = read_element(in);
        if (!child || child->size == mkv::unknown_size) {
            return false;
        }
        const std::int64_t child_end = end_of(in, *child);
        if (child_end > end || !read(*child)) {
            return false;
        }
        in.clear();
        in.seekg(child_end);
    }
    return static_cast<bool>(in);
}


}  // namespace vml::matroska
