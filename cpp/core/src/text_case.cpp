#include "vml/text_case.h"

#include <algorithm>
#include <array>
#include <optional>

namespace vml {

namespace {

// Code points first, first + step, ... last, which fold to code points at the same distance: `to` for `first`.
struct FoldingRange {
    char32_t first;
    char32_t last;
    char32_t step;
    char32_t to;
};

constexpr FoldingRange foldings[] = {
#include "case_folding.inc"
};

static_assert(std::ranges::adjacent_find(foldings, [](const FoldingRange& range, const FoldingRange& next) {
                  return range.last >= next.first;
              }) == std::end(foldings), "the ranges are not sorted, or two overlap");

char32_t folded(char32_t code_point) {
    const auto range = std::ranges::lower_bound(foldings, code_point, {}, &FoldingRange::last);
    if (range == std::end(foldings) || code_point < range->first || (code_point - range->first) % range->step != 0) {
        return code_point;
    }
    return range->to + (code_point - range->first);
}

// Decoded UTF-8 code point and its byte length; nullopt on invalid sequences
// (overlong encodings, surrogates, > U+10FFFF, or truncated bytes).
struct Decoded {
    char32_t code_point = 0;
    std::size_t bytes = 0;
};

std::optional<Decoded> decode(std::string_view text) {
    const auto byte = [&text](std::size_t at) { return static_cast<unsigned char>(text[at]); };
    const unsigned char lead = byte(0);
    if (lead < 0x80) {
        return Decoded{lead, 1};
    }
    // High bits of the lead byte encode byte length; `least` rejects overlong encodings.
    struct Lead {
        unsigned char mask;
        unsigned char marker;
        std::size_t length;
        char32_t least;
    };
    constexpr Lead leads[] = {{0xE0, 0xC0, 2, 0x80}, {0xF0, 0xE0, 3, 0x800}, {0xF8, 0xF0, 4, 0x10000}};
    const auto form = std::ranges::find_if(leads, [lead](const Lead& one) { return (lead & one.mask) == one.marker; });
    if (form == std::end(leads) || text.size() < form->length) {
        return std::nullopt;
    }
    const std::size_t length = form->length;
    const char32_t least = form->least;
    char32_t code_point = lead & static_cast<unsigned char>(~form->mask);
    for (std::size_t at = 1; at < length; ++at) {
        if ((byte(at) & 0xC0) != 0x80) {
            return std::nullopt;
        }
        code_point = (code_point << 6) | (byte(at) & 0x3F);
    }
    if (code_point < least || code_point > 0x10FFFF || (code_point >= 0xD800 && code_point <= 0xDFFF)) {
        return std::nullopt;
    }
    return Decoded{code_point, length};
}

// Matches QChar::isSpace: U+0009..U+000D, U+0020, U+0085, and Unicode Zs/Zl/Zp categories.
bool is_space(char32_t code_point) {
    constexpr std::array<char32_t, 9> separators{0x00A0, 0x1680, 0x2028, 0x2029, 0x202F,
                                                 0x205F, 0x3000, 0x0085, 0x0020};
    return (code_point >= 0x09 && code_point <= 0x0D) || (code_point >= 0x2000 && code_point <= 0x200A) ||
           std::ranges::find(separators, code_point) != separators.end();
}

}  // namespace

void append_utf8(std::string& text, char32_t code_point) {
    if (code_point < 0x80) {
        text += static_cast<char>(code_point);
    } else if (code_point < 0x800) {
        text += static_cast<char>(0xC0 | (code_point >> 6));
        text += static_cast<char>(0x80 | (code_point & 0x3F));
    } else if (code_point < 0x10000) {
        text += static_cast<char>(0xE0 | (code_point >> 12));
        text += static_cast<char>(0x80 | ((code_point >> 6) & 0x3F));
        text += static_cast<char>(0x80 | (code_point & 0x3F));
    } else {
        text += static_cast<char>(0xF0 | (code_point >> 18));
        text += static_cast<char>(0x80 | ((code_point >> 12) & 0x3F));
        text += static_cast<char>(0x80 | ((code_point >> 6) & 0x3F));
        text += static_cast<char>(0x80 | (code_point & 0x3F));
    }
}

std::string case_folded(std::string_view utf8) {
    std::string text;
    text.reserve(utf8.size());
    while (!utf8.empty()) {
        if (const std::optional<Decoded> read = decode(utf8)) {
            append_utf8(text, folded(read->code_point));
            utf8.remove_prefix(read->bytes);
        } else {
            text += utf8.front();  // Pass invalid UTF-8 bytes through unchanged.
            utf8.remove_prefix(1);
        }
    }
    return text;
}

std::string_view without_surrounding_space(std::string_view utf8) {
    while (!utf8.empty()) {
        const std::optional<Decoded> read = decode(utf8);
        if (!read || !is_space(read->code_point)) {
            break;
        }
        utf8.remove_prefix(read->bytes);
    }
    // Walk backward from the end to the last UTF-8 lead byte.
    while (!utf8.empty()) {
        std::size_t start = utf8.size() - 1;
        while (start > 0 && utf8.size() - start < 4 && (static_cast<unsigned char>(utf8[start]) & 0xC0) == 0x80) {
            --start;
        }
        const std::optional<Decoded> read = decode(utf8.substr(start));
        if (!read || read->bytes != utf8.size() - start || !is_space(read->code_point)) {
            break;
        }
        utf8.remove_suffix(read->bytes);
    }
    return utf8;
}

}  // namespace vml
