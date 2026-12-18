// Python-compatible text parsing, trimming, splitting, and quoting utilities.
#pragma once

#include <cstddef>
#include <filesystem>
#include <initializer_list>
#include <optional>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

namespace vml {

// Parses a float matching Python's `float()` (allows whitespace, underscores,
// case-insensitive `inf`/`infinity`/`nan`), or std::nullopt on failure.
std::optional<double> python_float(std::string_view text);

// Parses a base-10 64-bit integer matching Python's `int()` (allows whitespace
// and digit underscores), or std::nullopt on failure/overflow.
std::optional<long long> python_int(std::string_view text);

// Replaces invalid UTF-8 byte sequences with U+FFFD (`errors="replace"`).
std::string replace_invalid_utf8(std::string_view text);

// ASCII-only lowercasing (leaves non-ASCII UTF-8 bytes untouched).
std::string ascii_lower(std::string_view text);

// ASCII-only uppercasing (leaves non-ASCII UTF-8 bytes untouched).
std::string ascii_upper(std::string_view text);

// Strips leading/trailing ASCII whitespace including 0x1C-0x1F (like `str.strip()`).
std::string_view python_strip(std::string_view text);

// Strips trailing ASCII whitespace including 0x1C-0x1F (like `str.rstrip()`).
std::string_view python_rstrip(std::string_view text);

// Trims trailing whitespace and a final period so sentence errors fit inline in brackets.
std::string_view without_full_stop(std::string_view sentence);

// Returns the first `count` UTF-8 code points (`text[:count]`).
std::string first_characters(std::string_view text, std::size_t count);

// Returns the last `count` UTF-8 code points (`text[-count:]`).
std::string last_characters(std::string_view text, std::size_t count);

// Splits on commas, trims each part, and omits empty entries.
std::vector<std::string> comma_parts(std::string_view text);

// Joins a range of strings/string_views with `separator`.
template <typename Parts>
std::string join(const Parts& parts, std::string_view separator) {
    std::string joined;
    bool first = true;
    for (const auto& part : parts) {
        if (!first) {
            joined += separator;
        }
        joined += part;
        first = false;
    }
    return joined;
}

// Initializer-list overload of join().
inline std::string join(std::initializer_list<std::string_view> parts, std::string_view separator) {
    return join<std::initializer_list<std::string_view>>(parts, separator);
}

// Formats a string like Python's `repr()` (single-quoted unless containing `'`
// without `"`, escaping ASCII control characters).
std::string python_string_repr(std::string_view text);

// Formats a filesystem error like Python's `OSError` (`[Errno N]` or `[WinError N]`).
std::string python_os_error(const std::error_code& error, const std::filesystem::path& path);

// Splits well-formed UTF-8 into lines matching Python's `str.splitlines()`.
std::vector<std::string_view> python_splitlines(std::string_view text);

// Counts UTF-8 code points in well-formed text (matching Python's `len()`).
std::size_t python_length(std::string_view text);

// Quotes a command line using Microsoft CRT rules (matching `subprocess.list2cmdline`).
std::string python_list2cmdline(const std::vector<std::string>& arguments);

}  // namespace vml
