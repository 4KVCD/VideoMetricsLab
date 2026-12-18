// Python-compatible numeric formatting for deterministic CSV/JSON exports and UI display.
#pragma once

#include <cstdint>
#include <string>

namespace vml {

// Formats `value` like Python's `repr()` (shortest round-trip decimal, ".0"
// for integers, scientific notation < 1e-4 or >= 1e16, "nan"/"inf"/"-inf").
std::string python_repr(double value);

// Formats `value` with `decimals` fractional digits using round-half-to-even
// from the exact binary value (matching Python's `"{:.Nf}"`).
std::string format_fixed(double value, int decimals);

// Rounds `value` to `decimals` decimal places matching Python's `round()`.
double python_round(double value, int decimals);

// Formats `value` with `digits` significant figures matching Python's `"{:.Ng}"`.
std::string format_general(double value, int digits = 6);

// Formats an integer with comma thousands separators (e.g. "28,800").
std::string with_thousands(long long number);

// Binary file size (1024 bytes/KB): whole KB (>= 1) below 1 MB, else MB with 1 decimal.
struct ShownSize {
    double value;
    bool megabytes;
};
ShownSize shown_size(std::uintmax_t bytes);
// English CLI formatting of shown_size() (e.g. "12 KB", "3.4 MB").
std::string file_size_text(std::uintmax_t bytes);

}  // namespace vml
