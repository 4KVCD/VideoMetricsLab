#include "vml/number_format.h"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdlib>
#include <stdexcept>
#include <string_view>
#include <system_error>

#include "vml/python_text.h"

namespace vml {

namespace {

// Formats NaN/Inf matching Python ("nan", "inf", "-inf") instead of platform-specific C++ output.
const char* non_finite_text(double value) {
    if (std::isnan(value)) {
        return "nan";
    }
    return value > 0 ? "inf" : "-inf";
}

// Shortest round-trip significand digits and base-10 exponent (e.g. 94.5 -> "945", exp 1).
struct ShortestDigits {
    bool negative;
    std::string digits;
    int exponent;
};

ShortestDigits shortest_digits(double value) {
    char buffer[32];  // Longest scientific form is "-1.2345678901234567e-308" (24 chars).
    const auto [end, error] = std::to_chars(buffer, buffer + sizeof buffer, value, std::chars_format::scientific);
    if (error != std::errc()) {
        throw std::runtime_error("a number could not be written as text");
    }
    // Parse "[-]d[.ddd]e(+|-)xx".
    std::string_view text(buffer, static_cast<std::size_t>(end - buffer));
    ShortestDigits result{false, {}, 0};
    if (text.front() == '-') {
        result.negative = true;
        text.remove_prefix(1);
    }
    const std::size_t e = text.find('e');
    for (const char c : text.substr(0, e)) {
        if (c != '.') {
            result.digits += c;
        }
    }
    const std::string_view exponent = text.substr(e + 1);
    for (const char c : exponent.substr(1)) {  // Exponent digits after '+' or '-'.
        result.exponent = result.exponent * 10 + (c - '0');
    }
    if (exponent.front() == '-') {
        result.exponent = -result.exponent;
    }
    return result;
}

}  // namespace

std::string python_repr(double value) {
    if (!std::isfinite(value)) {
        return non_finite_text(value);
    }
    const ShortestDigits number = shortest_digits(value);
    const std::string& digits = number.digits;
    std::string text = number.negative ? "-" : "";

    // Match Python's format_float_short (pystrtod.c): use fixed form when -4 < point <= 16, else scientific.
    const int point = number.exponent + 1;
    if (-4 < point && point <= 16) {
        if (point <= 0) {  // e.g. 0.000123
            text += "0." + std::string(static_cast<std::size_t>(-point), '0') + digits;
        } else if (static_cast<std::size_t>(point) >= digits.size()) {  // e.g. 90.0, 1000.0
            text += digits + std::string(static_cast<std::size_t>(point) - digits.size(), '0') + ".0";
        } else {  // e.g. 94.5
            text += digits.substr(0, static_cast<std::size_t>(point)) + "." +
                    digits.substr(static_cast<std::size_t>(point));
        }
        return text;
    }
    // Scientific form with explicit sign and at least 2 exponent digits (e.g. 1.5e-05, 1e+16).
    text += digits.front();
    if (digits.size() > 1) {
        text += "." + digits.substr(1);
    }
    const int magnitude = std::abs(number.exponent);
    text += number.exponent < 0 ? "e-" : "e+";
    if (magnitude < 10) {
        text += '0';
    }
    text += std::to_string(magnitude);
    return text;
}

double python_round(double value, int decimals) {
    return python_float(format_fixed(value, decimals)).value_or(value);
}

std::string format_fixed(double value, int decimals) {
    if (!std::isfinite(value)) {
        return non_finite_text(value);
    }
    // std::to_chars rounds from the exact binary value, matching Python's formatting.
    char buffer[400];  // DBL_MAX has 309 integer digits.
    const auto [end, error] =
        std::to_chars(buffer, buffer + sizeof buffer, value, std::chars_format::fixed, decimals);
    if (error != std::errc()) {
        throw std::runtime_error("a number could not be written as text");
    }
    return std::string(buffer, end);
}

std::string format_general(double value, int digits) {
    if (!std::isfinite(value)) {
        return non_finite_text(value);
    }
    // Matches printf "%.*g" / Python "g" formatting.
    char buffer[64];
    const auto [end, error] =
        std::to_chars(buffer, buffer + sizeof buffer, value, std::chars_format::general, digits);
    if (error != std::errc()) {
        throw std::runtime_error("a number could not be written as text");
    }
    return std::string(buffer, end);
}

std::string with_thousands(long long number) {
    std::string digits = std::to_string(number < 0 ? -number : number);
    for (int at = static_cast<int>(digits.size()) - 3; at > 0; at -= 3) {
        digits.insert(static_cast<std::size_t>(at), ",");
    }
    return (number < 0 ? "-" : "") + digits;
}

ShownSize shown_size(std::uintmax_t bytes) {
    constexpr std::uintmax_t megabyte = 1048576;
    const double size = static_cast<double>(bytes);
    return bytes < megabyte ? ShownSize{std::max(1.0, size / 1024.0), false} : ShownSize{size / megabyte, true};
}

std::string file_size_text(std::uintmax_t bytes) {
    const ShownSize size = shown_size(bytes);
    return size.megabytes ? format_fixed(size.value, 1) + " MB" : format_fixed(size.value, 0) + " KB";
}

}  // namespace vml
