// Locale-independent Unicode case folding and whitespace trimming matching
// Qt::CaseInsensitive and QString::trimmed across OSes and CLI/GUI.
#pragma once

#include <string>
#include <string_view>

namespace vml {

// Applies Unicode simple case folding (CaseFolding.txt C and S entries,
// matching the shipped Qt Unicode version via scripts/make_case_folding.py).
// Invalid UTF-8 bytes are passed through unchanged.
std::string case_folded(std::string_view utf8);

// Strips leading and trailing Unicode whitespace (matching QChar::isSpace).
std::string_view without_surrounding_space(std::string_view utf8);

// Appends the UTF-8 encoding of `code_point` to `text`.
void append_utf8(std::string& text, char32_t code_point);

}  // namespace vml
