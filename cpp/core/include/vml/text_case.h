// Text compared as a person reads it, the same on every OS and in both
// programs: case and the white space at either end ignored by Unicode's own
// rules (not the C library's locale, not the OS's), as the window's Qt does
// (Qt::CaseInsensitive, QString::trimmed).
#pragma once

#include <string>
#include <string_view>

namespace vml {

// `utf8` with each code point case-folded by Unicode's simple case folding
// (CaseFolding.txt's C and S lines, of the Unicode version the shipped Qt
// folds by: scripts/make_case_folding.py). One code point folds to one, so a
// text holds another exactly when their folded forms do. Bytes that are not
// UTF-8 (a Linux file name's) are kept as they are.
std::string case_folded(std::string_view utf8);

// `utf8` without the white space at either end: what QChar::isSpace calls
// space (tab to carriage return, U+0085, and Unicode's space, line and
// paragraph separators).
std::string_view without_surrounding_space(std::string_view utf8);

// Adds the UTF-8 encoding of one code point.
void append_utf8(std::string& text, char32_t code_point);

}  // namespace vml
