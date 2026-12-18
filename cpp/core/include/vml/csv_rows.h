// RFC 4180 CSV reader and writer used by `bdrate`, `compare --batch`,
// and CSV exports.
#pragma once

#include <cstddef>
#include <initializer_list>
#include <string>
#include <string_view>
#include <vector>

namespace vml {

struct CsvRow {
    std::size_t line = 0;  // 1-based starting line number in the file
    std::vector<std::string> fields;
};

// Parses RFC 4180 CSV text (skipping any leading UTF-8 BOM). Supports quoted
// fields with embedded commas, newlines, and `""` escapes. Skips blank lines
// and all-empty rows (such as trailing ",,," exported by spreadsheets).
// Throws std::runtime_error on an unclosed quote.
std::vector<CsvRow> csv_rows(std::string_view text);

// Extracts lowercased, trimmed column names from a header row (empty string
// for unnamed columns). Throws std::runtime_error on duplicate names or if any
// name in `needed` is missing.
std::vector<std::string> csv_columns(const CsvRow& header, std::initializer_list<std::string_view> needed);
// Throws std::runtime_error (citing row.line) if `row` does not have `columns` fields.
void check_csv_width(const CsvRow& row, std::size_t columns);

// UTF-8 BOM prepended to exported CSV files so Excel opens non-ASCII names
// as UTF-8 instead of the system ANSI code page.
inline constexpr char utf8_bom[] = "\xEF\xBB\xBF";

// Escapes a CSV cell, quoting it if it contains a comma, quote, or newline.
std::string csv_cell(const std::string& text);

// Formats a row of cells as comma-separated values terminated with CRLF.
std::string csv_line(const std::vector<std::string>& cells);

}  // namespace vml
