// A CSV file (RFC 4180): its rows read, as the bdrate command's tables and
// the compare command's --batch list are, and its lines written, as every
// CSV with names in it is.
#pragma once

#include <cstddef>
#include <initializer_list>
#include <string>
#include <string_view>
#include <vector>

namespace vml {

struct CsvRow {
    std::size_t line = 0;  // where it starts in the file, from 1
    std::vector<std::string> fields;
};

// The rows of a CSV file's text (a UTF-8 BOM skipped): fields between
// commas; a field in double quotes may hold commas, line ends and "" for a
// quote. Blank lines, and rows of empty fields (",,,", as a spreadsheet
// leaves after its data), are skipped. Throws std::runtime_error for a
// quote not closed.
std::vector<CsvRow> csv_rows(std::string_view text);

// The column names of a table's header row, in lower case and without the
// space around them; "" for a column without a name, as a spreadsheet's empty
// ones. Throws std::runtime_error for a name there twice, or one of `needed`
// missing.
std::vector<std::string> csv_columns(const CsvRow& header, std::initializer_list<std::string_view> needed);
// Throws std::runtime_error, naming the line, where `row` has not the
// header's number of fields, `columns`.
void check_csv_width(const CsvRow& row, std::size_t columns);

// A UTF-8 byte order mark, first in a CSV file people open: Excel takes one
// without it in the ANSI code page, and a name with accents reads wrong.
inline constexpr char utf8_bom[] = "\xEF\xBB\xBF";

// A cell: quoted where it holds a comma, a quote or a line break.
std::string csv_cell(const std::string& text);

// A line: the cells with a comma between them, ended with CR LF.
std::string csv_line(const std::vector<std::string>& cells);

}  // namespace vml
