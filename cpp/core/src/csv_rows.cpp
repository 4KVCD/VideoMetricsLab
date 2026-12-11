#include "vml/csv_rows.h"

#include <algorithm>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "vml/python_text.h"

namespace vml {

std::vector<CsvRow> csv_rows(std::string_view text) {
    if (text.starts_with(utf8_bom)) {
        text.remove_prefix(3);
    }
    std::vector<CsvRow> rows;
    CsvRow row{1, {}};
    std::string field;
    std::size_t line = 1;
    bool quoted = false;
    const auto end_row = [&] {
        row.fields.push_back(std::move(field));
        field.clear();
        const bool blank = std::ranges::all_of(row.fields, [](const std::string& one) {
            return python_strip(one).empty();
        });
        if (!blank) {
            rows.push_back(std::move(row));
        }
        row = CsvRow{line, {}};
    };
    for (std::size_t index = 0; index < text.size(); ++index) {
        const char c = text[index];
        if (quoted) {
            if (c == '"' && index + 1 < text.size() && text[index + 1] == '"') {
                field += '"';
                ++index;
            } else if (c == '"') {
                quoted = false;
            } else {
                line += c == '\n' ? 1 : 0;
                field += c;
            }
        } else if (c == '"') {
            quoted = true;
        } else if (c == ',') {
            row.fields.push_back(std::move(field));
            field.clear();
        } else if (c == '\r' || c == '\n') {
            if (c == '\r' && index + 1 < text.size() && text[index + 1] == '\n') {
                ++index;
            }
            ++line;
            end_row();
        } else {
            field += c;
        }
    }
    if (quoted) {
        throw std::runtime_error("line " + std::to_string(row.line) + ": a quote is not closed");
    }
    if (!field.empty() || !row.fields.empty()) {
        end_row();
    }
    return rows;
}

std::vector<std::string> csv_columns(const CsvRow& header, std::initializer_list<std::string_view> needed) {
    std::vector<std::string> columns;
    for (const std::string& field : header.fields) {
        std::string name = ascii_lower(python_strip(field));
        if (!name.empty() && std::ranges::count(columns, name) > 0) {
            throw std::runtime_error("the column " + python_string_repr(name) + " is there twice");
        }
        columns.push_back(std::move(name));
    }
    for (const std::string_view name : needed) {
        if (std::ranges::count(columns, name) == 0) {
            throw std::runtime_error("no " + std::string(name) + " column");
        }
    }
    return columns;
}

void check_csv_width(const CsvRow& row, std::size_t columns) {
    if (row.fields.size() != columns) {
        throw std::runtime_error("line " + std::to_string(row.line) + " has " + std::to_string(row.fields.size()) +
                                 " fields, the header " + std::to_string(columns));
    }
}

std::string csv_cell(const std::string& text) {
    if (text.find_first_of(",\"\r\n") == std::string::npos) {
        return text;
    }
    std::string quoted = "\"";
    for (const char c : text) {
        quoted += c == '"' ? std::string("\"\"") : std::string(1, c);
    }
    return quoted + "\"";
}

std::string csv_line(const std::vector<std::string>& cells) {
    std::string line;
    for (std::size_t i = 0; i < cells.size(); ++i) {
        line += (i == 0 ? "" : ",") + csv_cell(cells[i]);
    }
    return line + "\r\n";
}

}  // namespace vml
