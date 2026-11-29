#include "vml/text_table.h"

#include <algorithm>
#include <cstddef>

#include "vml/python_text.h"

namespace vml {

namespace {

std::string left_justified(const std::string& text, std::size_t width) {
    const std::size_t length = python_length(text);
    return length >= width ? text : text + std::string(width - length, ' ');
}

std::string right_justified(const std::string& text, std::size_t width) {
    const std::size_t length = python_length(text);
    return length >= width ? text : std::string(width - length, ' ') + text;
}

}  // namespace

void add_table(std::vector<std::string>& lines, const std::vector<std::vector<std::string>>& rows,
               bool last_column_free) {
    std::vector<std::size_t> widths(rows.front().size(), 0);
    for (const auto& row : rows) {
        for (std::size_t column = 0; column < row.size(); ++column) {
            widths[column] = std::max(widths[column], python_length(row[column]));
        }
    }
    for (const auto& row : rows) {
        std::string line = "  " + left_justified(row[0], widths[0]);
        const std::size_t justified_end = last_column_free ? row.size() - 1 : row.size();
        for (std::size_t column = 1; column < justified_end; ++column) {
            line += "  " + right_justified(row[column], widths[column]);
        }
        if (last_column_free) {
            line += "  " + row.back();
        }
        lines.emplace_back(python_rstrip(line));
    }
}

}  // namespace vml
