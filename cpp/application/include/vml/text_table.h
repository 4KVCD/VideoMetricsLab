// Plain-text column-aligned table formatter used by CLI commands.
#pragma once

#include <string>
#include <vector>

namespace vml {

// Appends formatted table rows to `lines`: column 0 left-aligned, middle
// columns right-aligned, last column left-aligned when `last_column_free` is
// true, two-space column gutters, trailing spaces stripped.
void add_table(std::vector<std::string>& lines, const std::vector<std::vector<std::string>>& rows,
               bool last_column_free);

}  // namespace vml
