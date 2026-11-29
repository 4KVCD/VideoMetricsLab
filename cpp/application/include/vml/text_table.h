// Tables as text: the command line's tables (its results, target's, the
// quality gates'), its columns lined up as Python's str.ljust / rjust do.
#pragma once

#include <string>
#include <vector>

namespace vml {

// Table rows as lines: the first column left-justified, the others right,
// the last as it is, two spaces between, trailing spaces cut.
void add_table(std::vector<std::string>& lines, const std::vector<std::vector<std::string>>& rows,
               bool last_column_free);

}  // namespace vml
