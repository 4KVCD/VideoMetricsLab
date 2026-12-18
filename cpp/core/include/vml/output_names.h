// Cross-platform safe filename generation:
// - output_stem: strict ASCII identifier (`[A-Za-z0-9._-]`) for scriptable CLI/run files.
// - file_name_of: human-readable UTF-8 name sanitized for Windows rules on all OSes
//   so archives and exports stay portable.
#pragma once

#include <filesystem>
#include <set>
#include <string>
#include <vector>

namespace vml {

// Replaces characters outside `[A-Za-z0-9._-]` with `_`.
std::string safe_filename_stem(const std::string& label);
// Returns safe_filename_stem(label), or "run" if empty.
std::string output_stem(const std::string& label);
// Sanitizes UTF-8 `name` for Windows filename rules (`<>:"/\|?*` and control
// chars -> `_`, trims leading spaces and trailing spaces/dots, suffixes reserved
// device names like CON/NUL/COM1 with `_`).
std::string file_name_of(const std::string& name);

// Builds `<first>_minus_<second>` for difference CSVs, truncating each side to 60 chars.
std::string difference_label(const std::string& first, const std::string& second);

// Allocates a non-colliding path `<label><suffix>` (or `<label>_2<suffix>`, ...)
// in `folder`, checking disk and `reserved` (and inserting the chosen path).
std::filesystem::path unique_output_path(const std::filesystem::path& folder, const std::string& label,
                                         const std::string& suffix, std::set<std::filesystem::path>& reserved);
// Like unique_output_path(), choosing one shared suffix index across all
// `suffixes` so related export files stay numbered together.
std::vector<std::filesystem::path> unique_output_paths(const std::filesystem::path& folder, const std::string& label,
                                                       const std::vector<std::string>& suffixes,
                                                       std::set<std::filesystem::path>& reserved);
// Like unique_output_paths() for arbitrary filenames with extensions (inserting
// `_2`, `_3`, ... before each file's extension if any collides).
std::vector<std::filesystem::path> unique_output_names(const std::filesystem::path& folder,
                                                       const std::vector<std::string>& names,
                                                       std::set<std::filesystem::path>& reserved);

}  // namespace vml
