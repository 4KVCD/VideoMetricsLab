// Creates deflated `.zip` archives from in-memory file entries (used for GUI
// graph/report exports and log bundles).
#pragma once

#include <filesystem>
#include <string>
#include <utility>
#include <vector>

namespace vml {

// Writes `files` as (archive_name, bytes) entries in order into a deflated
// `.zip` at `destination`, replacing any existing file. Throws std::runtime_error on failure.
void write_zip(const std::filesystem::path& destination, const std::vector<std::pair<std::string, std::string>>& files);

}  // namespace vml
