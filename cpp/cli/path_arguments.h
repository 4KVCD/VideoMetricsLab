// CLI path normalization, glob expansion, and file-identity comparison helpers.
#pragma once

#include <filesystem>
#include <optional>
#include <string>
#include <vector>

#include "vml/platform/system.h"

namespace vml::cli {

// Normalizes `text` like Python's pathlib.Path(text): native separators,
// collapsed redundant separators and "." components, and no trailing separator.
std::filesystem::path python_path(const std::string& text);

using platform::absolute_path;

// Resolves symlinks and makes `path` absolute (like Python's Path.resolve());
// falls back to absolute_path() if symlink resolution fails.
std::filesystem::path resolved_path(const std::filesystem::path& path);

// Returns a canonical string key for file equality (resolved_path(), case-folded on Windows).
std::string resolved(const std::filesystem::path& path);

// Expands test video paths and globs (in sorted name order), deduplicating
// against `reference` and already-listed files. Unmatched glob patterns are
// kept in the result so they can be reported via found_nothing().
std::vector<std::filesystem::path> expand_tests(const std::vector<std::string>& patterns,
                                                const std::filesystem::path& reference);
// General video glob expansion, optionally excluding `excluded` from glob matches.
std::vector<std::filesystem::path> expand_videos(const std::vector<std::string>& patterns,
                                                 const std::optional<std::filesystem::path>& excluded);
// Returns an error message if `path` is an unmatched glob preserved by
// expand_videos(), or std::nullopt if it is a normal file path.
std::optional<std::string> found_nothing(const std::filesystem::path& path);

}  // namespace vml::cli
