// The paths a command is given: read as Python reads them, the videos their
// patterns find, and whether two name the same file.
#pragma once

#include <filesystem>
#include <optional>
#include <string>
#include <vector>

#include "vml/platform/system.h"

namespace vml::cli {

// A path as Python's Path(text) gives it: the system's separators, repeated
// separators and "." parts dropped, no separator at the end.
std::filesystem::path python_path(const std::string& text);

using platform::absolute_path;

// A path resolved, as Python's path.resolve() resolves it: links followed, made
// absolute; one that cannot be followed, only made absolute.
std::filesystem::path resolved_path(const std::filesystem::path& path);

// A path resolved (links followed, made absolute) as text that is equal for
// two paths of the same file, as Python compares path.resolve() with another:
// on Windows ignoring case.
std::string resolved(const std::filesystem::path& path);

// The test videos named, made absolute (absolute_path): each file as given,
// and what each pattern finds, in name order; the reference and files
// already listed are left out of what patterns find. A pattern that finds
// nothing is kept, to be reported as a video not compared (found_nothing).
std::vector<std::filesystem::path> expand_tests(const std::vector<std::string>& patterns,
                                                const std::filesystem::path& reference);
// expand_tests for any command's videos: `excluded` (if any) left out of what
// patterns find, as the reference is.
std::vector<std::filesystem::path> expand_videos(const std::vector<std::string>& patterns,
                                                 const std::optional<std::filesystem::path>& excluded);
// Why a path expand_videos gave is not read, if it is a pattern it kept
// because the pattern found no file: ffprobe would only call it an invalid
// argument.
std::optional<std::string> found_nothing(const std::filesystem::path& path);

}  // namespace vml::cli
