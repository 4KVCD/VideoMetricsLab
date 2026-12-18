#pragma once

#include <filesystem>
#include <istream>
#include <optional>
#include <string>

namespace vml {

// Reads Segment Info's `WritingApp` (e.g., "mkvmerge v94.0", "Lavf61.7.100")
// from the header of a Matroska/WebM file. Needed because ffprobe exposes the
// `ENCODER` tag (which mkvmerge copies from its input) rather than `WritingApp`.
// Returns std::nullopt if not Matroska, missing, or malformed.
std::optional<std::string> matroska_writing_app(std::istream& in);
std::optional<std::string> matroska_writing_app(const std::filesystem::path& path);

}  // namespace vml
