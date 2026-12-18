// Selection, checksum parsing, and extraction logic for downloading Windows
// x64 GPL FFmpeg-Builds releases into an app-managed directory (kept Qt-free
// for unit testing; actual HTTP download is performed by the GUI).
#pragma once

#include <filesystem>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>

#include "vml/cancel.h"

namespace vml {

// GitHub API endpoint for the latest FFmpeg-Builds release metadata.
inline constexpr std::string_view ffmpeg_builds_release_url =
    "https://api.github.com/repos/FFmpeg-Builds/FFmpeg-Builds/releases/latest";

// Metadata for a downloadable FFmpeg release archive.
struct FfmpegBuild {
    std::string name;     // archive filename, e.g. "ffmpeg-n9.0-latest-win64-gpl-9.0.zip"
    std::string version;  // parsed version string, e.g. "9.0"
    std::string url;      // direct download URL
    long long size = 0;   // archive size in bytes
    // Lowercase hex SHA-256 from release metadata; empty if fallback to `checksums_url` is needed.
    std::string sha256;
    std::string checksums_url;  // release's checksums.sha256 URL, if present
};

// Selects the newest stable (non-master) Windows x64 static GPL build meeting
// minimum_ffmpeg_version from GitHub's release JSON, or std::nullopt.
std::optional<FfmpegBuild> choose_ffmpeg_build(const std::string& release_json);

// Extracts the lowercase SHA-256 for `name` from a sha256sum-formatted list
// ("<hex>  <filename>"), or std::nullopt if absent.
std::optional<std::string> checksum_from_list(const std::string& text, std::string_view name);

// Extracts the lowercase hex SHA-256 from a GitHub asset digest ("sha256:<hex>"),
// or std::nullopt if malformed or another algorithm.
std::optional<std::string> sha256_from_digest(std::string_view digest);

class FfmpegUnpackError : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

// Extracts only ffmpeg.exe and ffprobe.exe from `zip`'s top-level bin/ folder
// into `folder`, staging each via `<name>.part` so replacement is all-or-nothing.
// Throws FfmpegUnpackError on I/O or missing-entry errors, or Cancelled.
void unpack_ffmpeg(const std::filesystem::path& zip, const std::filesystem::path& folder,
                   const CancelToken& cancel);

}  // namespace vml
