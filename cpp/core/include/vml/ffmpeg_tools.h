// Discovery and version/capability validation for FFmpeg and ffprobe executables.
#pragma once

#include <filesystem>
#include <initializer_list>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "vml/settings.h"

namespace vml {

// Stream specifier selecting the first non-attached-picture video stream
// ("V" excludes embedded cover art that "v:0" could match).
inline constexpr std::string_view video_stream = "V:0";

// Formats a video path as an absolute path for FFmpeg `-i` (FFmpeg may run in
// a temporary working directory).
std::string input_path(const std::filesystem::path& path);

// Input flag passed to FFmpeg when decoding for comparison: disables software
// autorotation so FFmpeg matches hardware and in-app decoders (videos are
// compared as stored; mismatched rotations are rejected by geometry.h).
inline constexpr const char* as_stored = "-noautorotate";

// Builds a standard FFmpeg command prefix: executable, `-nostdin`, `-hide_banner`, then `flags`.
std::vector<std::string> ffmpeg_command_start(const std::string& ffmpeg, std::initializer_list<std::string> flags);

// Minimum supported FFmpeg major version.
inline const std::vector<int> minimum_ffmpeg_version{9};

// Locates `name` ("ffmpeg" or "ffprobe") by searching: Settings folder,
// Homebrew ffmpeg-full (macOS), PATH, common install directories (winget /
// Finder-launched macOS apps), and finally the bare name. Cached until
// check_tools() is called. Thread-safe.
std::string find_tool(std::string_view name, const Settings& settings);

// macOS test override: colon-separated search directories replacing Homebrew
// and MacPorts paths in find_tool().
inline constexpr std::string_view ffmpeg_folders_variable = "VML_FFMPEG_FOLDERS";

#ifdef __APPLE__
// Directories searched before PATH on macOS: Homebrew's keg-only ffmpeg-full
// (/opt/homebrew on Apple Silicon, /usr/local on Intel), which includes zscale
// (zimg). Empty if ffmpeg_folders_variable is set.
std::vector<std::filesystem::path> mac_preferred_ffmpeg_folders();
#endif

// Returns true if `ffmpeg -hide_banner -filters` output lists filter `name`.
bool lists_filter(std::string_view filters_output, std::string_view name);

// Checks whether `ffmpeg` includes the `zscale` filter (needed for HDR-to-SDR
// preview tone-mapping in Video Compare, not for scoring). Returns std::nullopt
// if FFmpeg cannot be run.
std::optional<bool> ffmpeg_has_zscale(const std::string& ffmpeg);

// User-facing explanation when HDR-to-SDR conversion fails due to missing zscale
// (includes install guidance on macOS).
std::string missing_zscale_text();

// Translates known FFmpeg errors (such as missing zscale) into user-friendly
// messages; returns `error` unchanged otherwise.
std::string explain_ffmpeg_error(const std::string& error);

// Parses a numeric version (e.g., {9, 0, 1}) from `-version` output; returns
// std::nullopt for development builds (e.g., "N-113411-g1234567").
std::optional<std::vector<int>> parse_version(std::string_view version_output);

// Formats a parsed version as "9.0.1", or "unknown" if absent.
std::string format_version(const std::optional<std::vector<int>>& version);

// Extracts the build identifier following "ffmpeg version" (e.g.,
// "9.1-full_build-www.gyan.dev") to distinguish builds of the same version,
// or "" if absent.
std::string parse_build(std::string_view version_output);

// Verification result for a single tool (ffmpeg or ffprobe).
struct ToolStatus {
    std::string name;
    std::string path;
    bool runnable = false;
    std::optional<std::vector<int>> version;
    std::string build;  // parse_build() result, or ""
    std::string error;
};

// Combined verification results for FFmpeg and ffprobe.
struct ToolsStatus {
    ToolStatus ffmpeg;
    ToolStatus ffprobe;

    // User-facing list of blocking problems; empty if both tools are usable.
    std::vector<std::string> problems() const;
    bool ok() const { return problems().empty(); }
};

// Verifies tool availability and version by running `<tool> -version`.
ToolStatus check_tool(std::string_view name, const Settings& settings);
ToolsStatus check_tools(const Settings& settings);

// Two-phase version of check_tools() so callers can resolve paths quickly and
// overlap `-version` checks with video probing before trusting tool output.
struct ToolPaths {
    std::string ffmpeg;
    std::string ffprobe;
};
ToolPaths find_tools(const Settings& settings);
ToolsStatus check_found_tools(const ToolPaths& paths);

}  // namespace vml
