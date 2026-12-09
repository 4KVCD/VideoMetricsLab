// Finding FFmpeg and ffprobe, and checking that they run and are new enough.
// A port of vmaf_app/core/ffmpeg_locate.py.
#pragma once

#include <filesystem>
#include <initializer_list>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "vml/settings.h"

namespace vml {

// The stream every command reads from a file: the first video stream that
// is not a picture. FFmpeg lists cover art as a video stream too ("v:0"
// could be the cover); "V" leaves pictures out.
inline constexpr std::string_view video_stream = "V:0";

// A video's path for FFmpeg's -i: absolute, as Python's Path.resolve()
// makes it, because FFmpeg may run in a folder of its own (a plain
// argument, so a Windows path with its drive works).
std::string input_path(const std::filesystem::path& path);

// The input option every FFmpeg that decodes a video for comparing takes: it
// would otherwise turn a video with a rotation tag, in software only. The app's
// own decoders and FFmpeg's hardware decoders do not, so the same file would
// give each route other pictures. Videos are compared as stored; a pair stored
// at different rotations is refused (geometry.h's pair_problem).
inline constexpr const char* as_stored = "-noautorotate";

// How most of the app's FFmpeg commands start: FFmpeg, not reading the app's
// standard input, without its banner, then `flags`.
std::vector<std::string> ffmpeg_command_start(const std::string& ffmpeg, std::initializer_list<std::string> flags);

// The oldest FFmpeg the app's filter graphs work with.
inline const std::vector<int> minimum_ffmpeg_version{9};

// The program to run for `name` ("ffmpeg" or "ffprobe"): in the folder chosen
// in Settings, then (macOS) in Homebrew's ffmpeg-full, then on the PATH, then
// in common install folders (a newly installed winget package is not on the
// PATH of programs already running; on macOS, Homebrew's folder is not on the
// PATH of an app the Finder opens); else the bare name, in case it is on the
// PATH by the time it runs. What it finds is remembered (while the file is
// there) until the tools are next checked (check_tools). Thread-safe.
std::string find_tool(std::string_view name, const Settings& settings);

// On macOS, the folders find_tool looks in after the PATH, separated by ':',
// instead of Homebrew's and MacPorts' (and of ffmpeg-full's before the PATH):
// for tests, which need a Mac where FFmpeg is missing.
inline constexpr std::string_view ffmpeg_folders_variable = "VML_FFMPEG_FOLDERS";

#ifdef __APPLE__
// The folders find_tool looks in before the PATH on macOS: Homebrew's
// ffmpeg-full (this system's: /opt/homebrew on Apple silicon, /usr/local on
// Intel), which Homebrew does not link into
// its bin folder, and whose zscale (zimg) plain ffmpeg lacks; none when
// ffmpeg_folders_variable names the folders.
std::vector<std::filesystem::path> mac_preferred_ffmpeg_folders();
#endif

// Whether `ffmpeg -hide_banner -filters` output lists the filter `name`:
// each filter's line is its flags, its name, its pads and its description.
bool lists_filter(std::string_view filters_output, std::string_view name);

// Whether `ffmpeg` has the zscale filter, which converts HDR video to SDR
// for Video Compare's still frames and FFmpeg playback (frame_extract.h);
// nothing when it cannot be run. Scores never need it.
std::optional<bool> ffmpeg_has_zscale(const std::string& ffmpeg);

// Why HDR video cannot be converted to SDR with an FFmpeg without zscale, for
// the user (on macOS with what to install).
std::string missing_zscale_text();

// FFmpeg's error `error` as the user is told it: the cause where it is known
// (a missing zscale filter), else as it is.
std::string explain_ffmpeg_error(const std::string& error);

// The version in a tool's -version output, such as {9, 0, 1}; nothing for a
// development build ("N-113411-g1234567"), which has no usable number.
std::optional<std::vector<int>> parse_version(std::string_view version_output);

// A version as text, such as "9.0.1", or "unknown".
std::string format_version(const std::optional<std::vector<int>>& version);

// The build a tool's -version output names, as it prints it: the word after
// "ffmpeg version" ("9.1-full_build-www.gyan.dev",
// "n9.1-6-gb2efecda3d-20261128", "N-113411-g1234567"); "" when it names none.
// Two builds of one version (9.1) tell apart only by this.
std::string parse_build(std::string_view version_output);

// The result of checking one tool.
struct ToolStatus {
    std::string name;
    std::string path;
    bool runnable = false;
    std::optional<std::vector<int>> version;
    std::string build;  // parse_build's: "9.1-full_build-www.gyan.dev", or ""
    std::string error;
};

// The result of checking FFmpeg and ffprobe.
struct ToolsStatus {
    ToolStatus ffmpeg;
    ToolStatus ffprobe;

    // Why the app cannot run, for the user; empty if nothing is wrong.
    std::vector<std::string> problems() const;
    bool ok() const { return problems().empty(); }
};

// Runs `<tool> -version`, the only way to know that the tool is there and
// runs.
ToolStatus check_tool(std::string_view name, const Settings& settings);
ToolsStatus check_tools(const Settings& settings);

// check_tools in its two steps, for a caller that uses the tools while they are checked (the command line reads the
// videos meanwhile): the paths, looked for afresh (quick), then `-version` of both at once at those paths, which
// the caller waits for before it trusts what the tools said.
struct ToolPaths {
    std::string ffmpeg;
    std::string ffprobe;
};
ToolPaths find_tools(const Settings& settings);
ToolsStatus check_found_tools(const ToolPaths& paths);

}  // namespace vml
