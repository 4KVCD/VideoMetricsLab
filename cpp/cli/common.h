// Shared CLI utilities: settings/cache selection, stderr/stdout output,
// JSON/file writing, output-vs-input overwrite checks, and raw-stream helpers.
#pragma once

#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <filesystem>
#include <functional>
#include <map>
#include <mutex>
#include <set>
#include <optional>
#include <string>
#include <thread>
#include <vector>

#include <nlohmann/json.hpp>

#include "arguments.h"
#include "progress.h"
#include "vml/ffmpeg_tools.h"
#include "vml/number_format.h"
#include "vml/platform/console.h"
#include "vml/python_text.h"
#include "vml/session.h"
#include "vml/settings.h"
#include "vml/video.h"

namespace vml::cli {

// Resolved settings for a CLI invocation, along with their origin: user profile
// settings.json, a `--settings` file, or built-in defaults (`--no-settings`).
struct ChosenSettings {
    Settings settings;
    std::string from = "profile";               // "profile", "file", or "defaults".
    std::optional<std::filesystem::path> file;  // Settings file path read, or std::nullopt for defaults / missing profile.
};

// Thrown when `--settings` or the profile's settings.json cannot be read (exits with exit_input).
class SettingsUnreadable : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

// Loads the settings requested by `profile`. Throws SettingsUnreadable if a
// `--settings` file is missing/invalid or if an existing profile settings.json
// cannot be opened. Only the default profile path creates its folder via Settings::load().
ChosenSettings choose_settings(const ProfileArguments& profile);

// Resolves the saved-results directory and read/save policy from `profile` and
// `settings` (`--cache-dir`, `--no-cache`, `--no-save`).
SavedScoresUse saved_scores_use(const ProfileArguments& profile, const Settings& settings);

// Builds the JSON "profile" metadata block (settings source, app data folder,
// options inherited from settings, and cache folder/mode).
nlohmann::ordered_json profile_json(const ChosenSettings& chosen, const SavedScoresUse& saved,
                                    const std::vector<std::string>& from_settings);

// Returns a path's filename component as UTF-8 for report display.
std::string name_of(const std::filesystem::path& path);

// Writes `text` followed by a newline to stderr (or to the active print_errors_to sink).
void print_error(const std::string& text);

// Redirects print_error() calls to `problem` (or restores stderr when empty);
// used by `--progress jsonl` so every stderr line is a JSONL event.
void print_errors_to(std::function<void(const std::string&)> problem);

// Verifies that both FFmpeg and ffprobe are usable; prints errors and returns
// std::nullopt if either is missing or broken (caller exits with exit_usage).
std::optional<ToolsStatus> usable_tools(const Settings& settings);

// Writes `text` to stdout; prints an error and returns false on partial/failed write.
bool print_results(const std::string& text);

// Atomically writes `document` as LF-terminated JSON to `path` (creating parent
// directories). Returns an OS error message on failure, or std::nullopt on success.
std::optional<std::string> write_json_file(const std::filesystem::path& path, const nlohmann::ordered_json& document);
// Atomically writes raw `bytes` to `path` (creating parent directories). Returns error message or std::nullopt.
std::optional<std::string> write_bytes_file(const std::filesystem::path& path, const std::string& bytes);

// Writes `document` to stdout if `json_path == "-"`, otherwise to `json_path`.
// Prints error and returns false on failure.
bool write_json_answer(const std::string& json_path, const nlohmann::ordered_json& document);
// Outputs a command result: writes `document` to `json_path` (replacing `text`
// on stdout when `json_path == "-"`) and prints `text` otherwise. Writes both
// independently so a closed stdout pipe (`| head`) does not skip file output.
// Prints error and returns false if either write fails.
bool write_answer(const std::optional<std::string>& json_path, const nlohmann::ordered_json& document,
                  const std::string& text);

// CLI output file option: (flag name such as "--json", optional path where "-" means stdout).
using OutputFile = std::pair<std::string, std::optional<std::string>>;
// CLI input file: (path, human-readable label such as "one of the videos" or "the --anchor file").
using InputFile = std::pair<std::filesystem::path, std::string>;

// Validates that no output path in `outputs` collides with any input in `inputs`
// or with another output (using resolved paths and std::filesystem::equivalent
// to catch symlinks, case-insensitivity, and hard links). Returns an error
// message for exit_usage, or std::nullopt if safe.
std::optional<std::string> output_files_refusal(const std::vector<OutputFile>& outputs,
                                                 const std::vector<InputFile>& inputs);

// Appends the settings file read by `profile` to `inputs` (skipped for
// `--no-settings` and for `settings import`, which intentionally overwrites it).
void add_settings_input(std::vector<InputFile>& inputs, const ProfileArguments& profile);

// Expands video path/glob arguments and checks that `json_path` will not
// overwrite any video or settings file; prints error and returns std::nullopt on conflict.
std::optional<std::vector<std::filesystem::path>> videos_to_read(const std::vector<std::string>& videos,
                                                                 const ProfileArguments& profile,
                                                                 const std::optional<std::string>& json_path);

// Reads an entire file into a string; throws std::runtime_error with the OS error on failure.
std::string read_whole_file(const std::filesystem::path& path);

// Formats the error explaining why a raw bitstream without stored frame rate
// (.266, .265, .264, .obu) requires `--fps` (FFmpeg otherwise assumes 25 fps).
std::string raw_stream_needs_fps(const std::string& which, const VideoInfo& info);

// Returns a note if `written` had to be disambiguated with a numeric suffix to
// avoid overwriting an existing file for `label`; std::nullopt otherwise.
std::optional<std::string> name_taken_note(const std::filesystem::path& written, const std::string& label,
                                           const std::string& suffix);

}  // namespace vml::cli
