// What the command line's commands share (compare.h, bitrate.h): the settings and saved scores they run with,
// errors, JSON and text files, and how raw inputs are read.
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

// The settings a command runs with, and where they came from: the profile's
// settings.json (app_data_folder()), the file --settings names, or every
// setting at its default (--no-settings).
struct ChosenSettings {
    Settings settings;
    std::string from = "profile";  // "profile", "file" or "defaults"
    std::optional<std::filesystem::path> file;  // the file read; none for the defaults or a profile with none
};

// The --settings file could not be read (exit_input): the message says why.
class SettingsUnreadable : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

// The settings `profile` asks for. Throws SettingsUnreadable for a --settings
// file that is not there or not JSON, and for the profile's own settings.json
// there but not opened (Settings::unopened). Only the profile's own are read as the
// window reads them (Settings::load, which makes its folder).
ChosenSettings choose_settings(const ProfileArguments& profile);

// The saved scores' folder (or the saved bitrate's) and what the command may
// do with it (session.h): --cache-dir, else the settings' folder, else the
// default; read unless --no-cache (and, for scores, --recalculate or the
// settings' "use saved results" off), saved unless --no-save or --no-cache.
SavedScoresUse saved_scores_use(const ProfileArguments& profile, const Settings& settings);

// The JSON's "profile" section: where the settings came from, the app's own
// folder, the options left out that the settings filled in
// (`from_settings`), and the saved scores' folder and use.
nlohmann::ordered_json profile_json(const ChosenSettings& chosen, const SavedScoresUse& saved,
                                    const std::vector<std::string>& from_settings);

// A file's name, without its folder, as the reports show it.
std::string name_of(const std::filesystem::path& path);

// Writes `text` and a line end to stderr.
void print_error(const std::string& text);

// Has print_error hand its text to `problem` instead (an empty function:
// standard error again): with --progress jsonl, where every line on
// standard error is an event (Progress::problem).
void print_errors_to(std::function<void(const std::string&)> problem);

// FFmpeg and ffprobe, for a command that can do nothing without both: nothing, having said so, where one does not run
// (a wrong command, exit_usage).
std::optional<ToolsStatus> usable_tools(const Settings& settings);

// The results to standard output; false, having said so, when they could not
// all be written there.
bool print_results(const std::string& text);

// Writes `document` to `path` (write_file_whole: its folder made first), its lines ended LF as the window's. Why it
// could not be written, as the system says it (the path alone left a user guessing), or nothing.
std::optional<std::string> write_json_file(const std::filesystem::path& path, const nlohmann::ordered_json& document);
// write_json_file for any file: `bytes` as they are.
std::optional<std::string> write_bytes_file(const std::filesystem::path& path, const std::string& bytes);

// Writes a command's JSON `document` where --json says (`json_path`): to standard output for "-", and "-" alone, else
// to that file. False, having said why, when it could not be.
bool write_json_answer(const std::string& json_path, const nlohmann::ordered_json& document);
// A command's answer: its `text` printed, and with --json its `document` written; with --json -, the document stands
// for the text. Each is written whether or not the other could be: a reader that stops early (`| head`) takes no file
// away. False, having said why, when one could not be.
bool write_answer(const std::optional<std::string>& json_path, const nlohmann::ordered_json& document,
                  const std::string& text);

// A file an option of a command writes: the option ("--json") and its value as given (none: not given; "-", the
// standard output, names no file).
using OutputFile = std::pair<std::string, std::optional<std::string>>;
// A file a command reads: its path as given, and what it is to the user ("one of the videos", "the --anchor file").
using InputFile = std::pair<std::filesystem::path, std::string>;

// Why one of `outputs` is one of `inputs`, so that writing it would replace what the command reads ("--json names
// one of the videos: a.mkv"), or is another output too, so that the later would replace the earlier; or nothing. The
// same file is as resolved() tells it (links followed, case ignored on Windows), or, for an output already there, as
// the file system does (a hard link to an input, std::filesystem::equivalent). Every command that writes a file
// checks it before it reads or writes anything: a wrong command (exit_usage).
std::optional<std::string> output_files_refusal(const std::vector<OutputFile>& outputs,
                                                 const std::vector<InputFile>& inputs);

// `inputs` with the settings file the command reads (choose_settings): the --settings file `profile` names, else the
// profile's own settings.json where it is there; none with --no-settings. Not for `settings import`, which writes
// that file as it is asked to.
void add_settings_input(std::vector<InputFile>& inputs, const ProfileArguments& profile);

// The files `videos` name (expand_videos), for a command whose only output is --json's. Nothing, with the refusal
// printed (exit_usage), where that would replace one of them or the settings file (output_files_refusal).
std::optional<std::vector<std::filesystem::path>> videos_to_read(const std::vector<std::string>& videos,
                                                                 const ProfileArguments& profile,
                                                                 const std::optional<std::string>& json_path);

// A file's bytes. Throws std::runtime_error saying why it could not be read, as the system says it.
std::string read_whole_file(const std::filesystem::path& path);

// Why a raw stream (VideoInfo::is_raw_stream: a .266, .265, .264 or .obu file) that stores no frame rate cannot be
// read without --fps: FFmpeg and ffprobe would read it at 25 frames a second. `which` names the video, from its first
// word.
std::string raw_stream_needs_fps(const std::string& which, const VideoInfo& info);

// What the reader of a CSV file of `label` written as `written` should know
// where its name was taken, by a file of an earlier run or another video of
// the same name, so that the name it would have had holds other scores:
// nothing is overwritten.
std::optional<std::string> name_taken_note(const std::filesystem::path& written, const std::string& label,
                                           const std::string& suffix);

}  // namespace vml::cli
