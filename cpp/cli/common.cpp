#include "common.h"

#include <cerrno>
#include <fstream>
#include <iterator>
#include <map>
#include <mutex>
#include <stdexcept>
#include <system_error>

#include "compare.h"
#include "vml/export_csv.h"
#include "vml/geometry.h"
#include "vml/metric_cache.h"
#include "vml/platform/system.h"
#include "vml/python_json.h"
#include "vml/temp_files.h"

namespace vml::cli {

ChosenSettings choose_settings(const ProfileArguments& profile) {
    ChosenSettings chosen;
    if (profile.no_settings) {
        chosen.settings = Settings::defaults();
        chosen.from = "defaults";
    } else if (profile.settings_file) {
        const std::filesystem::path file = std::filesystem::absolute(python_path(*profile.settings_file));
        try {
            chosen.settings = Settings::load_checked(file);
        } catch (const std::runtime_error& error) {
            throw SettingsUnreadable(std::string("--settings: ") + error.what());
        }
        chosen.from = "file";
        chosen.file = file;
    } else {
        chosen.settings = Settings::load();
        if (!chosen.settings.unopened.empty()) {
            // Not the defaults in its place, unsaid: a run would score and
            // save with settings other than the user's.
            throw SettingsUnreadable(platform::path_text(Settings::file()) +
                                     ": it is there but could not be opened (in use by another program, or no "
                                     "access); run again once it can be read, or use --no-settings for the defaults");
        }
        std::error_code missing;
        if (std::filesystem::is_regular_file(Settings::file(), missing)) {
            chosen.file = Settings::file();
        }
    }
    return chosen;
}

SavedScoresUse saved_scores_use(const ProfileArguments& profile, const Settings& settings) {
    SavedScoresUse use;
    use.folder =
        profile.cache_dir ? std::filesystem::absolute(python_path(*profile.cache_dir)) : cache_folder_of(settings);
    use.read = !profile.no_cache;
    use.save = !profile.no_cache && !profile.no_save;
    return use;
}

nlohmann::ordered_json profile_json(const ChosenSettings& chosen, const SavedScoresUse& saved,
                                    const std::vector<std::string>& from_settings) {
    using Json = nlohmann::ordered_json;
    const bool used = saved.read || saved.save;
    return Json{{"settings", chosen.from},
                {"settings_file", chosen.file ? Json(platform::path_text(*chosen.file)) : Json(nullptr)},
                {"app_data_folder", platform::path_text(app_data_folder())},
                {"options_from_settings", from_settings},
                {"saved_scores", Json{{"folder", used ? Json(platform::path_text(saved.folder)) : Json(nullptr)},
                                      {"read", saved.read},
                                      {"save", saved.save}}}};
}

std::string name_of(const std::filesystem::path& path) { return platform::path_text(path.filename()); }

namespace {

std::mutex errors_mutex;
std::function<void(const std::string&)> errors_to;  // print_errors_to's

}  // namespace

void print_errors_to(std::function<void(const std::string&)> problem) {
    const std::lock_guard lock(errors_mutex);
    errors_to = std::move(problem);
}

void print_error(const std::string& text) {
    std::function<void(const std::string&)> problem;
    {
        const std::lock_guard lock(errors_mutex);
        problem = errors_to;
    }
    if (problem) {
        problem(text);
        return;
    }
    platform::write_text(platform::Stream::error, text + "\n");
}

std::optional<ToolsStatus> usable_tools(const Settings& settings) {
    ToolsStatus tools = check_tools(settings);
    if (!tools.ffmpeg.runnable || !tools.ffprobe.runnable) {
        print_error("FFmpeg cannot be used: put FFmpeg on PATH, or set FFmpeg's folder in the app's Settings tab.");
        return std::nullopt;
    }
    return tools;
}

bool print_results(const std::string& text) {
    if (platform::write_text(platform::Stream::output, text)) {
        return true;
    }
    print_error("The results could not be written to the standard output.");
    return false;
}

std::optional<std::string> write_json_file(const std::filesystem::path& path, const nlohmann::ordered_json& document) {
    return write_bytes_file(path, python_json_dumps(document) + "\n");
}

std::optional<std::string> write_bytes_file(const std::filesystem::path& path, const std::string& bytes) {
    try {
        write_file_whole(path, bytes);
    } catch (const std::runtime_error& error) {
        return error.what();
    }
    return std::nullopt;
}

bool write_json_answer(const std::string& json_path, const nlohmann::ordered_json& document) {
    if (json_path == "-") {
        return print_results(python_json_dumps(document) + "\n");
    }
    if (const std::optional<std::string> failure = write_json_file(python_path(json_path), document)) {
        print_error("The JSON file could not be written: " + *failure);
        return false;
    }
    return true;
}

bool write_answer(const std::optional<std::string>& json_path, const nlohmann::ordered_json& document,
                  const std::string& text) {
    if (json_path == "-") {
        return write_json_answer(*json_path, document);
    }
    const bool printed = print_results(text);
    return (!json_path || write_json_answer(*json_path, document)) && printed;
}

std::optional<std::string> output_files_refusal(const std::vector<OutputFile>& outputs,
                                                 const std::vector<InputFile>& inputs) {
    std::map<std::string, std::string> written;  // each output met, and the option and value that name it
    for (const auto& [option, value] : outputs) {
        if (!value || value->empty()) {
            continue;
        }
        const bool standard_output = *value == "-";
        const std::string file = standard_output ? *value : resolved(python_path(*value));
        // A file already there may be an input by another name too: a hard link to it, or another way to the same
        // folder (a share and its drive), which no spelling tells.
        std::error_code missing;
        const bool there = !standard_output && std::filesystem::exists(python_path(*value), missing);
        for (const auto& [path, what] : inputs) {
            std::error_code unknown;
            if (!standard_output && !path.empty() &&
                (resolved(path) == file ||
                 (there && std::filesystem::equivalent(python_path(*value), path, unknown)))) {
                return option + " names " + what + ": " + *value;
            }
        }
        const std::string named = option + " " + *value;
        if (const auto [earlier, first] = written.emplace(file, named); !first) {
            return earlier->second + " and " + named + " name the same output";
        }
    }
    return std::nullopt;
}

void add_settings_input(std::vector<InputFile>& inputs, const ProfileArguments& profile) {
    if (profile.settings_file && !profile.settings_file->empty()) {
        inputs.emplace_back(python_path(*profile.settings_file), "the --settings file");
    } else if (!profile.no_settings) {
        // The profile's own, which choose_settings reads where it is there: `settings export` or a --json
        // naming it once replaced the user's settings with the document.
        std::error_code missing;
        if (std::filesystem::is_regular_file(Settings::file(), missing)) {
            inputs.emplace_back(Settings::file(), "the profile's settings.json");
        }
    }
}

std::optional<std::vector<std::filesystem::path>> videos_to_read(const std::vector<std::string>& videos,
                                                                 const ProfileArguments& profile,
                                                                 const std::optional<std::string>& json_path) {
    std::vector<std::filesystem::path> paths = expand_videos(videos, std::nullopt);
    std::vector<InputFile> inputs;
    for (const std::filesystem::path& path : paths) {
        inputs.emplace_back(path, "one of the videos");
    }
    add_settings_input(inputs, profile);
    if (const std::optional<std::string> wrong = output_files_refusal({{"--json", json_path}}, inputs)) {
        print_error(*wrong);
        return std::nullopt;
    }
    return paths;
}

std::string read_whole_file(const std::filesystem::path& path) {
    errno = 0;
    std::ifstream file(path, std::ios::binary);
    if (!file) {
        const int code = errno != 0 ? errno : ENOENT;
        throw std::runtime_error(python_os_error(std::error_code(code, std::generic_category()), path));
    }
    return std::string(std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>());
}

std::optional<std::string> name_taken_note(const std::filesystem::path& written, const std::string& label,
                                           const std::string& suffix) {
    const std::string wanted = output_stem(label) + suffix;
    const std::string name = platform::path_text(written.filename());
    if (name == wanted) {
        return std::nullopt;
    }
    return "note: " + wanted + " is there already, so this is written as " + name;
}

std::string raw_stream_needs_fps(const std::string& which, const VideoInfo& info) {
    return which + " is a raw " + codec_label(info.codec_name) +
           " stream that does not store its frame rate: give it with --fps, such as --fps 24000/1001.";
}

}  // namespace vml::cli
