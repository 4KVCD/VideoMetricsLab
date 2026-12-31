#include "vml/ffmpeg_tools.h"

#include <algorithm>
#include <cctype>
#include <charconv>
#include <chrono>
#include <filesystem>
#include <future>
#include <map>
#include <mutex>
#include <regex>
#include <sstream>
#include <string>
#include <utility>

#include "vml/platform/process.h"
#include "vml/platform/system.h"
#include "vml/platform/this_process.h"
#include "vml/python_text.h"
#include "vml/translatable.h"

namespace vml {

namespace {

#ifdef _WIN32
// Case-insensitive glob match supporting '*' wildcards (Windows folder lookup).
bool matches(std::string_view name, std::string_view pattern) {
    if (pattern.empty()) {
        return name.empty();
    }
    if (pattern.front() == '*') {
        for (std::size_t skipped = 0; skipped <= name.size(); ++skipped) {
            if (matches(name.substr(skipped), pattern.substr(1))) {
                return true;
            }
        }
        return false;
    }
    return !name.empty() &&
           std::tolower(static_cast<unsigned char>(name.front())) ==
               std::tolower(static_cast<unsigned char>(pattern.front())) &&
           matches(name.substr(1), pattern.substr(1));
}

// The folders inside `folder` whose names match `pattern`, by name.
std::vector<std::filesystem::path> matching_folders(const std::filesystem::path& folder, const std::string& pattern) {
    std::vector<std::filesystem::path> found;
    std::error_code error;
    for (auto entry = std::filesystem::directory_iterator(folder, error);
         !error && entry != std::filesystem::directory_iterator(); entry.increment(error)) {
        std::error_code not_a_folder;
        if (entry->is_directory(not_a_folder) && matches(platform::path_text(entry->path().filename()), pattern)) {
            found.push_back(entry->path());
        }
    }
    std::sort(found.begin(), found.end());
    return found;
}
#endif

// Common FFmpeg install locations checked after PATH (WinGet/C:\ffmpeg on
// Windows; Homebrew/MacPorts on macOS since Finder-launched apps lack them in PATH).
std::vector<std::filesystem::path> candidate_folders() {
    std::vector<std::filesystem::path> candidates;
#ifdef _WIN32
    const std::filesystem::path packages =
        platform::home_directory() / "AppData" / "Local" / "Microsoft" / "WinGet" / "Packages";
    for (const auto& gyan : matching_folders(packages, "Gyan.FFmpeg*")) {
        for (const auto& build : matching_folders(gyan, "ffmpeg-*-full_build")) {
            candidates.push_back(build / "bin");
        }
    }
    for (const auto& btbn : matching_folders(packages, "BtbN.FFmpeg*")) {
        candidates.push_back(btbn / "bin");
    }
    candidates.emplace_back(L"C:\\ffmpeg\\bin");
    candidates.emplace_back(L"C:\\Program Files\\ffmpeg\\bin");
#elif defined(__APPLE__)
    if (const std::optional<std::string> named = platform::environment_variable(ffmpeg_folders_variable)) {
        std::string_view rest = *named;
        while (!rest.empty()) {
            const std::size_t end = std::min(rest.find(':'), rest.size());
            if (end > 0) {
                candidates.emplace_back(std::string(rest.substr(0, end)));
            }
            rest.remove_prefix(std::min(end + 1, rest.size()));
        }
        return candidates;
    }
    candidates.emplace_back("/opt/homebrew/bin");
    candidates.emplace_back("/usr/local/bin");
    candidates.emplace_back("/opt/local/bin");
#endif
    return candidates;
}

bool is_file(const std::filesystem::path& path) {
    std::error_code error;
    return std::filesystem::is_regular_file(path, error);
}

}  // namespace

std::string input_path(const std::filesystem::path& path) {
    std::error_code error;
    const std::filesystem::path resolved = std::filesystem::weakly_canonical(std::filesystem::absolute(path), error);
    return platform::path_text(error ? std::filesystem::absolute(path) : resolved);
}

#ifdef __APPLE__
std::vector<std::filesystem::path> mac_preferred_ffmpeg_folders() {
    if (platform::environment_variable(ffmpeg_folders_variable)) {
        return {};
    }
    // Use only this architecture's Homebrew prefix (avoid picking an Intel
    // /usr/local build on Apple Silicon).
#if defined(__aarch64__) || defined(__arm64__)
    return {"/opt/homebrew/opt/ffmpeg-full/bin"};
#else
    return {"/usr/local/opt/ffmpeg-full/bin"};
#endif
}
#endif

namespace {

// find_tool's search, without what it remembers.
std::string locate_tool(std::string_view name, const Settings& settings) {
    const std::string program = platform::executable_name(name);
    if (const std::optional<std::filesystem::path> folder = settings.ffmpeg_dir_path()) {
        if (const std::filesystem::path candidate = *folder / platform::path_from_text(program); is_file(candidate)) {
            return platform::path_text(candidate);
        }
    }
#ifdef __linux__
    // The desktop package can carry newer tools than the distribution.
    // An explicit folder from Settings still takes precedence.
    const auto bundled = platform::executable_path().parent_path() / "tools" / program;
    if (is_file(bundled)) return platform::path_text(bundled);
#endif
#ifdef __APPLE__
    for (const std::filesystem::path& folder : mac_preferred_ffmpeg_folders()) {
        if (const std::filesystem::path candidate = folder / platform::path_from_text(program); is_file(candidate)) {
            return platform::path_text(candidate);
        }
    }
#endif
    if (const std::optional<std::filesystem::path> on_path = platform::find_on_path(name)) {
        return platform::path_text(*on_path);
    }
    for (const std::filesystem::path& folder : candidate_folders()) {
        if (const std::filesystem::path candidate = folder / platform::path_from_text(program); is_file(candidate)) {
            return platform::path_text(candidate);
        }
    }
    return std::string(name);
}

// Cache of resolved tool paths keyed by (tool name, Settings::ffmpeg_dir).
// Cleared by find_tools() when the user re-checks tools.
struct FoundTools {
    std::mutex mutex;
    std::map<std::pair<std::string, std::string>, std::string> paths;
};

FoundTools& found_tools() {
    static FoundTools found;
    return found;
}

}  // namespace

std::string find_tool(std::string_view name, const Settings& settings) {
    FoundTools& found = found_tools();
    std::pair<std::string, std::string> key{std::string(name), settings.ffmpeg_dir};
    {
        const std::scoped_lock lock(found.mutex);
        if (const auto known = found.paths.find(key);
            known != found.paths.end() && is_file(platform::path_from_text(known->second))) {
            return known->second;  // still there
        }
    }
    std::string path = locate_tool(name, settings);
    if (path != name) {  // a tool not found is looked for again: it may be installed meanwhile
        const std::scoped_lock lock(found.mutex);
        found.paths[std::move(key)] = path;
    }
    return path;
}

std::optional<std::vector<int>> parse_version(std::string_view version_output) {
    // The version line both tools print, such as "ffmpeg version
    // 9.0.1-full_build-www.gyan.dev" or "ffprobe version n7.1".
    static const std::regex version(R"(\b(?:ffmpeg|ffprobe) version n?(\d+)(?:\.(\d+))?(?:\.(\d+))?)");
    std::match_results<std::string_view::const_iterator> match;
    if (!std::regex_search(version_output.begin(), version_output.end(), match, version)) {
        return std::nullopt;
    }
    std::vector<int> parts;
    for (std::size_t group = 1; group < match.size(); ++group) {
        if (match[group].matched) {
            int part = 0;
            const auto& digits = match[group];
            const auto [ptr, ec] = std::from_chars(&*digits.first, &*digits.first + digits.length(), part);
            if (ec != std::errc{} || ptr != &*digits.first + digits.length()) {
                return std::nullopt;
            }
            parts.push_back(part);
        }
    }
    return parts;
}

std::string parse_build(std::string_view version_output) {
    static const std::regex build(R"(\b(?:ffmpeg|ffprobe) version (\S+))");
    std::match_results<std::string_view::const_iterator> match;
    if (!std::regex_search(version_output.begin(), version_output.end(), match, build)) {
        return {};
    }
    return match[1].str().substr(0, 200);  // a name, not a paragraph
}

std::string format_version(const std::optional<std::vector<int>>& version) {
    if (!version || version->empty()) {
        return "unknown";
    }
    std::string text;
    for (const int part : *version) {
        text += (text.empty() ? "" : ".") + std::to_string(part);
    }
    return text;
}

std::vector<std::string> ToolsStatus::problems() const {
    std::vector<std::string> issues;
    for (const ToolStatus* tool : {&ffmpeg, &ffprobe}) {
        if (!tool->runnable) {
            issues.push_back(platform::executable_name(tool->name) + " could not be run (" +
                             (tool->error.empty() ? "not found" : tool->error) + ").");
        }
    }
    if (ffmpeg.runnable && ffmpeg.version && *ffmpeg.version < minimum_ffmpeg_version) {
        issues.push_back("FFmpeg " + format_version(ffmpeg.version) + " is too old -- version " +
                         format_version(minimum_ffmpeg_version) + " or newer is required.");
    }
    return issues;
}

// Timeout for `<tool> -version` / `-filters` probes (30s to survive heavy CPU load;
// ffmpeg and ffprobe are probed concurrently).
constexpr std::chrono::seconds tool_check_timeout{30};

namespace {

// Runs `<path> -version`, the tool `name` found there.
ToolStatus check_tool_at(std::string_view name, std::string path) {
    ToolStatus status;
    status.name = name;
    status.path = std::move(path);
    platform::ProcessOutput output;
    try {
        output = platform::run_program({status.path, "-version"}, tool_check_timeout);
    } catch (const platform::ProgramNotFound&) {
        return status;  // said as "not found" (problems), not in the system's words for it
    } catch (const platform::ProcessError& error) {
        status.error = error.what();
        return status;
    }
    if (output.timed_out) {
        status.error = "timed out after " + std::to_string(tool_check_timeout.count()) + " seconds";
        return status;
    }
    if (output.exit_code != 0) {
        const std::string said(
            python_strip(output.standard_error.empty() ? output.standard_output : output.standard_error).substr(0, 300));
        status.error = said.empty() ? "exited with code " + platform::exit_code_text(output.exit_code) : said;
        return status;
    }
    status.runnable = true;
    status.version = parse_version(output.standard_output);
    status.build = parse_build(output.standard_output);
    return status;
}

}  // namespace

ToolStatus check_tool(std::string_view name, const Settings& settings) {
    return check_tool_at(name, find_tool(name, settings));
}

ToolPaths find_tools(const Settings& settings) {
    // Looked for afresh: a check follows a change of the tools (Settings'
    // folder, a tool installed or pointed at).
    {
        FoundTools& found = found_tools();
        const std::scoped_lock lock(found.mutex);
        found.paths.clear();
    }
    return {find_tool("ffmpeg", settings), find_tool("ffprobe", settings)};
}

ToolsStatus check_found_tools(const ToolPaths& paths) {
    // Both at once: the window waits for them as it opens, and each may take
    // up to tool_check_timeout.
    std::future<ToolStatus> ffprobe =
        std::async(std::launch::async, [&paths] { return check_tool_at("ffprobe", paths.ffprobe); });
    ToolStatus ffmpeg = check_tool_at("ffmpeg", paths.ffmpeg);
    return ToolsStatus{std::move(ffmpeg), ffprobe.get()};
}

ToolsStatus check_tools(const Settings& settings) { return check_found_tools(find_tools(settings)); }

std::vector<std::string> ffmpeg_command_start(const std::string& ffmpeg, std::initializer_list<std::string> flags) {
    std::vector<std::string> command{ffmpeg, "-nostdin", "-hide_banner"};
    command.insert(command.end(), flags);
    return command;
}

bool lists_filter(std::string_view filters_output, std::string_view name) {
    // " .S zscale            V->V       Apply resizing, ...": the name is a
    // filter line's second field (the legend's lines have "=" there, or
    // nothing).
    for (const std::string_view line : python_splitlines(filters_output)) {
        std::istringstream fields{std::string(line)};
        std::string flags;
        std::string filter;
        if (fields >> flags >> filter && filter == name) {
            return true;
        }
    }
    return false;
}

std::optional<bool> ffmpeg_has_zscale(const std::string& ffmpeg) {
    const std::optional<platform::ProcessOutput> output =
        platform::finished_program({ffmpeg, "-hide_banner", "-filters"}, tool_check_timeout);
    if (!output || output->exit_code != 0) {
        return std::nullopt;
    }
    return lists_filter(output->standard_output, "zscale");
}

std::string missing_zscale_text() {
#ifdef __APPLE__
    return N_("FFmpeg has no zscale filter: HDR video cannot be converted to SDR (brew install ffmpeg-full)");
#else
    return N_("FFmpeg has no zscale filter: HDR video cannot be converted to SDR");
#endif
}

std::string explain_ffmpeg_error(const std::string& error) {
    return error.find("No such filter: 'zscale'") != std::string::npos ? missing_zscale_text() : error;
}

}  // namespace vml
