// Rotating file and console logging for the GUI, CLI, and isolated scoring
// child processes. Writes to `<user data>/logs/VideoMetricsLab.log` (5 MB
// rotation, 4 backups kept); child processes forward lines to the parent.
#pragma once

#include <cstddef>
#include <filesystem>
#include <functional>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace vml::app_log {

inline constexpr std::string_view log_file_name = "VideoMetricsLab.log";
// Separate crash log written by native crash handlers before process exit.
inline constexpr std::string_view crash_file_name = "native-crashes.log";
// Marker substrings identifying session-start and run-start log lines.
inline constexpr std::string_view session_start = " starting ====";
inline constexpr std::string_view run_start = "Run started:";
// Character cap for "Copy log" clipboard output (Export log saves full files).
inline constexpr std::size_t share_limit = 60'000;

// Log severity levels (matching Python logging numeric values; < INFO ignored).
enum class Level { debug = 10, info = 20, warning = 30, error = 40, critical = 50 };

// Default log directory: `<app_data_folder()>/logs`.
std::filesystem::path log_dir();

// Opens the rotating log in `directory` (default `log_dir()`) and names the
// calling thread "MainThread". Returns nullopt if the file cannot be opened.
std::optional<std::filesystem::path> start_logging(const std::optional<std::filesystem::path>& directory = {});
// Opens a rotating log at explicit path `file` (used by CLI `--log-file`).
std::optional<std::filesystem::path> start_logging_to(const std::filesystem::path& file);
// Disables file logging (used by unit tests).
void stop_logging();

// Redirects log entries to `forward` instead of local files (used by isolated
// child processes to relay logs to the parent). Pass empty to stop forwarding.
using Forward = std::function<void(int level, std::string_view name, std::string_view text)>;
void forward_lines(Forward forward);

// Mirrors entries at or above `level` to stderr (CLI default: errors; --verbose: all).
void log_to_console(Level level);

// Redirects console log lines to `console` (used by CLI `--progress jsonl`).
// Pass empty to restore stderr output.
using ConsoleLine = std::function<void(std::string_view level, std::string_view name, std::string_view text)>;
void console_lines_to(ConsoleLine console);

// True if entries at `level` have any active sink (file, console, or forwarder).
bool enabled(Level level);

// Writes a log entry under category `name` (supports multi-line `text`).
void write(Level level, std::string_view name, std::string_view text);
void write(int level, std::string_view name, std::string_view text);

// Sets the thread label printed in log lines (defaults to "Thread-<N>").
void set_thread_name(std::string name);

// Named logger helper for a subsystem.
class Logger {
public:
    explicit constexpr Logger(std::string_view name) : name_(name) {}

    // Monotonic timestamps can be compared across the parent and scoring processes.
    void mark(std::string_view event) const;
    void info(std::string_view text) const { write(Level::info, name_, text); }
    void warning(std::string_view text) const { write(Level::warning, name_, text); }
    void error(std::string_view text) const { write(Level::error, name_, text); }
    void critical(std::string_view text) const { write(Level::critical, name_, text); }

private:
    std::string_view name_;
};

// Returns non-empty log files (current, rotations, and crash log) sorted by name.
std::vector<std::filesystem::path> log_files(const std::optional<std::filesystem::path>& directory = {});

// Zips all non-empty log files into `destination` and returns archived filenames.
// Writes nothing if no logs exist; throws std::runtime_error on I/O failure.
std::vector<std::string> export_logs(const std::filesystem::path& destination,
                                     const std::optional<std::filesystem::path>& directory = {});

// Extracts log text for sharing (starting from the latest session that ran
// metrics) and returns `{text, was_truncated}`, or nullopt if no log exists.
// When exceeding `limit`, keeps the session header and tail with an omission note.
std::optional<std::pair<std::string, bool>> log_text_to_share(const std::optional<std::filesystem::path>& directory = {},
                                                              std::size_t limit = share_limit);
std::pair<std::string, bool> text_to_share(const std::vector<std::string>& lines, std::size_t limit = share_limit);

// Formats startup environment summary lines (version, OS, compiler, CPU, RAM).
std::vector<std::string> environment_lines(std::string_view version);

}  // namespace vml::app_log
