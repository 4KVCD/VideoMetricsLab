#include "vml/app_log.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <ctime>
#include <fstream>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

#include "vml/platform/console.h"
#include "vml/platform/system.h"
#include "vml/python_text.h"
#include "vml/settings.h"
#include "vml/zip_archive.h"

namespace vml::app_log {

namespace {

// Rotate before exceeding 5 MB, keeping 4 backups (25 MB max total).
constexpr std::uintmax_t max_bytes = 5 * 1024 * 1024;
constexpr int backups = 4;

// Native line ending for log files.
#ifdef _WIN32
constexpr std::string_view newline = "\r\n";
#else
constexpr std::string_view newline = "\n";
#endif

constexpr int info = static_cast<int>(Level::info);

struct State {
    std::mutex mutex;
    std::ofstream file;                // active log file stream
    std::filesystem::path path;
    std::uintmax_t size = 0;           // current log file size in bytes
    std::uintmax_t next_rotation = 0;  // backoff size threshold after a failed rotation
    Forward forward;
    std::optional<int> console;        // minimum level written to stderr
    ConsoleLine console_line;          // custom stderr sink (console_lines_to())
};

State& state() {
    static State instance;
    return instance;
}

// Lock-free minimum active log level for enabled() (`nowhere` when no sink is active).
constexpr int nowhere = std::numeric_limits<int>::max();
std::atomic<int> threshold{nowhere};

// Recomputes `threshold` under `log.mutex`.
void update_threshold(const State& log) {
    int lowest = log.forward || log.file.is_open() ? info : nowhere;
    if (log.console) {
        lowest = std::min(lowest, *log.console);
    }
    threshold = lowest;
}

// Fixed-size POD buffer for thread names (no destructor): MinGW's emulated TLS
// corrupts the heap when threads holding a thread_local std::string exit concurrently.
constexpr std::size_t name_room = 64;
thread_local std::array<char, name_room> thread_name{};
std::atomic<int> unnamed_threads{0};

void name_this_thread(std::string_view name) {
    const std::size_t length = std::min(name.size(), name_room - 1);
    std::copy_n(name.data(), length, thread_name.data());
    thread_name[length] = '\0';
}

std::string current_thread_name() {
    if (thread_name[0] == '\0') {
        name_this_thread("Thread-" + std::to_string(++unnamed_threads));
    }
    return thread_name.data();
}

std::string level_name(int level) {
    switch (level) {
        case 10: return "DEBUG";
        case 20: return "INFO";
        case 30: return "WARNING";
        case 40: return "ERROR";
        case 50: return "CRITICAL";
        default: return "Level " + std::to_string(level);
    }
}

// Returns local timestamp ("YYYY-MM-DD HH:MM:SS") and milliseconds.
std::pair<std::string, int> timestamp() {
    const auto now = std::chrono::system_clock::now();
    const auto since_epoch = std::chrono::duration_cast<std::chrono::milliseconds>(now.time_since_epoch()).count();
    const std::tm local = platform::local_time(static_cast<std::time_t>(since_epoch / 1000));
    char stamp[64];
    std::snprintf(stamp, sizeof stamp, "%04d-%02d-%02d %02d:%02d:%02d", local.tm_year + 1900, local.tm_mon + 1,
                  local.tm_mday, local.tm_hour, local.tm_min, local.tm_sec);
    return {stamp, static_cast<int>(since_epoch % 1000)};
}

std::string three_digits(int milliseconds) {
    char digits[8];
    std::snprintf(digits, sizeof digits, "%03d", milliseconds);
    return digits;
}

// Formats a log file line ("YYYY-MM-DD HH:MM:SS.mmm LEVEL   [Thread] name: text")
// with native line endings.
std::string file_line(int level, std::string_view name, std::string_view text) {
    const auto [stamp, milliseconds] = timestamp();
    std::string level_text = level_name(level);
    if (level_text.size() < 7) {
        level_text.resize(7, ' ');
    }
    std::string line = stamp + "." + three_digits(milliseconds) + " " + level_text + " [" + current_thread_name() +
                       "] " + std::string(name) + ": ";
    for (const char c : text) {
        if (c == '\n') {
            line += newline;
        } else {
            line += c;
        }
    }
    line += newline;
    return line;
}

// Formats a stderr line matching Python logging.basicConfig ("YYYY-MM-DD HH:MM:SS,mmm LEVEL name: text").
std::string console_line(int level, std::string_view name, std::string_view text) {
    const auto [stamp, milliseconds] = timestamp();
    return stamp + "," + three_digits(milliseconds) + " " + level_name(level) + " " + std::string(name) + ": " +
           std::string(text) + "\n";
}

std::filesystem::path numbered(const std::filesystem::path& path, int number) {
    std::filesystem::path rotated = path;
    rotated += "." + std::to_string(number);
    return rotated;
}

// Rotates log files (.1 .. .4). If another process holds the log open, reopens
// it and backs off rotation by max_bytes/8 rather than failing every write.
void rotate(State& log) {
    log.file.close();
    std::error_code error;
    std::filesystem::path moved = log.path;
    moved += ".rotating";
    std::filesystem::rename(log.path, moved, error);
    if (error) {
        log.file.open(log.path, std::ios::binary | std::ios::app);
        const std::uintmax_t held = std::filesystem::file_size(log.path, error);
        log.size = error ? 0 : held;
        log.next_rotation = log.size + max_bytes / 8;
        return;
    }
    log.next_rotation = 0;
    for (int number = backups - 1; number > 0; --number) {
        const std::filesystem::path from = numbered(log.path, number);
        if (std::filesystem::exists(from, error)) {
            const std::filesystem::path to = numbered(log.path, number + 1);
            std::filesystem::remove(to, error);
            std::filesystem::rename(from, to, error);
        }
    }
    const std::filesystem::path first = numbered(log.path, 1);
    std::filesystem::remove(first, error);
    std::filesystem::rename(moved, first, error);
    if (error) {
        std::filesystem::rename(moved, log.path, error);  // restore original path rather than leaving .rotating behind
    }
    log.file.open(log.path, std::ios::binary | std::ios::app);
    const std::uintmax_t size = std::filesystem::file_size(log.path, error);
    log.size = error ? 0 : size;
}

void write_line(int level, std::string_view name, std::string_view text) {
    State& log = state();
    const std::lock_guard lock(log.mutex);
    if (log.forward) {
        if (level >= info) {
            log.forward(level, name, text);
        }
        return;
    }
    if (log.console && level >= *log.console) {
        if (log.console_line) {
            log.console_line(level_name(level), name, text);
        } else {
            platform::write_text(platform::Stream::error, console_line(level, name, text));
        }
    }
    if (!log.file.is_open() || level < info) {
        return;
    }
    const std::string line = file_line(level, name, text);
    // Never rotate an empty log file regardless of line length.
    if (log.size > 0 && log.size + line.size() >= std::max<std::uintmax_t>(max_bytes, log.next_rotation)) {
        rotate(log);
    }
    log.file.write(line.data(), static_cast<std::streamsize>(line.size()));
    log.file.flush();
    log.size += line.size();
}

std::string compiler() {
#if defined(_MSC_VER) && !defined(__clang__)
    return "MSVC " + std::to_string(_MSC_VER / 100) + "." + std::to_string(_MSC_VER % 100);
#elif defined(__apple_build_version__)
    return "Apple Clang " + std::to_string(__clang_major__) + "." + std::to_string(__clang_minor__);
#elif defined(__clang__)
    return "Clang " + std::to_string(__clang_major__) + "." + std::to_string(__clang_minor__);
#elif defined(__GNUC__)
    return "GCC " + std::to_string(__GNUC__) + "." + std::to_string(__GNUC_MINOR__);
#else
    return "an unknown compiler";
#endif
}

}  // namespace

std::filesystem::path log_dir() { return app_data_folder() / "logs"; }

std::optional<std::filesystem::path> start_logging(const std::optional<std::filesystem::path>& directory) {
    return start_logging_to(directory.value_or(log_dir()) / log_file_name);
}

std::optional<std::filesystem::path> start_logging_to(const std::filesystem::path& file) {
    State& log = state();
    const std::lock_guard lock(log.mutex);
    if (log.file.is_open()) {
        return log.path;
    }
    std::error_code error;
    if (file.has_parent_path()) {
        std::filesystem::create_directories(file.parent_path(), error);
    }
    log.path = file;
    log.file.open(log.path, std::ios::binary | std::ios::app);
    if (!log.file.is_open()) {
        return std::nullopt;
    }
    const std::uintmax_t size = std::filesystem::file_size(log.path, error);
    log.size = error ? 0 : size;
    name_this_thread("MainThread");
    update_threshold(log);
    return log.path;
}

void stop_logging() {
    State& log = state();
    const std::lock_guard lock(log.mutex);
    log.file.close();
    update_threshold(log);
}

void forward_lines(Forward forward) {
    State& log = state();
    const std::lock_guard lock(log.mutex);
    log.forward = std::move(forward);
    update_threshold(log);
}

void log_to_console(Level level) {
    State& log = state();
    const std::lock_guard lock(log.mutex);
    log.console = static_cast<int>(level);
    update_threshold(log);
}

void console_lines_to(ConsoleLine console) {
    State& log = state();
    const std::lock_guard lock(log.mutex);
    log.console_line = std::move(console);
}

bool enabled(Level level) { return static_cast<int>(level) >= threshold; }

void Logger::mark(std::string_view event) const {
    const auto now = std::chrono::steady_clock::now().time_since_epoch();
    info(std::string(event) + ", steady ns " +
         std::to_string(std::chrono::duration_cast<std::chrono::nanoseconds>(now).count()));
}

void write(Level level, std::string_view name, std::string_view text) { write(static_cast<int>(level), name, text); }

void write(int level, std::string_view name, std::string_view text) {
    if (level >= threshold) {
        write_line(level, name, text);
    }
}

void set_thread_name(std::string name) { name_this_thread(name); }

std::vector<std::filesystem::path> log_files(const std::optional<std::filesystem::path>& directory) {
    // Collect all non-empty *.log* files (active log, rotated backups, crash reports).
    const std::filesystem::path folder = directory.value_or(log_dir());
    std::vector<std::filesystem::path> files;
    std::error_code error;
    // Use increment(error) instead of range-for so directory read errors don't throw.
    for (std::filesystem::directory_iterator entry(folder, error);
         !error && entry != std::filesystem::directory_iterator(); entry.increment(error)) {
        const std::string name = platform::path_text(entry->path().filename());
        std::error_code size_error;
        if (name.find(".log") != std::string::npos && entry->is_regular_file(size_error) &&
            entry->file_size(size_error) > 0 && !size_error) {
            files.push_back(entry->path());
        }
    }
    std::sort(files.begin(), files.end());
    return files;
}

std::vector<std::string> export_logs(const std::filesystem::path& destination,
                                     const std::optional<std::filesystem::path>& directory) {
    const std::vector<std::filesystem::path> files = log_files(directory);
    if (files.empty()) {
        return {};
    }
    std::vector<std::pair<std::string, std::string>> logs;
    std::vector<std::string> names;
    for (const std::filesystem::path& file : files) {
        std::optional<std::string> bytes = platform::read_file(file);
        if (!bytes) {
            throw std::runtime_error(platform::path_text(file) + " could not be read");
        }
        names.push_back(platform::path_text(file.filename()));
        logs.emplace_back(names.back(), std::move(*bytes));
    }
    write_zip(destination, logs);
    return names;
}

std::optional<std::pair<std::string, bool>> log_text_to_share(const std::optional<std::filesystem::path>& directory,
                                                              std::size_t limit) {
    const std::filesystem::path folder = directory.value_or(log_dir());
    const std::filesystem::path current = folder / log_file_name;
    std::vector<std::filesystem::path> files;
    for (int number = backups; number > 0; --number) {  // oldest backup first
        files.push_back(numbered(current, number));
    }
    files.push_back(current);
    std::vector<std::string> lines;
    for (const std::filesystem::path& file : files) {
        std::error_code ignored;
        if (!std::filesystem::is_regular_file(file, ignored)) {
            continue;
        }
        const std::optional<std::string> content = platform::read_file(file);
        if (!content) {
            throw std::runtime_error(platform::path_text(file) + " could not be read");
        }
        const std::string text = replace_invalid_utf8(*content);
        for (const std::string_view line : python_splitlines(text)) {
            lines.emplace_back(line);
        }
    }
    if (lines.empty()) {
        return std::nullopt;
    }
    return text_to_share(lines, limit);
}

std::pair<std::string, bool> text_to_share(const std::vector<std::string>& all_lines, std::size_t limit) {
    const auto joined = [](auto begin, auto end) {
        std::string text;
        for (auto line = begin; line != end; ++line) {
            if (line != begin) {
                text += '\n';
            }
            text += *line;
        }
        return text;
    };
    if (all_lines.empty()) {
        return {std::string(), false};
    }
    // Start from the session containing the latest run (or the latest session if none).
    std::size_t last_run = all_lines.size() - 1;
    for (std::size_t i = all_lines.size(); i-- > 0;) {
        if (all_lines[i].find(run_start) != std::string::npos) {
            last_run = i;
            break;
        }
    }
    std::size_t start = 0;
    for (std::size_t i = last_run + 1; i-- > 0;) {
        if (all_lines[i].ends_with(session_start)) {
            start = i;
            break;
        }
    }
    const std::vector<std::string> lines(all_lines.begin() + static_cast<std::ptrdiff_t>(start), all_lines.end());
    std::string text = joined(lines.begin(), lines.end());
    if (python_length(text) <= limit) {
        return {std::move(text), false};
    }
    // Keep up to 12 header lines (version, OS, CPU, FFmpeg, GPUs) within 25% of `limit`.
    std::size_t head = 0;
    while (head < std::min<std::size_t>(lines.size(), 12) &&
           python_length(joined(lines.begin(), lines.begin() + static_cast<std::ptrdiff_t>(head) + 1)) <= limit / 4) {
        ++head;
    }
    // Fill the remaining budget with as many trailing lines as fit.
    const std::size_t head_length = python_length(joined(lines.begin(), lines.begin() + static_cast<std::ptrdiff_t>(head)));
    long long budget = static_cast<long long>(limit) - static_cast<long long>(head_length) - 120;
    std::size_t tail_start = lines.size();
    while (tail_start > head) {
        const auto length = static_cast<long long>(python_length(lines[tail_start - 1])) + 1;
        if (length > budget) {
            break;
        }
        budget -= length;
        --tail_start;
    }
    const std::size_t left_out = tail_start - head;
    std::vector<std::string> kept(lines.begin(), lines.begin() + static_cast<std::ptrdiff_t>(head));
    kept.push_back("... " + std::to_string(left_out) + " lines left out here; Export log in Settings saves all of it ...");
    kept.insert(kept.end(), lines.begin() + static_cast<std::ptrdiff_t>(tail_start), lines.end());
    return {joined(kept.begin(), kept.end()), true};
}

std::vector<std::string> environment_lines(std::string_view version) {
    std::string processor = platform::processor_description();
    std::vector<std::string> lines{
        "VideoMetricsLab " + std::string(version),
        platform::system_description() + ", built with " + compiler(),
        "CPU: " + (processor.empty() ? std::string("unknown") : processor) + ", " +
            std::to_string(platform::logical_cores()) + " logical processors",
    };
    if (const std::optional<unsigned long long> memory = platform::total_memory()) {
        // Round to nearest whole GB (half-to-even).
        const double gigabytes = static_cast<double>(*memory) / (1024.0 * 1024.0 * 1024.0);
        lines.push_back("Memory: " + std::to_string(static_cast<long long>(std::nearbyint(gigabytes))) + " GB");
    }
    return lines;
}

}  // namespace vml::app_log
