// What the command line's commands share (compare.h, bitrate.h): their progress on stderr, errors, JSON and
// text files, tables, and how raw inputs are read.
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
#include "vml/platform/console.h"
#include "vml/python_text.h"
#include "vml/run_line.h"
#include "vml/session.h"
#include "vml/settings.h"
#include "vml/text_table.h"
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

// The results to standard output; false, having said so, when they could not
// all be written there.
bool print_results(const std::string& text);

// Writes `document` to `path` (write_file_whole: its folder made first), as
// the Python app writes it, its lines ended LF as the window's. Why it could
// not be written, as the Python app's OSError says it (the path alone left a
// user guessing), or nothing.
std::optional<std::string> write_json_file(const std::filesystem::path& path, const nlohmann::ordered_json& document);
// write_json_file for any file: `bytes` as they are.
std::optional<std::string> write_bytes_file(const std::filesystem::path& path, const std::string& bytes);

// A file an option of a command writes: the option ("--json") and its value as given (none: not given; "-", the
// standard output, names no file).
using OutputFile = std::pair<std::string, std::optional<std::string>>;
// A file a command reads: its path as given, and what it is to the user ("one of the videos", "the --anchor file").
using InputFile = std::pair<std::filesystem::path, std::string>;

// Why one of `outputs` is one of `inputs`, the same file as compare's resolved() tells them (links followed, case
// ignored on Windows), so that writing it would replace what the command reads ("--json names one of the videos:
// a.mkv"); or nothing. Every command that writes a file checks it before it reads or writes anything: a wrong
// command (exit_usage).
std::optional<std::string> output_names_an_input(const std::vector<OutputFile>& outputs,
                                                 const std::vector<InputFile>& inputs);

// `inputs` with the settings file the command reads (choose_settings): the --settings file `profile` names, else the
// profile's own settings.json where it is there; none with --no-settings. Not for `settings import`, which writes
// that file as it is asked to.
void add_settings_input(std::vector<InputFile>& inputs, const ProfileArguments& profile);

// A file's bytes. Throws std::runtime_error saying why it could not be read,
// as the Python app's OSError says it.
std::string read_whole_file(const std::filesystem::path& path);

// A whole number with commas between thousands ("28,800").
std::string with_thousands(long long number);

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

// The run's progress on stderr, nothing with --quiet: lines that stay, and
// a line for each video. On a terminal the videos share one line, redrawn
// in place as the window draws its lines: at once when what it says apart
// from its figures changes (line_shape), and with new figures once a
// second, the videos with new figures taking the line in turn. Elsewhere
// each video's line is written out, at most every ten seconds.
class Progress {
    using Clock = std::chrono::steady_clock;

public:
    // With `jsonl` (--progress jsonl), everything is written as events, a
    // JSON object a line (event()), -q or not: for a program to read.
    explicit Progress(bool quiet, bool jsonl = false)
        : quiet_(quiet && !jsonl),
          redraw_(!jsonl && platform::is_terminal(platform::Stream::error)),
          jsonl_(jsonl),
          began_(Clock::now()) {}
    ~Progress() { stop_ticking(); }

    bool jsonl() const { return jsonl_; }

    // --progress jsonl: writes `event` as a line, with "seconds" from the
    // start of the command added after its "event".
    void event(nlohmann::ordered_json event) {
        const std::lock_guard lock(mutex_);
        write_event(std::move(event));
    }

    // --progress jsonl: names job `index` in its events from now on
    // (`who`'s keys are added to them: its video's path...).
    void name_job(std::size_t index, nlohmann::ordered_json who) {
        const std::lock_guard lock(mutex_);
        jobs_[index] = std::move(who);
    }

    // --progress jsonl: `event`, of job `index`, at most once a second for
    // that job: its newest figures. An event of a job that ended is not sent.
    void job_event(std::size_t index, nlohmann::ordered_json event) {
        const std::lock_guard lock(mutex_);
        const Clock::time_point now = Clock::now();
        const auto last = last_event_.find(index);
        if (ended_.contains(index) || (last != last_event_.end() && now - last->second < redraw_every_)) {
            return;
        }
        last_event_[index] = now;
        write_event(with_job(index, std::move(event)));
    }

    // Writes a line that stays.
    void message(const std::string& text) {
        const std::lock_guard lock(mutex_);
        if (jsonl_) {
            write_event({{"event", "message"}, {"text", text}});
            return;
        }
        write(text);
    }

    // Writes a line that stays, with -q too: a failure the user must see.
    void problem(const std::string& text) {
        const std::lock_guard lock(mutex_);
        if (jsonl_) {
            write_event({{"event", "problem"}, {"text", text}});
            return;
        }
        if (quiet_ || !redraw_) {
            platform::write_text(platform::Stream::error, text + "\n");
            return;
        }
        platform::write_text(platform::Stream::error, wipe() + text + "\n" + shown_);
    }

    // Starts drawing new figures once a second, on a terminal, until done().
    void start() {
        const std::lock_guard lock(mutex_);
        if (redraw_ && !quiet_ && !ticker_.joinable()) {
            stopping_ = false;
            ticker_ = std::thread([this] { tick(); });
        }
    }

    // Shows `text`, the line of the video of job `index`; `shape` is what it
    // says apart from its figures (line_shape). Not once the video has ended
    // (finished): a stopped video's tasks may still tell their state.
    void job(std::size_t index, const std::string& text, const LineShape& shape) {
        if (quiet_ || jsonl_) {  // (jsonl: job_event)
            return;
        }
        const std::lock_guard lock(mutex_);
        if (ended_.contains(index)) {
            return;
        }
        if (!redraw_) {
            const Clock::time_point now = Clock::now();
            const auto last = last_written_.find(index);
            if (last == last_written_.end() || now - last->second.when >= write_every_) {
                last_written_[index] = {now, text};
                write(text);
            }
            return;
        }
        const auto [found, added] = lines_.try_emplace(index);
        Line& line = found->second;
        line.text = text;
        if (added || line.shape != shape) {
            line.shape = shape;
            draw(index);
        } else {
            line.due = true;
        }
    }

    // Writes `text`, a line that stays, for the video of job `index`, which
    // has ended: its line is not drawn again. Elsewhere than on a terminal,
    // not when it is the video's last line written (a short video's only
    // progress line can be its final count).
    // With --progress jsonl, a "video_done" event with `status` ("done",
    // "partial", "failed", "cancelled", "timed_out") where given, and `text`.
    void finished(std::size_t index, const std::string& text, const char* status = nullptr) {
        const std::lock_guard lock(mutex_);
        ended_.insert(index);
        if (jsonl_) {
            nlohmann::ordered_json event{{"event", "video_done"}};
            if (status != nullptr) {
                event["status"] = status;
            }
            event["text"] = text;
            last_event_.erase(index);
            write_event(with_job(index, std::move(event)));
            return;
        }
        lines_.erase(index);
        if (shown_index_ == index) {
            platform::write_text(platform::Stream::error, wipe());
            shown_.clear();
            shown_index_.reset();
        }
        const auto last = last_written_.find(index);
        const bool written_already = last != last_written_.end() && last->second.text == text;
        if (last != last_written_.end()) {
            last_written_.erase(last);
        }
        if (!written_already) {
            write(text);
        }
    }

    // Wipes the line being redrawn, at the end of the run.
    void done() {
        stop_ticking();
        const std::lock_guard lock(mutex_);
        if (redraw_ && !shown_.empty() && !quiet_) {
            platform::write_text(platform::Stream::error, wipe());
        }
        shown_.clear();
        shown_index_.reset();
        lines_.clear();
    }

private:
    struct Line {
        std::string text;
        LineShape shape;
        bool due = false;  // it has new figures, not drawn yet
    };

    // Once a second until the run ends: the line of the next video with new
    // figures, after the one shown, so that videos running at once take the
    // line in turn.
    void tick() {
        std::unique_lock lock(mutex_);
        while (!woken_.wait_for(lock, redraw_every_, [this] { return stopping_; })) {
            if (const std::optional<std::size_t> next = next_due()) {
                draw(*next);
            }
        }
    }

    std::optional<std::size_t> next_due() const {
        const auto is_due = [](const auto& line) { return line.second.due; };
        const auto after = shown_index_ ? lines_.upper_bound(*shown_index_) : lines_.begin();
        auto found = std::find_if(after, lines_.end(), is_due);
        if (found == lines_.end()) {
            found = std::find_if(lines_.begin(), after, is_due);
            if (found == after) {
                return std::nullopt;
            }
        }
        return found->first;
    }

    // Stops the ticks; the thread ends before this returns.
    void stop_ticking() {
        std::thread ticker;
        {
            const std::lock_guard lock(mutex_);
            stopping_ = true;
            ticker = std::move(ticker_);
        }
        woken_.notify_all();
        if (ticker.joinable()) {
            ticker.join();
        }
    }

    // Draws the line of the video of job `index` in place of the one shown.
    void draw(std::size_t index) {
        Line& line = lines_.at(index);
        line.due = false;
        const std::string wiped = wipe();
        shown_ = first_characters(line.text, 118);
        shown_index_ = index;
        platform::write_text(platform::Stream::error, wiped + shown_);
    }

    // Writes a line that stays: on a terminal, above the line being redrawn.
    void write(const std::string& text) {
        if (quiet_) {
            return;
        }
        if (!redraw_) {
            platform::write_text(platform::Stream::error, text + "\n");
            return;
        }
        platform::write_text(platform::Stream::error, wipe() + text + "\n" + shown_);
    }

    // --progress jsonl: `event` with the seconds since the command started
    // after its "event", written as a line.
    void write_event(nlohmann::ordered_json event) {
        nlohmann::ordered_json timed;
        for (auto item = event.begin(); item != event.end(); ++item) {
            timed[item.key()] = item.value();
            if (item.key() == "event") {
                timed["seconds"] = std::round(std::chrono::duration<double>(Clock::now() - began_).count() * 1000) /
                                   1000;
            }
        }
        platform::write_text(platform::Stream::error,
                             timed.dump(-1, ' ', false, nlohmann::ordered_json::error_handler_t::replace) + "\n");
    }

    // `event` with "job" and job `index`'s keys (name_job) after its "event".
    nlohmann::ordered_json with_job(std::size_t index, nlohmann::ordered_json event) const {
        nlohmann::ordered_json named;
        std::size_t at = 0;
        const auto who = jobs_.find(index);
        for (auto item = event.begin(); item != event.end(); ++item, ++at) {
            if (at == 1) {
                named["job"] = index;
                if (who != jobs_.end()) {
                    named.update(who->second);
                }
            }
            named[item.key()] = item.value();
        }
        return named;
    }

    // What wipes the line being redrawn, leaving the cursor at its start.
    std::string wipe() const { return "\r" + std::string(python_length(shown_), ' ') + "\r"; }

    static constexpr std::chrono::seconds redraw_every_{1};
    static constexpr std::chrono::seconds write_every_{10};
    const bool quiet_;
    const bool redraw_;
    const bool jsonl_;
    const Clock::time_point began_;
    // --progress jsonl: each job's keys (name_job) and when each last had an
    // event (job_event). The jobs that ended (finished), in both forms.
    std::map<std::size_t, nlohmann::ordered_json> jobs_;
    std::map<std::size_t, Clock::time_point> last_event_;
    std::set<std::size_t> ended_;
    std::mutex mutex_;
    // On a terminal: each running video's line, the one being redrawn, and
    // the thread that draws new figures once a second.
    std::map<std::size_t, Line> lines_;
    std::string shown_;
    std::optional<std::size_t> shown_index_;
    std::thread ticker_;
    std::condition_variable woken_;
    bool stopping_ = false;
    // Elsewhere: when each running video's line was last written, and what it said.
    struct Written {
        Clock::time_point when;
        std::string text;
    };
    std::map<std::size_t, Written> last_written_;
};

}  // namespace vml::cli
