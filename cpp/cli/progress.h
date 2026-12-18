// CLI progress reporting on stderr: in-place terminal status line, periodic
// log lines for redirected stderr, or structured `--progress jsonl` events.
#pragma once

#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <functional>
#include <limits>
#include <map>
#include <mutex>
#include <optional>
#include <set>
#include <string>
#include <thread>
#include <utility>

#include <nlohmann/json.hpp>

#include "vml/platform/console.h"
#include "vml/python_text.h"

namespace vml::cli {

// Renders run progress to stderr (suppressed by `--quiet` unless `jsonl` is set).
// On an interactive terminal, redraws a single status line in place for the
// first active job (immediately on text changes, once per second for counters);
// on non-terminal stderr, prints periodic status lines at most every 10 seconds.
class Progress {
    using Clock = std::chrono::steady_clock;

public:
    // Formats a job's status line (up to `width` chars) given `since` seconds elapsed since last update.
    using LineText = std::function<std::string(double since, std::size_t width)>;

    // When `jsonl` is true (`--progress jsonl`), emits one JSON object per line
    // regardless of `--quiet`.
    explicit Progress(bool quiet, bool jsonl = false)
        : quiet_(quiet && !jsonl),
          redraw_(!jsonl && platform::is_terminal(platform::Stream::error)),
          jsonl_(jsonl),
          began_(Clock::now()) {}
    ~Progress() { stop_ticking(); }

    bool jsonl() const { return jsonl_; }

    // Emits a JSONL `event` line, injecting elapsed `"seconds"` immediately after `"event"`.
    void event(nlohmann::ordered_json event) {
        const std::lock_guard lock(mutex_);
        write_event(std::move(event));
    }

    // Registers identifying JSON fields (e.g. video path) attached to all JSONL events for job `index`.
    void name_job(std::size_t index, nlohmann::ordered_json who) {
        const std::lock_guard lock(mutex_);
        jobs_[index] = std::move(who);
    }

    // Emits a rate-limited (<= 1/s per job) JSONL progress event for `index` unless it already finished.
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

    // Writes a persistent informational line (suppressed by --quiet in text mode).
    void message(const std::string& text) {
        const std::lock_guard lock(mutex_);
        if (jsonl_) {
            write_event({{"event", "message"}, {"text", text}});
            return;
        }
        write(text);
    }

    // Writes a persistent error/warning line (always shown, even with --quiet).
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

    // Starts the 1-second terminal redraw thread until done().
    void start() {
        const std::lock_guard lock(mutex_);
        if (redraw_ && !quiet_ && !ticker_.joinable()) {
            stopping_ = false;
            ticker_ = std::thread([this] { tick(); });
        }
    }

    // Updates the active status line for job `index` (`other_words` forces an
    // immediate terminal redraw). Ignored after finished() or canceling().
    void job(std::size_t index, LineText text, bool other_words) {
        if (quiet_ || jsonl_) {  // JSONL uses job_event() instead.
            return;
        }
        const std::lock_guard lock(mutex_);
        if (canceling_ || ended_.contains(index)) {
            return;
        }
        const auto [found, added] = lines_.try_emplace(index);
        Line& line = found->second;
        line.text = std::move(text);
        line.told = Clock::now();
        if (!redraw_) {
            if (!line.written || line.told - *line.written >= write_every_) {
                line.written = line.told;
                write(line.text(0.0, std::numeric_limits<std::size_t>::max()));
            }
        } else if (lines_.begin()->first == index && (added || other_words)) {
            draw();
        }
    }

    // Marks job `index` finished, prints persistent summary `text`, and emits
    // a JSONL `video_done` event (with optional `status`: done/partial/failed/cancelled/timed_out).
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
        const bool was_shown = !lines_.empty() && lines_.begin()->first == index;
        lines_.erase(index);
        if (was_shown && redraw_ && !quiet_) {
            platform::write_text(platform::Stream::error, wipe());
            shown_.clear();
        }
        write(text);
        if (was_shown && redraw_ && !quiet_ && !lines_.empty()) {
            draw();
        }
    }

    // Clears the in-place terminal line and suppresses further job updates once cancellation begins.
    void canceling() {
        const std::lock_guard lock(mutex_);
        if (redraw_ && !quiet_ && !shown_.empty()) {
            platform::write_text(platform::Stream::error, wipe());
        }
        canceling_ = true;
        shown_.clear();
        lines_.clear();
    }

    // Stops the redraw thread and clears any active terminal status line at run end.
    void done() {
        stop_ticking();
        const std::lock_guard lock(mutex_);
        if (redraw_ && !shown_.empty() && !quiet_) {
            platform::write_text(platform::Stream::error, wipe());
        }
        shown_.clear();
        lines_.clear();
    }

private:
    // State for one active job's status line and last non-terminal print time.
    struct Line {
        LineText text;
        Clock::time_point told;
        std::optional<Clock::time_point> written;
    };

    // Background loop refreshing the terminal status line every second.
    void tick() {
        std::unique_lock lock(mutex_);
        while (!woken_.wait_for(lock, redraw_every_, [this] { return stopping_; })) {
            if (!lines_.empty()) {
                draw();
            }
        }
    }

    // Signals and joins the redraw thread.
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

    // Redraws the first active job's line in place on stderr.
    void draw() {
        const Line& line = lines_.begin()->second;
        const std::string wiped = wipe();
        shown_ = line.text(std::chrono::duration<double>(Clock::now() - line.told).count(), widest_line_);
        platform::write_text(platform::Stream::error, wiped + shown_);
    }

    // Prints a persistent line (above the redrawn status line when on a terminal).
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

    // Serializes a JSONL event with elapsed `"seconds"` inserted right after `"event"`.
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

    // Inserts `"job"` and registered job metadata immediately after `"event"`.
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

    // Returns carriage-return padding sequence that erases the currently displayed line.
    std::string wipe() const { return "\r" + std::string(python_length(shown_), ' ') + "\r"; }

    static constexpr std::chrono::seconds redraw_every_{1};
    static constexpr std::chrono::seconds write_every_{10};
    static constexpr std::size_t widest_line_ = 118;  // Max terminal line width in code points.
    const bool quiet_;
    const bool redraw_;
    const bool jsonl_;
    const Clock::time_point began_;
    // Per-job JSONL metadata, rate-limit timestamps, and finished job IDs.
    std::map<std::size_t, nlohmann::ordered_json> jobs_;
    std::map<std::size_t, Clock::time_point> last_event_;
    std::set<std::size_t> ended_;
    std::mutex mutex_;
    // Active job lines, currently rendered terminal line, and 1-second ticker thread.
    std::map<std::size_t, Line> lines_;
    std::string shown_;
    std::thread ticker_;
    std::condition_variable woken_;
    bool stopping_ = false;
    bool canceling_ = false;  // True once canceling() has been called.
};

}  // namespace vml::cli
