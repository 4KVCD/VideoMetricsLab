// CLI progress reporting on stderr: in-place terminal dashboard, periodic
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

#include "dashboard.h"
#include "vml/cancel.h"
#include "vml/platform/console.h"
#include "vml/platform/this_process.h"
#include "vml/python_text.h"

namespace vml::cli {

// Renders run progress to stderr (suppressed by `--quiet` unless `jsonl` is set).
// Terminal comparisons use a dashboard, bitrate uses a single line, and
// redirected stderr receives a plain status update at most every ten seconds.
class Progress {
    using Clock = std::chrono::steady_clock;

public:
    // Formats a job's status line (up to `width` chars) given `since` seconds elapsed since last update.
    using LineText = std::function<std::string(double since, std::size_t width)>;

    // Optional hooks for deterministic JSONL timestamps and complete lines.
    struct EventStream {
        std::function<Clock::time_point()> now;
        std::function<void(const std::string&)> write;
    };

    // When `jsonl` is true (`--progress jsonl`), emits one JSON object per line
    // regardless of `--quiet`.
    explicit Progress(bool quiet, bool jsonl = false, EventStream events = {})
        : quiet_(quiet && !jsonl),
          redraw_(!jsonl && platform::is_terminal(platform::Stream::error)),
          jsonl_(jsonl),
          events_(std::move(events)),
          began_(event_time()) {}
    ~Progress() { done(); }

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

    // Emits a rate-limited (<= 1/s per job) JSONL progress event for `index` while it is active.
    void job_event(std::size_t index, nlohmann::ordered_json event) {
        const std::lock_guard lock(mutex_);
        if (canceling_ || ended_.contains(index)) return;
        const Clock::time_point now = event_time();
        const auto last = last_event_.find(index);
        if (last != last_event_.end() && now - last->second < redraw_every_) {
            return;
        }
        last_event_[index] = now;
        write_event(with_job(index, std::move(event)), now);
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

    // Only attach keys during scoring. The picker has released the terminal by now.
    bool comparisons(std::size_t count, const CancelToken& cancel, bool controls) {
        if (!redraw_ || quiet_) return !controls;
        const std::lock_guard lock(mutex_);
        if (canceling_) return true;
        if (controls) {
            input_.emplace();
            if (!input_->active()) return false;
        }
        output_.emplace(platform::Stream::error);
        color_ = output_->active() && !platform::environment_variable("NO_COLOR");
        dashboard_.total = count;
        cancel_ = cancel;
        return true;
    }

    bool live() const { return redraw_ && !quiet_; }

    void started(std::size_t index, const std::string& name, bool source_only) {
        const std::lock_guard lock(mutex_);
        if (!canceling_ && !ended_.contains(index)) {
            auto& job = dashboard_.active[index];
            job.name = name;
            job.source_only = source_only;
        }
    }

    void changed(std::size_t index, const VideoState& state) {
        const std::lock_guard lock(mutex_);
        if (canceling_ || ended_.contains(index)) return;
        auto& job = dashboard_.active[index];
        if (state.version < job.state.version) return;
        job.state = state;
        job.updated = active_seconds();
        if (!next_draw_) draw_dashboard();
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
        const bool first = ended_.insert(index).second;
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
        if (dashboard_.total) {
            if (first && status) dashboard_.finish(index, status);
            clear_dashboard();
            write(text);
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
        clear_dashboard();
        release_terminal();
        canceling_ = true;
        lines_.clear();
    }

    // Stops the redraw thread and clears any active terminal status line at run end.
    void done() {
        stop_ticking();
        const std::lock_guard lock(mutex_);
        clear_dashboard();
        release_terminal();
        lines_.clear();
    }

private:
    // State for one active job's status line and last non-terminal print time.
    struct Line {
        LineText text;
        Clock::time_point told;
        std::optional<Clock::time_point> written;
    };

    double active_seconds() const { return cancel_->now() - cancel_->paused_seconds(); }

    void release_terminal() {
        if (input_ && cancel_ && cancel_->paused()) cancel_->resume();
        input_.reset();
        output_.reset();
        cancel_.reset();
        dashboard_ = {};
        next_draw_.reset();
    }

    void clear_dashboard() {
        if (!shown_.empty()) platform::write_text(platform::Stream::error, wipe());
        shown_.clear();
        shown_rows_ = 0;
    }

    void read_key() {
        const platform::Key key = input_->poll();
        if (key == platform::Key::end) {
            if (cancel_->paused()) cancel_->resume();
            input_.reset();
        } else if (key == platform::Key::p || key == platform::Key::space) {
            if (cancel_->paused()) cancel_->resume();
            else if (!cancel_->cancelled()) cancel_->pause();
        }
    }

    void draw_dashboard() {
        const auto size = platform::terminal_size(platform::Stream::error);
        const bool paused = cancel_->paused();
        const auto rows = dashboard_.lines(size, active_seconds(), input_.has_value(), paused);
        const std::string erased = wipe();
        if (output_->active()) {
            shown_ = rows.front();
            if (color_) shown_ = (paused ? "\033[33m" : "\033[36m") + shown_ + "\033[0m";
            for (std::size_t i = 1; i < rows.size(); ++i) shown_ += "\r\n" + rows[i];
            shown_rows_ = rows.size();
        } else {
            // Keep the job rather than just the count if cursor movement is unavailable.
            shown_ = paused || rows.size() == 1 ? rows.front() : rows[1];
        }
        platform::write_text(platform::Stream::error, erased + shown_);
        next_draw_ = Clock::now() + redraw_every_;
    }

    void tick() {
        std::unique_lock lock(mutex_);
        while (!stopping_) {
            const auto now = Clock::now();
            auto wake = next_draw_.value_or(now + redraw_every_);
            if (input_) wake = std::min(wake, now + std::chrono::milliseconds(50));
            if (woken_.wait_until(lock, wake, [this] { return stopping_; })) break;
            if (input_) read_key();
            if (next_draw_ && Clock::now() < *next_draw_) continue;
            if (dashboard_.total > dashboard_.completed + dashboard_.failed) {
                draw_dashboard();
            } else {
                next_draw_.reset();
                if (!lines_.empty()) draw();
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

    Clock::time_point event_time() const { return events_.now ? events_.now() : Clock::now(); }

    void write_event(nlohmann::ordered_json event) { write_event(std::move(event), event_time()); }

    // Serializes a JSONL event with elapsed `"seconds"` inserted right after `"event"`.
    void write_event(nlohmann::ordered_json event, Clock::time_point now) {
        nlohmann::ordered_json timed;
        for (auto item = event.begin(); item != event.end(); ++item) {
            timed[item.key()] = item.value();
            if (item.key() == "event") {
                timed["seconds"] = std::round(std::chrono::duration<double>(now - began_).count() * 1000) / 1000;
            }
        }
        const auto line = timed.dump(-1, ' ', false, nlohmann::ordered_json::error_handler_t::replace) + "\n";
        if (events_.write) events_.write(line);
        else platform::write_text(platform::Stream::error, line);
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

    // Erase only our own rows, returning to the beginning of the top line.
    std::string wipe() const {
        if (shown_.empty()) return {};
        if (!shown_rows_) return "\r" + std::string(python_length(shown_), ' ') + "\r";
        std::string text = "\r\033[2K";
        for (std::size_t i = 1; i < shown_rows_; ++i) text += "\033[1A\033[2K";
        return text;
    }

    Dashboard dashboard_;
    std::optional<CancelToken> cancel_;
    std::optional<platform::TerminalInput> input_;
    std::optional<platform::TerminalOutput> output_;
    std::optional<Clock::time_point> next_draw_;
    std::size_t shown_rows_ = 0;
    bool color_ = false;
    static constexpr std::chrono::seconds redraw_every_{1};
    static constexpr std::chrono::seconds write_every_{10};
    static constexpr std::size_t widest_line_ = 118;  // Max terminal line width in code points.
    const bool quiet_;
    const bool redraw_;
    const bool jsonl_;
    const EventStream events_;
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
