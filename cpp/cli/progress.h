// A command's progress on standard error: lines, the line a terminal redraws, or
// --progress jsonl's events.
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

// The run's progress on stderr, nothing with --quiet: lines that stay, and how far the videos are. On a terminal that is
// one line, of the first of the running videos until it ends, then of the next: redrawn in place, as the window draws its
// lines, at once when its words change, and once a second as its figures go on. Elsewhere each video's line is written
// out, at most every ten seconds.
class Progress {
    using Clock = std::chrono::steady_clock;

public:
    // Makes a video's line, of at most `width` characters, as it is `since` seconds after it was told.
    using LineText = std::function<std::string(double since, std::size_t width)>;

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

    // What the line of the video of job `index` says from now on; `other_words`: not only other figures. Not once it has
    // ended (finished): a stopped video's tasks may still tell their state.
    void job(std::size_t index, LineText text, bool other_words) {
        if (quiet_ || jsonl_) {  // (jsonl: job_event)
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

    // Writes `text`, a line that stays, for the video of job `index`, which
    // has ended: its line is not drawn again.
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

    // The run's Cancel was asked for, as a message has said: the line being redrawn is wiped, and none is drawn or
    // written from now on, as its figures would go on as if nothing had happened.
    void canceling() {
        const std::lock_guard lock(mutex_);
        if (redraw_ && !quiet_ && !shown_.empty()) {
            platform::write_text(platform::Stream::error, wipe());
        }
        canceling_ = true;
        shown_.clear();
        lines_.clear();
    }

    // Wipes the line being redrawn, at the end of the run.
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
    // A running video's line, when it was told, and when it was written last (elsewhere than on a terminal).
    struct Line {
        LineText text;
        Clock::time_point told;
        std::optional<Clock::time_point> written;
    };

    // Once a second until the run ends: the line with its new figures.
    void tick() {
        std::unique_lock lock(mutex_);
        while (!woken_.wait_for(lock, redraw_every_, [this] { return stopping_; })) {
            if (!lines_.empty()) {
                draw();
            }
        }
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

    // Draws the first running video's line in place of the one shown.
    void draw() {
        const Line& line = lines_.begin()->second;
        const std::string wiped = wipe();
        shown_ = line.text(std::chrono::duration<double>(Clock::now() - line.told).count(), widest_line_);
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
    static constexpr std::size_t widest_line_ = 118;  // characters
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
    // The running videos; on a terminal the line being redrawn, and the thread that draws new figures once a second.
    std::map<std::size_t, Line> lines_;
    std::string shown_;
    std::thread ticker_;
    std::condition_variable woken_;
    bool stopping_ = false;
    bool canceling_ = false;  // canceling() was called
};

}  // namespace vml::cli
