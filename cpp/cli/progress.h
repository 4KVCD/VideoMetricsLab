// CLI progress reporting on stderr: in-place terminal dashboard, periodic
// log lines for redirected stderr, or structured `--progress jsonl` events.
#pragma once

#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <functional>
#include <map>
#include <mutex>
#include <optional>
#include <set>
#include <string>
#include <thread>

#include <nlohmann/json.hpp>

#include "dashboard.h"
#include "vml/cancel.h"
#include "vml/platform/console.h"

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
    explicit Progress(bool quiet, bool jsonl = false, EventStream events = {});
    ~Progress();

    bool jsonl() const { return jsonl_; }

    // Emits a JSONL `event` line, injecting elapsed `"seconds"` immediately after `"event"`.
    void event(nlohmann::ordered_json event);

    // Registers identifying JSON fields (e.g. video path) attached to all JSONL events for job `index`.
    void name_job(std::size_t index, nlohmann::ordered_json who);

    // Emits a rate-limited (<= 1/s per job) JSONL progress event for `index` while it is active.
    void job_event(std::size_t index, nlohmann::ordered_json event);

    // Writes a persistent informational line (suppressed by --quiet in text mode).
    void message(const std::string& text);

    // Writes a persistent error/warning line (always shown, even with --quiet).
    void problem(const std::string& text);

    // Only attach keys during scoring. The picker has released the terminal by now.
    bool comparisons(std::size_t count, const CancelToken& cancel, bool controls);

    bool live() const { return redraw_ && !quiet_; }

    void started(std::size_t index, const std::string& name, bool source_only);
    void changed(std::size_t index, const VideoState& state);

    // Starts the 1-second terminal redraw thread until done().
    void start();

    // Updates the active status line for job `index` (`other_words` forces an
    // immediate terminal redraw). Ignored after finished() or canceling().
    void job(std::size_t index, LineText text, bool other_words);

    // Marks job `index` finished, prints persistent summary `text`, and emits
    // a JSONL `video_done` event (with optional `status`: done/partial/failed/cancelled/timed_out).
    void finished(std::size_t index, const std::string& text, const char* status = nullptr);

    // Clears the in-place terminal line and suppresses further job updates once cancellation begins.
    void canceling();

    // Stops the redraw thread and clears any active terminal status line at run end.
    void done();

private:
    // State for one active job's status line and last non-terminal print time.
    struct Line {
        LineText text;
        Clock::time_point told;
        std::optional<Clock::time_point> written;
    };

    double active_seconds() const;
    void release_terminal();
    void clear_dashboard();
    void read_key();
    void draw_dashboard();
    void tick();
    void stop_ticking();
    void draw();
    void write(const std::string& text);
    Clock::time_point event_time() const;
    void write_event(nlohmann::ordered_json event);
    void write_event(nlohmann::ordered_json event, Clock::time_point now);
    nlohmann::ordered_json with_job(std::size_t index, nlohmann::ordered_json event) const;
    std::string wipe() const;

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
