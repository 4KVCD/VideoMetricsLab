// Execution, progress reporting, and cancellation/timeout handling for `compare`
// (private to compare implementation).
#pragma once

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "arguments.h"
#include "common.h"
#include "test_video.h"
#include "watch.h"
#include "vml/app_log.h"
#include "vml/cancel.h"
#include "vml/comparison_run.h"
#include "vml/deadlines.h"
#include "vml/isolated.h"
#include "vml/platform/system.h"
#include "vml/session.h"

namespace vml::cli {

// Watchdog thread for `--timeout`: polls Deadlines every 100 ms and cancels
// the active run (or exits immediately outside the run). Not started when
// `--timeout` is unset (`--video-timeout` is enforced inside run_comparisons()).
class RunWatch {
    using Clock = std::chrono::steady_clock;

public:
    RunWatch(const CompareArguments& arguments, CancelToken cancel, std::shared_ptr<Progress> progress,
             std::shared_ptr<std::atomic<RunStage>> stage)
        : timeout_(arguments.timeout),
          cancel_(std::move(cancel)),
          progress_(std::move(progress)),
          stage_(std::move(stage)),
          began_(Clock::now()),
          deadlines_(0.0, timeout_ ? std::optional<double>(static_cast<double>(*timeout_)) : std::nullopt,
                     std::nullopt) {
        if (timeout_) {
            thread_ = std::thread([this] { watch(); });
        }
    }
    ~RunWatch() {
        {
            const std::lock_guard lock(mutex_);
            stopping_ = true;
        }
        woken_.notify_all();
        if (thread_.joinable()) {
            thread_.join();
        }
    }
    RunWatch(const RunWatch&) = delete;
    RunWatch& operator=(const RunWatch&) = delete;

    // Transitions stage to `outside` under `mutex_` so a concurrent timeout
    // either already cancelled the run or terminates cleanly.
    void run_ended() {
        const std::lock_guard lock(mutex_);
        *stage_ = RunStage::outside;
    }

    // Transitions stage to `reading_bitrate` so `--timeout` stops only bitrate
    // probing while preserving already-computed scores.
    void reading_bitrate() {
        const std::lock_guard lock(mutex_);
        *stage_ = RunStage::reading_bitrate;
    }

    // Returns true if `--timeout` cancelled the scoring run.
    bool timed_out() const { return timed_out_; }

    // Hard cutoff 2 s past `--timeout` after which cleanup will not wait further.
    std::optional<Clock::time_point> latest_end() const {
        if (!timeout_) {
            return std::nullopt;
        }
        const auto paused = std::chrono::duration<double>(cancel_.paused_seconds());
        return began_ + std::chrono::seconds(*timeout_) + std::chrono::seconds(2) +
               std::chrono::duration_cast<Clock::duration>(paused);
    }

private:
    double seconds() const {
        return std::chrono::duration<double>(Clock::now() - began_).count() - cancel_.paused_seconds();
    }

    void watch() {
        std::unique_lock lock(mutex_);
        while (!woken_.wait_for(lock, std::chrono::milliseconds(100), [this] { return stopping_; })) {
            const TimeoutAction action =
                deadlines_.due(seconds()).run ? on_run_timeout(*stage_, cancel_.cancelled()) : TimeoutAction::nothing;
            if (action == TimeoutAction::end_command) {
                // Outside scoring (pre-run or writing results): exit immediately with exit_timeout.
                progress_->problem("Timed out after --timeout's " + std::to_string(*timeout_) + " s");
                platform::restore_terminal();
                platform::end_process_now(exit_timeout);
            }
            if (action == TimeoutAction::cancel_run) {
                timed_out_ = true;
                progress_->message("Timed out after --timeout's " + std::to_string(*timeout_) + " s: canceling...");
                progress_->canceling();
                app_log::write(app_log::Level::info, "vml.job_runner", "Run: cancel requested (--timeout)");
                cancel_.cancel();
                stop_gpu_probes();
            }
            if (action == TimeoutAction::stop_reading) {
                // Scoring already finished: cancel only post-run bitrate probing and emit results.
                progress_->message("Timed out after --timeout's " + std::to_string(*timeout_) +
                                   " s: the bitrate's reading stops");
                cancel_.cancel();
            }
        }
    }

    const std::optional<long long> timeout_;
    CancelToken cancel_;
    const std::shared_ptr<Progress> progress_;
    const std::shared_ptr<std::atomic<RunStage>> stage_;
    const Clock::time_point began_;
    std::mutex mutex_;
    std::condition_variable woken_;
    bool stopping_ = false;
    Deadlines deadlines_;
    std::atomic<bool> timed_out_ = false;
    std::thread thread_;  // Declared last so it starts after all other members are initialized.
};

// Executes comparison jobs (`targets`) and counts frames for `saved` runs,
// reporting progress; returns per-job flags indicating `--video-timeout` hits.
std::vector<bool> run(Session& session, RunRequest request, const std::vector<TestVideo*>& targets,
                      const std::vector<TestVideo*>& saved, Progress& progress, const CancelToken& cancel,
                      std::optional<long long> video_timeout, bool controls = false);
// Marks videos stopped by `--video-timeout` with timeout errors in their results.
void say_timed_out_videos(const std::vector<TestVideo*>& targets, const std::vector<bool>& timed_out,
                          long long video_timeout);

// Installs Ctrl+C handler and returns a reusable cancellation callback taking a reason string.
std::function<void(const std::string&)> cancel_on_interrupt(CancelToken cancel,
                                                            const std::shared_ptr<Progress>& progress,
                                                            const std::shared_ptr<std::atomic<RunStage>>& stage);
// Hooks stdin EOF to invoke `interrupt` for `--cancel-on-stdin-eof`.
void cancel_at_end_of_input(const std::function<void(const std::string&)>& interrupt,
                            const std::shared_ptr<std::atomic<RunStage>>& stage);

}  // namespace vml::cli
