// The compare command's run: its jobs run and shown, and what ends it early
// (--timeout, Ctrl+C, the end of the standard input). Private to the compare
// command's files.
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

// --timeout, as the run goes: a thread that checks the run's deadline
// (Deadlines) ten times a second and cancels the run when it is due, or ends
// the command outside the run. Nothing runs without the option.
// (--video-timeout is the run's own: run_comparisons.)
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

    // The run is over: the stage is outside it from now, set under the lock
    // the watch decides under, so that a --timeout due as the run ends has
    // either cancelled it already or ends the command.
    void run_ended() {
        const std::lock_guard lock(mutex_);
        *stage_ = RunStage::outside;
    }

    // The files' bitrate is read for the reports (read_bitrate_stats), after
    // the run: --timeout then stops the reading only. run_ended after it.
    void reading_bitrate() {
        const std::lock_guard lock(mutex_);
        *stage_ = RunStage::reading_bitrate;
    }

    // Whether --timeout cancelled the run.
    bool timed_out() const { return timed_out_; }

    // The latest the command may end with --timeout, past which nothing waits: 2 s after the timeout, which ends
    // the run first (about 0.6 s after it on an RTX 5090).
    std::optional<Clock::time_point> latest_end() const {
        if (!timeout_) {
            return std::nullopt;
        }
        return began_ + std::chrono::seconds(*timeout_) + std::chrono::seconds(2);
    }

private:
    double seconds() const { return std::chrono::duration<double>(Clock::now() - began_).count(); }

    void watch() {
        std::unique_lock lock(mutex_);
        while (!woken_.wait_for(lock, std::chrono::milliseconds(100), [this] { return stopping_; })) {
            const TimeoutAction action =
                deadlines_.due(seconds()).run ? on_run_timeout(*stage_, cancel_.cancelled()) : TimeoutAction::nothing;
            if (action == TimeoutAction::end_command) {
                // Before the run, or while the results are written, as Ctrl+C then: the command ends at once.
                progress_->problem("Timed out after --timeout's " + std::to_string(*timeout_) + " s");
                platform::end_process_now(exit_timeout);
            }
            if (action == TimeoutAction::cancel_run) {
                timed_out_ = true;
                progress_->message("Timed out after --timeout's " + std::to_string(*timeout_) + " s: cancelling...");
                progress_->canceling();
                app_log::write(app_log::Level::info, "vml.job_runner", "Run: cancel requested (--timeout)");
                cancel_.cancel();
                stop_gpu_probes();
            }
            if (action == TimeoutAction::stop_reading) {
                // The run is over and not timed out: the bitrate's reading stops, and the results are given.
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
    std::thread thread_;  // last: it starts once the rest is made
};

// Runs the jobs (`targets`: each job's video) and counts the `saved` runs'
// frames, shown as they go; whether --video-timeout stopped each job.
std::vector<bool> run(Session& session, RunRequest request, const std::vector<TestVideo*>& targets,
                      const std::vector<TestVideo*>& saved, Progress& progress, const CancelToken& cancel,
                      std::optional<long long> video_timeout);
// The videos --video-timeout stopped, marked so in their results.
void say_timed_out_videos(const std::vector<TestVideo*>& targets, const std::vector<bool>& timed_out,
                          long long video_timeout);

// Sets up Ctrl+C; returns what cancels the run as it does, given what to say.
std::function<void(const std::string&)> cancel_on_interrupt(CancelToken cancel,
                                                            const std::shared_ptr<Progress>& progress,
                                                            const std::shared_ptr<std::atomic<RunStage>>& stage);
// --cancel-on-stdin-eof: that, at the end of the standard input.
void cancel_at_end_of_input(const std::function<void(const std::string&)>& interrupt,
                            const std::shared_ptr<std::atomic<RunStage>>& stage);

}  // namespace vml::cli
