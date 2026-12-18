#include "compare_run.h"

#include <algorithm>
#include <cstddef>
#include <cstdio>
#include <mutex>
#include <thread>
#include <utility>
#include <variant>

#include <nlohmann/json.hpp>

#include "codes.h"
#include "vml/append.h"
#include "vml/ffmpeg_run.h"
#include "vml/platform/console.h"
#include "vml/run_errors.h"
#include "vml/video_state.h"
#include "vml/video_view.h"
#include "vml/video_words.h"

namespace vml::cli {

// Rewrites unfinished metrics on `--video-timeout` jobs to carry `codes::timed_out`
// (the underlying scheduler otherwise reports them only as cancelled).
void say_timed_out_videos(const std::vector<TestVideo*>& targets, const std::vector<bool>& timed_out,
                          long long video_timeout) {
    const std::string why =
        "its run took more than --video-timeout's " + std::to_string(video_timeout) + " s, and was stopped";
    for (std::size_t index = 0; index < targets.size() && index < timed_out.size(); ++index) {
        if (!timed_out[index]) {
            continue;
        }
        TestVideo& video = *targets[index];
        if (!video.result) {
            video.error = why;
            video.error_code = codes::timed_out;
        }
        std::vector<std::pair<std::string, std::string>> failures;
        for (const std::string& key : video.metrics) {
            if (!video.result || !video.result->has_metric(key)) {
                failures.emplace_back(key, why);
                video.failure_codes[key] = codes::timed_out;
            }
        }
        video.failures = std::move(failures);
        if (video.facts) {
            for (auto& [key, outcome] : video.facts->metrics) {
                if (outcome.status == metric_failed || outcome.status == metric_cancelled) {
                    outcome = MetricOutcome{metric_failed, why, codes::timed_out};
                }
            }
        }
    }
}

namespace {

// Maps PassState to the `--progress jsonl` `"state"` string. A finished pass
// with metrics still in `to_do` reports `"waiting"` because they may be retried.
std::string_view pass_state_text(const PassState& pass) {
    const auto any = [&pass](MetricPhase phase) {
        return std::any_of(pass.metrics.begin(), pass.metrics.end(),
                           [phase](const MetricState& metric) { return metric.phase == phase; });
    };
    switch (pass.phase) {
    case PassPhase::queued:
        return "waiting";
    case PassPhase::starting:
    case PassPhase::black_bars:
        return "starting";
    case PassPhase::playing:
    case PassPhase::finishing:
        return "running";
    case PassPhase::ended:
        break;
    }
    return any(MetricPhase::to_do)      ? "waiting"
           : any(MetricPhase::failed)   ? "failed"
           : any(MetricPhase::canceled) ? "cancelled"
                                        : "done";
}

// Translates run_comparisons() RunEvents into TestVideo state updates and
// Progress output. Thread-safe across concurrent scheduler lanes.
class RunPrinter {
public:
    RunPrinter(const std::vector<TestVideo*>& targets, const std::vector<TestVideo*>& saved, Progress& progress,
               const CancelToken& cancel, std::optional<long long> video_timeout)
        : targets_(targets),
          saved_(saved),
          progress_(progress),
          cancel_(cancel),
          video_timeout_(video_timeout),
          timed_out_(targets.size(), false),
          shown_(targets.size()) {}

    // Returns per-job flags indicating which jobs were stopped by `--video-timeout`.
    std::vector<bool> timed_out() const {
        const std::lock_guard lock(mutex_);
        return timed_out_;
    }

    void operator()(const run_events::JobStarted& event) {
        TestVideo& target = video(event.job);
        if (progress_.jsonl()) {
            nlohmann::ordered_json who{{"path", platform::path_text(target.path)}};
            if (target.for_display_only) {
                who["cvvdp_display"] = target.display;
            }
            progress_.name_job(event.job, who);
            nlohmann::ordered_json started{{"event", "video_started"}, {"job", event.job}};
            started.update(who);  // Include path and optional secondary CVVDP display.
            progress_.event(std::move(started));
            return;
        }
        progress_.message(target.label() + ": started");
    }
    void operator()(const run_events::VideoChanged& event) {
        for (const FallbackNote& note : event.state.fallbacks) {
            note_fallback(event.job, note);
        }
        if (!progress_.jsonl()) {
            show(event);
            return;
        }
        nlohmann::ordered_json listed = nlohmann::ordered_json::array();
        for (const PassState& pass : event.state.passes) {
            listed.push_back({{"metrics", asked_keys(event.state, pass)},
                              {"state", pass_state_text(pass)},
                              {"done", pass.frames},
                              // Clamp total >= done when container frame count is unknown or exceeded.
                              {"total", std::max(pass.length.value_or(0), pass.frames)},
                              {"fps", pass.fps}});
        }
        progress_.job_event(event.job, {{"event", "progress"}, {"tasks", std::move(listed)}});
    }
    void operator()(const run_events::JobScores& event) {
        TestVideo& target = video(event.job);
        target.result = *event.result;
        // Companion planes are saved to cache, but strip unrequested planes from CLI output.
        drop_planes_not_in(target.result->metric_results, target.metrics);
        using Kind = run_events::JobScores::Kind;
        if (event.kind == Kind::so_far || event.timed_out) {
            return;  // Timed-out jobs were already announced in JobTimedOut.
        }
        if (event.kind == Kind::partly_failed) {
            append(target.failures, event.failures.empty() ? MetricFailures{{"", event.message}} : event.failures);
            progress_.finished(event.job, target.label() + ": some metrics failed: " + event.message, "partial");
            return;
        }
        // Check completion against this job's own metrics (extra CVVDP displays run as separate jobs).
        const bool whole = std::all_of(target.metrics.begin(), target.metrics.end(),
                                       [&event](const std::string& key) { return event.result->has_metric(key); });
        const bool done = whole || !cancel_.cancelled();
        progress_.finished(event.job, target.label() + (done ? ": done" : ": cancelled"), done ? "done" : "cancelled");
    }
    void operator()(const run_events::ScoresWithdrawn& event) {
        std::optional<ComparisonResult>& result = video(event.job).result;
        if (!result) {
            return;
        }
        for (const std::string& key : event.metrics) {
            result->metric_results.remove(key);
        }
        if (result->metric_results.empty()) {
            result.reset();
        }
    }
    void operator()(const run_events::JobFailed& event) {
        TestVideo& target = video(event.job);
        target.error = event.message;
        target.error_code = event.cause == FailureCause::cut_short       ? codes::cut_short
                            : event.cause == FailureCause::decode_failed ? codes::decode_failed
                                                                         : codes::run_failed;
        if (!event.timed_out) {
            progress_.finished(event.job, target.label() + ": failed: " + event.message, "failed");
        }
    }
    void operator()(const run_events::JobFacts& event) {
        TestVideo& target = video(event.job);
        target.facts = *event.facts;
        append(target.facts->metrics, target.not_applicable);
    }
    void operator()(const run_events::JobTimedOut& event) {
        {
            const std::lock_guard lock(mutex_);
            timed_out_[event.job] = true;
        }
        progress_.finished(event.job,
                           video(event.job).label() + ": stopped: took longer than " +
                               std::to_string(video_timeout_.value_or(0)) + " s (--video-timeout)",
                           "timed_out");
    }
    void operator()(const run_events::ScoresSaved&) {}
    void operator()(const run_events::SaveFailed& event) {
        // Emit via problem() even with --quiet so silent cache-save failures are visible.
        TestVideo& target = video(event.job);
        if (!event.deleting) {
            progress_.problem(target.label() + ": the scores could not be saved (" + event.error + ")");
            return;
        }
        const std::string note = "Wrong scores could not be deleted from the saved scores (" + event.error + ")";
        {
            const std::lock_guard lock(mutex_);
            target.note(codes::wrong_scores_saved, note);
        }
        progress_.problem(target.label() + ": " + note);
    }
    void operator()(const run_events::RunCancelled&) {}  // Reported once run() finishes.
    void operator()(const run_events::CountingSaved&) {}
    void operator()(const run_events::SavedCounted& event) {
        if (event.counts) {
            saved_[event.saved]->result->frames_short = event.counts;
        }
        if (event.scored_bit_rate) {
            saved_[event.saved]->result->scored_bit_rate = event.scored_bit_rate;
        }
    }

private:
    TestVideo& video(std::size_t index) const { return *targets_[index]; }

    // Updates the progress line, triggering an immediate terminal redraw when non-numeric text changes.
    void show(const run_events::VideoChanged& event) {
        VideoView view = view_of(event.state);
        bool other_words = false;
        {
            const std::lock_guard lock(mutex_);
            std::optional<VideoView>& shown = shown_[event.job];
            other_words = !shown || !same_but_figures(view, *shown);
            shown = std::move(view);
        }
        progress_.job(
            event.job,
            [name = video(event.job).label(), state = event.state,
             source_only = video(event.job).resample_test.has_value()](double since, std::size_t width) {
                return video_line(name, view_of(state, Hold::none, since), width, source_only);
            },
            other_words);
    }
    // Records a GPU-to-CPU, Vship-fast-to-stock, or decoder fallback note on the
    // video and emits it to progress (structured text for JSON, human wording for stderr).
    void note_fallback(std::size_t index, const FallbackNote& fallback) {
        constexpr std::string_view why_is_logged = "the log, -v, says why";
        std::string note = fallback.text;
        if (note.find(" (") == std::string::npos) {
            note += " (" + std::string(why_is_logged) + ")";
        }
        BackupUsed backup = fallback.backup;
        if (backup.reason.empty()) {
            backup.reason = why_is_logged;
        }
        const std::string said = backup_words(backup);
        const std::lock_guard lock(mutex_);
        if (video(index).note(fallback.code.c_str(), note, said)) {
            if (progress_.jsonl()) {
                progress_.event({{"event", "note"},
                                 {"code", fallback.code},
                                 {"text", note},
                                 {"videos", {platform::path_text(video(index).path)}}});
            } else {
                progress_.message(video(index).label() + ": " + said);
            }
        }
    }

    const std::vector<TestVideo*>& targets_;
    const std::vector<TestVideo*>& saved_;
    Progress& progress_;
    const CancelToken& cancel_;
    const std::optional<long long> video_timeout_;
    mutable std::mutex mutex_;  // Guards notes, timed_out_, and shown_.
    std::vector<bool> timed_out_;
    std::vector<std::optional<VideoView>> shown_;  // Last rendered VideoView per job.
};

}  // namespace

std::vector<bool> run(Session& session, RunRequest request, const std::vector<TestVideo*>& targets,
                      const std::vector<TestVideo*>& saved, Progress& progress, const CancelToken& cancel,
                      std::optional<long long> video_timeout) {
    // Run the 1-second progress ticker for active scoring jobs (skip for cache-only
    // frame counting) and always stop/wipe it before returning.
    struct EndsTheLine {
        Progress* progress;
        ~EndsTheLine() {
            if (progress != nullptr) {
                progress->done();
            }
        }
    } const ends_the_line{request.jobs.empty() ? nullptr : &progress};
    if (ends_the_line.progress != nullptr) {
        progress.start();
    }
    RunPrinter printer(targets, saved, progress, cancel, video_timeout);
    run_comparisons(
        session, std::move(request), [&printer](const RunEvent& event) { std::visit(printer, event); }, cancel);
    return printer.timed_out();
}

// Installs Ctrl+C / SIGTERM / console-close handling and returns the shared
// interrupt callback (also used by `--cancel-on-stdin-eof`).
// - Outside running/reading_bitrate (or on a second interrupt): exits immediately (130).
// - During running/reading_bitrate: cancels cleanly and stops GPU probes so partial results print.
std::function<void(const std::string&)> cancel_on_interrupt(CancelToken cancel,
                                                            const std::shared_ptr<Progress>& progress,
                                                            const std::shared_ptr<std::atomic<RunStage>>& stage) {
    auto asked = std::make_shared<std::atomic<bool>>(false);
    const std::function<void(const std::string&)> interrupt = [cancel, progress, stage,
                                                               asked](const std::string& saying) mutable {
        if ((*stage != RunStage::running && *stage != RunStage::reading_bitrate) || asked->exchange(true)) {
            platform::end_process_now(exit_cancelled);
        }
        progress->message(saying);
        progress->canceling();
        app_log::write(app_log::Level::info, "vml.job_runner", "Run: cancel requested");
        cancel.cancel();
        stop_gpu_probes();
    };
    platform::on_interrupt([interrupt] { interrupt("Cancelling..."); });
    return interrupt;
}

// Drains stdin on a detached thread for `--cancel-on-stdin-eof`; invokes
// `interrupt` on EOF unless results have already been emitted.
void cancel_at_end_of_input(const std::function<void(const std::string&)>& interrupt,
                            const std::shared_ptr<std::atomic<RunStage>>& stage) {
    std::thread([interrupt, stage] {
        char buffer[4096];
        while (std::fread(buffer, 1, sizeof buffer, stdin) > 0) {
        }
        if (*stage != RunStage::results_given) {
            interrupt("Standard input ended: cancelling...");
        }
    }).detach();
}

}  // namespace vml::cli
