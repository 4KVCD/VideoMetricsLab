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

// Each video that --video-timeout stopped (`timed_out`: each job's), as the
// results say it: what it had not finished failed with the code timed_out,
// where the run would say only that it was cancelled.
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

// A pass as --progress jsonl has it ("state"). One that gave no score of some metrics waits with them: they may be tried
// again.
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

// What the command line does with each event of the run (run_comparisons):
// each video's result, or why it or some of its metrics failed, kept in its
// TestVideo (`targets` holds each job's, `saved` each saved run's), and the
// run's progress shown (Progress). Called from the run's threads at once:
// each job's events come from one lane at a time, and what jobs share is
// locked.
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

    // Each job: whether --video-timeout stopped it.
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
            started.update(who);  // its path, and its display (a further one)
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
                              // Programs read the frames done where the number of frames is not known
                              {"total", std::max(pass.length.value_or(0), pass.frames)},
                              {"fps", pass.fps}});
        }
        progress_.job_event(event.job, {{"event", "progress"}, {"tasks", std::move(listed)}});
    }
    void operator()(const run_events::JobScores& event) {
        TestVideo& target = video(event.job);
        target.result = *event.result;
        // Every plane calculated is saved; the outputs have those asked for.
        drop_planes_not_in(target.result->metric_results, target.metrics);
        using Kind = run_events::JobScores::Kind;
        if (event.kind == Kind::so_far || event.timed_out) {
            return;  // a timed-out video was said as it was stopped
        }
        if (event.kind == Kind::partly_failed) {
            append(target.failures, event.failures.empty() ? MetricFailures{{"", event.message}} : event.failures);
            progress_.finished(event.job, target.label() + ": some metrics failed: " + event.message, "partial");
            return;
        }
        // A cancelled run also sends what a video had finished, which the
        // tables and the JSON call cancelled. Judged by this job's own
        // result: the jobs of its other displays run on their own threads.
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
        // With -q too: the run looks right, and nothing would say they are not kept.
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
    void operator()(const run_events::RunCancelled&) {}  // said as the run ends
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

    // The video's line, drawn at once where it says something else than before.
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
    // A metric that fell back from the GPU, to the CPU or to stock Vship
    // 5.1.2, as its task's status says, or a video the app's own decoder
    // failed or refused and the pass decoded another way: a note, so that the
    // results (and the JSON) say where it was calculated or how it was
    // decoded, and why, not the CPU column alone.
    void note_fallback(std::size_t index, const FallbackNote& fallback) {
        // For programs as the engine says it, which names the metrics or the
        // pass, and why, where it knows; for people in the line's words.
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
    mutable std::mutex mutex_;  // guards the notes, timed_out_ and shown_
    std::vector<bool> timed_out_;
    std::vector<std::optional<VideoView>> shown_;  // what each job's line says
};

}  // namespace

// Runs the jobs and counts the saved runs' frames (run_comparisons),
// keeping each video's result, or why it or some of its metrics failed, in
// its TestVideo (`targets` holds each job's, `saved` each saved run's), and
// showing the run's progress (Progress). It returns once the run's saves are
// written, with whether --video-timeout stopped each job.
std::vector<bool> run(Session& session, RunRequest request, const std::vector<TestVideo*>& targets,
                      const std::vector<TestVideo*>& saved, Progress& progress, const CancelToken& cancel,
                      std::optional<long long> video_timeout) {
    // The line being redrawn is drawn with new figures once a second while
    // the jobs last, and ends with the run, however the run ends: after its
    // saves, which the results written next, and the run's time, follow. A
    // run that only counts saved videos' frames draws none.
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

// Ctrl+C: outside the run, the command ends at once with exit code 130 and
// nothing more, as the Python app's KeyboardInterrupt ends it. An FFmpeg
// check or ffprobe under way ends with it, as this process's job ends.
// During the run (RunStage::running), the run is cancelled and what finished is
// reported, and the GPU checks started with the command are ended (a task
// of the run may be waiting for one: nothing after the run asks for one);
// a second Ctrl+C (or SIGTERM) ends the command at once, for a
// run whose cancel does not come back (a GPU driver that hangs). Closing the
// console window (or End task on it) is a Ctrl+C. Set up
// first: the checks and probes before the run can take a while (60 s for
// ffprobe on a slow share). The handler outlives the command, so it shares
// what it uses.
// Returns the same, for other ends of the run (--cancel-on-stdin-eof),
// taking what to say ("Cancelling..." for Ctrl+C).
std::function<void(const std::string&)> cancel_on_interrupt(CancelToken cancel,
                                                            const std::shared_ptr<Progress>& progress,
                                                            const std::shared_ptr<std::atomic<RunStage>>& stage) {
    auto asked = std::make_shared<std::atomic<bool>>(false);
    const std::function<void(const std::string&)> interrupt = [cancel, progress, stage,
                                                               asked](const std::string& saying) mutable {
        // While the bitrate is read after the run, as during it: the reading stops, and the results are given.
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

// --cancel-on-stdin-eof: standard input read to its end on a thread of its
// own, which then cancels the run as Ctrl+C does (`interrupt`): unless the
// results are given already (`stage`), when a program that has read them
// closes it and the command ends as the run did. Whatever is written to it
// is read and dropped.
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
