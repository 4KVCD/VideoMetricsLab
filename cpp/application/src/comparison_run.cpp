#include "vml/comparison_run.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <exception>
#include <mutex>
#include <thread>
#include <utility>

#include "vml/app_log.h"
#include "vml/deadlines.h"
#include "vml/frame_pairing.h"
#include "vml/gpu_frames.h"
#include "vml/hardware_decoding.h"
#include "vml/metric_cache.h"
#include "vml/perceptual.h"
#include "vml/platform/system.h"
#include "vml/session.h"
#include "vml/vship_run.h"

namespace vml {

namespace {

using namespace run_events;

const app_log::Logger logger("vml.job_runner");

// Finds the black bars of each video that detects them, in list order, on a
// thread of its own as the run starts: each job would otherwise detect its
// own as it starts, a minute or more of FFmpeg for a long video, while the
// run ahead of it goes on, rather than hold up its own job. A job whose bars
// are being found waits for that answer, and takes it (job_crops), so the
// crops, and the scores, are those it would find itself. What fails is left
// for the job, which meets it again and says why. On a part of the run's
// token (`run`): paused and cancelled with the run; stops, ending a
// detection under way, as it goes.
class BlackBarsAhead {
public:
    BlackBarsAhead(const std::vector<VmafJob>& jobs, std::string ffmpeg, const CancelToken& run)
        : stop_(run.child()), thread_([this, &jobs, ffmpeg = std::move(ffmpeg)] {
              for (const VmafJob& job : jobs) {
                  if (stop_.cancelled()) {
                      return;
                  }
                  if (!detects_black_bars(job.options.crop_mode)) {
                      continue;
                  }
                  try {
                      job_crops(job, ffmpeg, stop_);
                  } catch (const std::exception&) {  // Cancelled too
                  }
              }
          }) {}
    BlackBarsAhead(const BlackBarsAhead&) = delete;
    BlackBarsAhead& operator=(const BlackBarsAhead&) = delete;
    ~BlackBarsAhead() {
        stop_.cancel();
        thread_.join();
    }

private:
    CancelToken stop_;  // before thread_, which uses it
    std::thread thread_;
};

// Makes the video fingerprint of each reference whose scores the run saves
// (fingerprint_ahead) as the run starts: a save records it (identity.json),
// so the first video's save would otherwise wait for the reference's five
// decodes, and every save queued after it too. A save asking for it
// meanwhile waits for this one. On a token of its own, not the run's: a
// cancelled run still saves what its videos finished, and those saves need
// it. Stops, ending the decodes under way, as it goes, once the saves are
// written.
class FingerprintsAhead {
public:
    explicit FingerprintsAhead(std::vector<std::filesystem::path> references)
        : thread_([this, references = std::move(references)] {
              for (const std::filesystem::path& reference : references) {
                  if (stop_.cancelled()) {
                      return;
                  }
                  try {
                      fingerprint_ahead(reference, stop_);
                  } catch (const std::exception&) {  // left for the save, which meets it again
                  }
              }
          }) {}
    FingerprintsAhead(const FingerprintsAhead&) = delete;
    FingerprintsAhead& operator=(const FingerprintsAhead&) = delete;
    ~FingerprintsAhead() {
        stop_.cancel();
        thread_.join();
    }

private:
    CancelToken stop_;  // before thread_, which uses it
    std::thread thread_;
};

// Tells `on_event` `event`, from a thread whose caller must not throw (the
// write queue's).
void tell_safely(const RunEventSink& on_event, RunEvent event) {
    try {
        on_event(std::move(event));
    } catch (const std::exception& error) {
        logger.error(std::string("A run's event was not taken: ") + error.what());
    }
}

// A run's saves, on the Session's write queue one at a time (a video's CVVDP
// on further displays shares its comparison folder's context.json), so that
// a video's next task does not wait for its save. Counted, so that the run
// ends once its own saves are written, whatever else is queued.
class RunSaves {
public:
    RunSaves(WriteQueue& writes, const RunEventSink& on_event) : writes_(writes), on_event_(on_event) {}
    RunSaves(const RunSaves&) = delete;
    RunSaves& operator=(const RunSaves&) = delete;
    ~RunSaves() { wait(); }

    // Saves `result`, job `job`'s, as `target` says, then tells ScoresSaved or
    // SaveFailed. The write shares the result: nothing is copied.
    void save(std::size_t job, const SaveTarget& target, std::shared_ptr<const ComparisonResult> result) {
        {
            const std::lock_guard lock(mutex_);
            ++pending_;
        }
        try {
            submit(job, target, std::move(result));
        } catch (...) {
            done();  // never queued: not waited for
            throw;
        }
    }

    // Waits until every save asked for has been written and told.
    void wait() {
        std::unique_lock lock(mutex_);
        written_.wait(lock, [this] { return pending_ == 0; });
    }

private:
    void submit(std::size_t job, const SaveTarget& target, std::shared_ptr<const ComparisonResult> result) {
        auto folder = std::make_shared<std::filesystem::path>();
        writes_.submit(
            [target, result = std::move(result), folder] {
                *folder = store_result(target.folder, result->source, target.test, target.recipe, *result, target.label,
                                       target.metrics);
            },
            [this, job, folder](const std::string& error) {
                if (error.empty()) {
                    tell_safely(on_event_, ScoresSaved{job, *folder});
                } else {
                    tell_safely(on_event_, SaveFailed{job, error});
                }
                done();
            });
    }
    // A save asked for has ended.
    void done() {
        const std::lock_guard lock(mutex_);
        --pending_;
        written_.notify_all();
    }

    WriteQueue& writes_;
    const RunEventSink& on_event_;
    std::mutex mutex_;
    std::condition_variable written_;
    std::size_t pending_ = 0;
};

// One run of run_comparisons: the jobs' scheduler, their events turned into
// RunEvents, the saves, and the --video-timeout watch.
class ComparisonRun {
public:
    ComparisonRun(Session& session, RunRequest& request, const RunEventSink& on_event, const CancelToken& cancel)
        : on_event_(on_event),
          cancel_(cancel),
          environment_(std::move(request.environment)),
          read_whole_files_(request.read_whole_files),
          video_timeout_(request.video_timeout),
          saves_(saves_of(request.jobs)),
          saving_(session.writes(), on_event),
          ended_(request.jobs.size(), false),
          timed_out_(request.jobs.size(), false),
          deadlines_(0.0, std::nullopt, request.video_timeout),
          scheduler_(jobs_of(request.jobs), events(), task_runner(), perceptual_runner(), request.gpu_metrics_together,
                     cancel) {}
    ComparisonRun(const ComparisonRun&) = delete;
    ComparisonRun& operator=(const ComparisonRun&) = delete;
    ~ComparisonRun() { stop_watch(); }

    void run() {
        trust_gpu_decoding();  // found wrong in an earlier run, maybe under another program's load: asked again
        scheduler_.calculate_saved_scores_of_other_bars(environment_.ffmpeg);
        const FingerprintsAhead fingerprints_ahead(saved_references());
        const BlackBarsAhead bars_ahead(scheduler_.jobs(), environment_.ffmpeg, cancel_);
        // The run's saves are written while the look-ahead still runs, on
        // every path (a throw too): a save waits for its reference's
        // fingerprint, which ending the look-ahead would stop.
        const SavesWritten saves_written{saving_};
        start_watch();
        scheduler_.run();
        stop_watch();
    }

    // The run was cancelled: told once, however it was found.
    void tell_cancelled() {
        if (!cancel_told_.exchange(true)) {
            on_event_(RunCancelled{});
        }
    }

    // The run itself failed (`why`): every job not ended fails with it.
    void fail_the_rest(const std::string& why) {
        for (std::size_t job = 0; job < ended_.size(); ++job) {
            if (end(job)) {
                on_event_(JobFailed{job, why, "", false});
            }
        }
    }

    // Waits for the run's saves (also done as it goes).
    void wait_for_saves() { saving_.wait(); }

private:
    struct SavesWritten {
        RunSaves& saves;
        ~SavesWritten() { saves.wait(); }
    };

    static std::vector<std::optional<SaveTarget>> saves_of(std::vector<RunJob>& jobs) {
        std::vector<std::optional<SaveTarget>> saves;
        for (RunJob& job : jobs) {
            saves.push_back(std::move(job.save));
        }
        return saves;
    }
    static std::vector<VmafJob> jobs_of(std::vector<RunJob>& jobs) {
        std::vector<VmafJob> plain;
        for (RunJob& job : jobs) {
            plain.push_back(std::move(job.job));
        }
        return plain;
    }

    // The references of the jobs whose scores are saved, each once.
    std::vector<std::filesystem::path> saved_references() const {
        std::vector<std::filesystem::path> references;
        const std::vector<VmafJob>& jobs = scheduler_.jobs();
        for (std::size_t job = 0; job < jobs.size(); ++job) {
            const std::filesystem::path& reference = jobs[job].source_info.path;
            if (saves_[job] && std::ranges::count(references, reference) == 0) {
                references.push_back(reference);
            }
        }
        return references;
    }

    // Marks job `job` ended; false when it had ended already.
    bool end(std::size_t job) {
        const std::lock_guard lock(mutex_);
        deadlines_.ended(job);
        if (ended_[job]) {
            return false;
        }
        ended_[job] = true;
        return true;
    }
    bool timed_out(std::size_t job) {
        const std::lock_guard lock(mutex_);
        return timed_out_[job];
    }

    // The run's own clock less its pauses: what --video-timeout counts.
    double running_seconds() const { return cancel_.now() - cancel_.paused_seconds(); }

    // Tells job `job`'s scores, `result` (partly_failed: with what failed),
    // and saves them where the job is saved: told first, so that its
    // ScoresSaved comes after them. The event and the save share one copy.
    void tell_scores(std::size_t job, JobScores::Kind kind, const ComparisonResult& result,
                     const std::string& message = {}, const std::string& stderr_tail = {},
                     const MetricFailures& failures = {}) {
        auto shared = std::make_shared<const ComparisonResult>(result);
        on_event_(JobScores{job, kind, shared, message, stderr_tail, failures, timed_out(job)});
        if (saves_[job]) {
            saving_.save(job, *saves_[job], std::move(shared));
        }
    }

    RunEvents events() {
        RunEvents events;
        events.job_started = [this](std::size_t job) {
            {
                const std::lock_guard lock(mutex_);
                deadlines_.started(job, running_seconds());
            }
            on_event_(JobStarted{job});
        };
        events.task_progress = [this](std::size_t job, const std::vector<TaskSnapshot>& tasks) {
            on_event_(JobProgress{job, tasks});
        };
        events.result_updated = [this](std::size_t job, const ComparisonResult& result) {
            tell_scores(job, JobScores::Kind::so_far, result);
        };
        events.job_finished = [this](std::size_t job, const ComparisonResult& result) {
            end(job);
            tell_scores(job, JobScores::Kind::finished, result);
        };
        events.job_partially_failed = [this](std::size_t job, const ComparisonResult& result,
                                             const std::string& message, const std::string& stderr_tail,
                                             const MetricFailures& failures) {
            end(job);
            tell_scores(job, JobScores::Kind::partly_failed, result, message, stderr_tail, failures);
        };
        events.job_failed = [this](std::size_t job, const std::string& message, const std::string& stderr_tail) {
            end(job);
            on_event_(JobFailed{job, message, stderr_tail, timed_out(job)});
        };
        events.job_facts = [this](std::size_t job, const RunFacts& facts) {
            on_event_(JobFacts{job, std::make_shared<const RunFacts>(facts)});
        };
        events.cancelled = [this] { tell_cancelled(); };
        // The counts files state, always (they cost nothing); whole files read
        // only when asked. Each file once: every test video's pairing asks for
        // the reference's.
        events.count_frames =
            counting_each_file_once(container_frame_counter(environment_.ffprobe, cancel_, read_whole_files_));
        return events;
    }

    // Each job on its own token (JobScheduler), given here as `token`.
    TaskRunner task_runner() const {
        return [this](const VmafJob& job, const VmafOptions& options, const ProgressCallback& on_progress,
                      const StatusCallback& on_status, const CancelToken& token) {
            return run_job_task(environment_, job, options, on_progress, on_status, token);
        };
    }
    PerceptualRunner perceptual_runner() const {
        return [this](const VmafJob& job, const std::vector<std::string>& keys, bool together,
                      const PerceptualHooks& hooks, const CancelToken& token) {
            const PerceptualRequest request{environment_, job.source_info,         job.distorted_info,
                                            job.options,  job.perceptual_backends, job.cvvdp};
            return run_perceptual_task(request, keys, together, hooks, token);
        };
    }

    // --video-timeout: ten times a second, each video due is marked timed out
    // and told (JobTimedOut), then stopped alone, so that every later event
    // of it says timed_out. Nothing runs without the option.
    void start_watch() {
        if (video_timeout_) {
            watch_ = std::thread([this] { watch(); });
        }
    }
    void stop_watch() {
        {
            const std::lock_guard lock(mutex_);
            stopping_ = true;
        }
        woken_.notify_all();
        if (watch_.joinable()) {
            watch_.join();
        }
    }
    void watch() {
        std::unique_lock lock(mutex_);
        while (!woken_.wait_for(lock, std::chrono::milliseconds(100), [this] { return stopping_; })) {
            const std::vector<std::size_t> due = deadlines_.due(running_seconds()).jobs;
            if (due.empty() || cancel_.cancelled()) {
                continue;  // a cancelled run stops every video anyway
            }
            for (const std::size_t job : due) {
                timed_out_[job] = true;
            }
            lock.unlock();
            for (const std::size_t job : due) {
                on_event_(JobTimedOut{job});
                scheduler_.cancel_job(job);
            }
            lock.lock();
        }
    }

    const RunEventSink& on_event_;
    const CancelToken& cancel_;
    const RunEnvironment environment_;
    const bool read_whole_files_;
    const std::optional<double> video_timeout_;
    const std::vector<std::optional<SaveTarget>> saves_;  // each job's
    RunSaves saving_;  // before the scheduler: its saves are waited for after the scheduler has gone
    // Guards what follows.
    std::mutex mutex_;
    std::condition_variable woken_;
    std::vector<bool> ended_;      // each job: its result or failure told
    std::vector<bool> timed_out_;  // each job: stopped by --video-timeout
    Deadlines deadlines_;
    bool stopping_ = false;
    std::atomic<bool> cancel_told_ = false;
    JobScheduler scheduler_;  // after what its events use
    std::thread watch_;       // last: started once the rest is made
};

}  // namespace

void run_comparisons(Session& session, RunRequest request, const RunEventSink& on_event, const CancelToken& cancel) {
    ComparisonRun run(session, request, on_event, cancel);
    // A background boundary: whatever goes wrong ends the videos the run had
    // not ended, with why, rather than the program.
    try {
        run.run();
    } catch (const Cancelled&) {
        run.tell_cancelled();  // the videos not ended are cancelled, as the run is: not failed
    } catch (const std::exception& error) {
        logger.error(std::string("The run failed: ") + error.what());
        run.fail_the_rest(error.what());
    }
    run.wait_for_saves();
}

RunEnvironment run_environment(const ToolsStatus& tools, const std::vector<VmafJob>& jobs) {
    const bool gpu_decode =
        std::any_of(jobs.begin(), jobs.end(), [](const VmafJob& job) { return job.options.gpu_decode; });
    return RunEnvironment{tools.ffmpeg.path, format_version(tools.ffmpeg.version), tools.ffprobe.path,
                          gpu_decode ? DecodingCapabilities::remembered(tools.ffmpeg.path) : DecodingCapabilities{},
                          platform::logical_cores()};
}

}  // namespace vml
