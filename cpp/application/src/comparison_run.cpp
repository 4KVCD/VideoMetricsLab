#include "vml/comparison_run.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <exception>
#include <functional>
#include <future>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <utility>

#include "vml/analysis_request.h"
#include "vml/app_log.h"
#include "vml/bd_rate_report.h"
#include "vml/bitrate_store.h"
#include "vml/deadlines.h"
#include "vml/ffmpeg_run.h"
#include "vml/file_fingerprint.h"
#include "vml/frame_pairing.h"
#include "vml/gpu_frames.h"
#include "vml/hardware_decoding.h"
#include "vml/isolated.h"
#include "vml/metric_cache.h"
#include "vml/metrics.h"
#include "vml/number_format.h"
#include "vml/perceptual.h"
#include "vml/platform/blocking_calls.h"
#include "vml/platform/system.h"
#include "vml/session.h"
#include "vml/speed_history.h"
#include "vml/vship_run.h"

namespace vml {

namespace {

using namespace run_events;

const app_log::Logger logger("vml.job_runner");

// Simulates a comparison task for FakeRun: counts frames at ~120 fps up to 60%
// of the video, then holds there until cancelled (pausing while the run is
// paused). A failing fake run throws immediately. Nothing is decoded or scored,
// and the function never returns so the real task never executes.
[[noreturn]] void fake_task(FakeRun fake, long long total, const ProgressCallback& on_progress,
                            const CancelToken& cancel) {
    if (fake == FakeRun::failing) {
        throw std::runtime_error("A fake failure (VML_DEV): nothing was scored.");
    }
    total = std::max(total, 1000LL);
    long long current = 0;
    // Advance by 12 frames every 100 ms (10 ticks of 10 ms) so cancellation is
    // noticed within 10 ms.
    for (int tick = 0;; ++tick) {
        cancel.throw_if_cancelled();
        if (!cancel.paused() && tick % 10 == 0) {
            current = std::min(current + 12, total * 3 / 5);
            if (on_progress) {
                on_progress(current, total);
            }
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
}

// Prepares jobs for a FakeRun: clears cached results so a cancelled or failed
// fake job produces no result and is never displayed or saved, and adds a dummy
// task to already-cached jobs so they run the fake loop instead of finishing
// immediately.
void fake_jobs(std::vector<RunJob>& jobs) {
    for (RunJob& run_job : jobs) {
        VmafJob& job = run_job.job;
        job.cached_result.reset();
        job.cached_metrics = MetricResultSet();
        if (job.tasks.empty()) {
            job.tasks.push_back(MetricTask{
                TaskKind::ffmpeg, job.metric_keys.empty() ? std::vector<std::string>{"psnr"} : job.metric_keys});
        }
        run_job.save.reset();  // Nothing to save in a fake run.
    }
}

// Returns whether two paths refer to the same file using platform-native name comparison.
bool same_file(const std::filesystem::path& a, const std::filesystem::path& b) {
    const auto compared = [](const std::filesystem::path& path) {
        return platform::name_as_compared(platform::path_text(std::filesystem::path(path).make_preferred()));
    };
    return compared(a) == compared(b);
}

// Pre-detects black bars on a background thread in job order while earlier jobs
// are running, avoiding a 1+ minute FFmpeg scan stall when each job starts.
// If a job reaches crop detection while its scan is still running, job_crops()
// waits for and reuses this result, guaranteeing identical crops and scores.
// Failures are ignored here so the job itself retries and reports the error.
// Uses a child token of `run` so it pauses and cancels with the run, and cancels
// any in-flight detection on destruction.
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
                  } catch (const std::exception&) {  // Includes Cancelled.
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
    CancelToken stop_;  // Declared before thread_, which uses it.
    std::thread thread_;
};

// Reference video path and target folder for saving its comparison scores.
struct SavedReference {
    std::filesystem::path file;
    std::filesystem::path folder;
    bool operator==(const SavedReference&) const = default;
};

// Precomputes video fingerprints (fingerprint_ahead) for saved reference videos
// on a background thread when the run starts. Saving scores writes identity.json,
// which would otherwise block the first save (and all queued saves behind it) on
// five reference decodes. A save that needs a fingerprint in progress waits for
// this thread. Uses its own CancelToken (not the run's) because a cancelled run
// still saves completed videos; destruction stops any remaining decodes once all
// saves have finished.
class FingerprintsAhead {
public:
    explicit FingerprintsAhead(std::vector<SavedReference> references)
        : thread_([this, references = std::move(references)] {
              for (const SavedReference& reference : references) {
                  if (stop_.cancelled()) {
                      return;
                  }
                  try {
                      fingerprint_ahead(reference.file, reference.folder, stop_);
                  } catch (const std::exception&) {  // Leave errors for the save path to handle.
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
    CancelToken stop_;  // Declared before thread_, which uses it.
    std::thread thread_;
};

// Delivers `event` to `on_event` without letting exceptions escape (used on the
// write-queue thread).
void tell_safely(const RunEventSink& on_event, RunEvent event) {
    try {
        on_event(std::move(event));
    } catch (const std::exception& error) {
        logger.error(std::string("A run's event was not taken: ") + error.what());
    }
}

// Serializes a run's score saves on Session's WriteQueue so subsequent tasks do
// not block on disk writes (and so multi-display CVVDP runs safely share one
// context.json). Tracks pending writes so the run waits for its own saves before
// returning, and tracks which files this run wrote so withdrawn scores are only
// deleted from files it created.
class RunSaves {
public:
    RunSaves(WriteQueue& writes, const RunEventSink& on_event) : writes_(writes), on_event_(on_event) {}
    RunSaves(const RunSaves&) = delete;
    RunSaves& operator=(const RunSaves&) = delete;
    ~RunSaves() { end(); }

    // Queues a save of `result` for `job` to `target`, then emits ScoresSaved
    // or SaveFailed. Shares the immutable result pointer without copying.
    void save(std::size_t job, const SaveTarget& target, std::shared_ptr<const ComparisonResult> result) {
        auto folder = std::make_shared<std::filesystem::path>();
        write([this, job, target, result = std::move(result), folder] { *folder = store(job, target, *result); },
              [this, job, folder](const std::string& error) {
                  if (error.empty()) {
                      tell_safely(on_event_, ScoresSaved{job, *folder});
                  } else {
                      tell_safely(on_event_, SaveFailed{job, error});
                  }
              });
    }

    // Queues a silent save of `result` to `target` without emitting events; logs warnings on failure.
    void save_quietly(const SaveTarget& target, std::shared_ptr<const ComparisonResult> result) {
        write([target, result = std::move(result)] { store(target, *result, nullptr); },
              [label = target.label](const std::string& error) {
                  if (!error.empty()) {
                      logger.warning("Could not save the frame counts of " + label + ": " + error);
                  }
              });
    }

    // Deletes invalidated `scores` for `job` from the files this run wrote.
    void take_back(std::size_t job, const MetricResultSet& scores) {
        write([this, job, scores] { files_[job].wrong.merge(withdraw_scores(scores, files_[job].written)); },
              [job](const std::string& error) {
                  if (!error.empty()) {
                      logger.warning("Could not delete withdrawn scores of video " + std::to_string(job + 1) + ": " +
                                     error);
                  }
              });
    }

    // Waits for all queued writes and callbacks to finish, then reports SaveFailed
    // for any withdrawn score files that could not be deleted (checked only at the
    // end because a later recalculation of the same metric overwrites the file).
    void end() {
        wait();
        for (const auto& [job, files] : std::exchange(files_, {})) {
            std::vector<std::string> metrics;
            for (const auto& [file, key] : files.wrong) {
                metrics.push_back(key);
            }
            if (!metrics.empty()) {
                const std::string why =
                    metric_labels(metrics, " and ") + ": another program may have the file open. Calculate it again";
                logger.warning("Video " + std::to_string(job + 1) + ": wrong scores are still saved: " + why);
                tell_safely(on_event_, SaveFailed{job, why, true});
            }
        }
    }

private:
    // Tracks score files written by this run for a job, plus any withdrawn files
    // that failed to delete and may still contain stale scores.
    struct JobFiles {
        WrittenScores written;
        WrittenScores wrong;
    };

    static std::filesystem::path store(const SaveTarget& target, const ComparisonResult& result,
                                       WrittenScores* written) {
        return store_result(target.folder, result.source, target.test, target.recipe, result, target.label,
                            target.metrics, written);
    }
    // Stores results for `job` and records every file written, including files
    // written before an exception is thrown partway through.
    std::filesystem::path store(std::size_t job, const SaveTarget& target, const ComparisonResult& result) {
        struct Noted {
            JobFiles& files;
            WrittenScores now{};
            ~Noted() {
                for (const auto& [file, key] : now) {
                    files.written.insert_or_assign(file, key);
                    files.wrong.erase(file);
                }
            }
        } noted{files_[job]};
        return store(target, result, &noted.now);
    }

    // Blocks until all submitted writes and their completion callbacks finish.
    void wait() {
        std::unique_lock lock(mutex_);
        written_.wait(lock, [this] { return pending_ == 0; });
    }

    // Submits `work` to the WriteQueue followed by `told(error)` (empty error on
    // success). Keeps `pending_` incremented until both finish, or decrements
    // immediately if submission throws.
    void write(std::function<void()> work, std::function<void(const std::string& error)> told) {
        {
            const std::lock_guard lock(mutex_);
            ++pending_;
        }
        try {
            writes_.submit(std::move(work), [this, told = std::move(told)](const std::string& error) {
                told(error);
                done();
            });
        } catch (...) {
            done();
            throw;
        }
    }

    // Marks one queued write complete and wakes waiters.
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
    std::map<std::size_t, JobFiles> files_;  // Accessed only on the write queue until wait() returns.
};

// Cached pass-speed history for ETA estimation. Loaded asynchronously on the
// WriteQueue so lookups never block (early frames may return std::nullopt until
// the initial load completes).
class PassSpeeds {
public:
    void read() {
        SpeedHistory history = load_speed_history(speed_history_file());
        MachineFacts machine = this_machine({}, {});
        const std::lock_guard lock(mutex_);
        history_ = std::move(history);
        machine_ = std::move(machine);
    }
    std::optional<double> of(const PassState& pass, long long pixels) const {
        const std::lock_guard lock(mutex_);
        return history_.pass_seconds_per_frame(pass, pixels, machine_);
    }

private:
    mutable std::mutex mutex_;
    SpeedHistory history_;
    MachineFacts machine_;
};

// Executes a single run_comparisons() call: owns the JobScheduler, converts
// scheduler callbacks into RunEvents, manages async saves, and enforces
// --video-timeout. `rates` holds bitrates sampled asynchronously (may be null).
class Comparisons {
public:
    Comparisons(Session& session, RunRequest& request, const RunEventSink& on_event, const CancelToken& cancel,
                const SampledRates* rates)
        : on_event_(on_event),
          cancel_(cancel),
          rates_(rates),
          fake_(request.fake),
          environment_(std::move(request.environment)),
          read_whole_files_(request.read_whole_files),
          bitrate_folder_(request.saved_bitrate_folder),
          read_saved_bitrate_(request.read_saved_bitrate),
          video_timeout_(request.video_timeout),
          count_frames_(frame_counter()),
          saved_(request.fake == FakeRun::none ? std::move(request.saved) : std::vector<SavedRun>()),
          saves_(saves_of(request.jobs, request.fake)),
          writes_(session.writes()),
          saving_(session.writes(), on_event),
          ended_(request.jobs.size(), false),
          timed_out_(request.jobs.size(), false),
          deadlines_(0.0, std::nullopt, request.video_timeout),
          gpu_capacity_(gpu_run_capacity(request.more_gpu_metrics_at_once, known_small_integrated_gpu())),
          scheduler_(jobs_of(request.jobs), events(), task_runner(), perceptual_runner(),
                     request.gpu_metrics_together && gpu_capacity_ != gpu_pass_alone, gpu_capacity_, cancel) {}
    Comparisons(const Comparisons&) = delete;
    Comparisons& operator=(const Comparisons&) = delete;
    ~Comparisons() { stop_watch(); }

    void run() {
        if (fake_ != FakeRun::none) {
            scheduler_.run();  // Skip all I/O and look-ahead in fake runs.
            return;
        }
        if (!scheduler_.jobs().empty()) {
            run_the_jobs();
        }
        count_saved();
    }

    // Emits RunCancelled at most once regardless of how cancellation is detected.
    void tell_cancelled() {
        if (!cancel_told_.exchange(true)) {
            on_event_(RunCancelled{});
        }
    }

    // Marks every job that has not yet ended as failed with `why`.
    void fail_the_rest(const std::string& why) {
        for (std::size_t job = 0; job < ended_.size(); ++job) {
            if (end(job)) {
                on_event_(JobFailed{job, why, "", false, FailureCause::other});
            }
        }
    }

    // Waits for all queued saves from this run to complete (also called by RunSaves::~RunSaves).
    void end_saves() { saving_.end(); }

private:
    struct SavesWritten {
        RunSaves& saves;
        ~SavesWritten() { saves.end(); }
    };

    void run_the_jobs() {
        // Pre-spawn and warm up the isolated worker process's GPU drivers while
        // look-ahead runs (no-op if the CLI already warmed it up during probing).
        const ChildrenAhead children_ahead(cancel_, child_warm_up());
        trust_gpu_decoding();  // Re-enable GPU decode in case a prior run disabled it under transient load.
        scheduler_.calculate_saved_scores_of_other_bars(environment_.ffmpeg);
        const FingerprintsAhead fingerprints_ahead(saved_references());
        const BlackBarsAhead bars_ahead(scheduler_.jobs(), environment_.ffmpeg, cancel_);
        // Flush saves before destroying FingerprintsAhead (including on throw),
        // because pending saves wait on in-flight reference fingerprints.
        const SavesWritten saves_written{saving_};
        start_watch();
        scheduler_.run();
        stop_watch();
    }

    // Computes the union of GPU/driver warm-up requirements across all jobs in this run.
    ChildWarmUp child_warm_up() const {
        ChildWarmUp warm_up;
        for (const VmafJob& job : scheduler_.jobs()) {
            add_child_warm_up(warm_up, gpu_checks_for(job.options, job.metric_keys, job.perceptual_backends));
            warm_up.video_toolbox = warm_up.video_toolbox || (platform::has_video_toolbox && job.options.gpu_decode);
        }
        return warm_up;
    }

    // Counts exact frame totals and missing range bitrates for jobs answered
    // from saved scores, reusing the run's deduplicated FrameCounter. Pauses
    // between videos and re-saves any updated metadata.
    void count_saved() {
        if (saved_.empty()) {
            return;
        }
        if (cancel_.cancelled()) {
            tell_cancelled();  // Nothing counted, so omit CountingSaved.
            return;
        }
        on_event_(CountingSaved{saved_.size()});
        logger.info(std::to_string(saved_.size()) + " videos answered by saved scores: counting their frames");
        for (std::size_t index = 0; index < saved_.size(); ++index) {
            while (cancel_.paused() && !cancel_.cancelled()) {
                std::this_thread::sleep_for(std::chrono::milliseconds(50));
            }
            if (cancel_.cancelled()) {
                tell_cancelled();
                return;
            }
            const SavedRun& saved = saved_[index];
            const ComparisonResult& result = *saved.result;
            SavedCounted changed{index, std::nullopt, std::nullopt};
            try {
                if (result.frames_short && result.frames_short->to_count()) {
                    const FramesShort counts =
                        count_frames_short(*result.frames_short, result.source_info, result.distorted_info,
                                           count_frames_, result.leads);
                    // Persist both completed counts and explicit refusals (so we do not
                    // re-scan on every run); leave transient read errors unpersisted to retry later.
                    if (counts.counted() || counts.counts_refused) {
                        changed.counts = counts;
                    }
                }
                // Backfill range bitrate for partial runs saved before range bitrate was recorded (KI-31).
                if (const std::optional<std::pair<long long, long long>> part = scored_test_frames(result);
                    part && !result.scored_bit_rate) {
                    try {
                        changed.scored_bit_rate = part_rate(result.distorted_info, part->first, part->second, cancel_);
                    } catch (const BitrateError& error) {
                        logger.warning(std::string("The bitrate of a saved run's part could not be read: ") +
                                       error.what());
                    }
                }
            } catch (const Cancelled&) {
                tell_cancelled();
                return;
            }
            if (!changed.counts && !changed.scored_bit_rate) {
                continue;
            }
            on_event_(changed);
            if (saved.save) {
                auto counted = std::make_shared<ComparisonResult>(result);  // Single copy for the async save.
                if (changed.counts) {
                    counted->frames_short = changed.counts;
                }
                if (changed.scored_bit_rate) {
                    counted->scored_bit_rate = changed.scored_bit_rate;
                }
                saving_.save_quietly(*saved.save, std::move(counted));
            }
        }
    }

    // Computes the average bitrate (bps) of test video frames [first, end).
    // Uses saved Bitrate Viewer packet data if available; otherwise reads only
    // the needed interval via ffprobe (falling back to a full scan for VFR,
    // raw streams, or AV2) (KI-31). Returns 0 when the read succeeds with no
    // packets in the range so the result is cached and we do not re-scan on
    // every load (review #365). Throws BitrateError on I/O failure so it can be retried.
    std::optional<long long> part_rate(const VideoInfo& test, long long first, long long end,
                                       const CancelToken& cancel) const {
        const std::shared_ptr<const PartStart> start = part_start(test, cancel);
        if (start->saved) {
            return part_bit_rate(start->saved->data, first, end, test.fps).value_or(0);
        }
        // Read only packets covering [first, end) with a margin, using the head
        // packets to anchor frame 0, so a short range scan avoids reading the whole file.
        if (start->head) {
            const BitrateData& head = *start->head;
            const double base = first_frame_time(head);
            const std::string to =
                format_fixed(base + static_cast<double>(end) / test.fps + 2.0, 3);
            // ffprobe's interval seek lands on a nearby keyframe that may be past
            // `first`; back off exponentially until `first` is included (or start of file).
            for (double back = 2.0;; back *= 4) {
                const double from = base + static_cast<double>(first) / test.fps - back;
                const BitrateData part = analyze_video_bitrate(environment_.ffprobe, test, cancel, {},
                                                               (from > 0 ? format_fixed(from, 3) : "") + "%" + to);
                const bool reached = std::ranges::any_of(part.times, [&](double time) {
                    return std::llround((time - base) * test.fps) <= first;
                });
                if (reached || from <= 0) {
                    // Use the interval result only if frame timestamps match CFR 1:1.
                    // For VFR (dropped/extra frames), fall back to a full scan so frame
                    // numbering matches scoring (review #365: a 19.2 fps section in a
                    // 24 fps file was otherwise overestimated by 25%).
                    if (frames_at_times(part, first, end, test.fps, base) == end - first) {
                        return part_bit_rate(part, first, end, test.fps, base).value_or(0);
                    }
                    break;
                }
            }
        }
        const BitrateData data = analyze_video_bitrate(environment_.ffprobe, test, cancel);
        return part_bit_rate(data, first, end, test.fps).value_or(0);
    }

    // Starting data for part_rate(): either saved Bitrate Viewer packet data, or
    // the file's first 32 packets (`head`) to establish frame 0's timestamp for
    // interval reads. Both are empty for raw streams and AV2 (which are scanned whole).
    struct PartStart {
        std::optional<SavedBitrate> saved;
        std::optional<BitrateData> head;
    };

    PartStart read_part_start(const VideoInfo& test, const CancelToken& cancel) const {
        PartStart start;
        if (!bitrate_folder_.empty() && read_saved_bitrate_ && !test.is_raw_stream()) {
            if (const std::optional<std::string> content = sampled_file_hash(test.path); content && !content->empty()) {
                start.saved = load_saved_bitrate(bitrate_folder_, *content, test.path, {file_identity(test.path)});
            }
        }
        if (!start.saved && test.fps > 0 && !test.is_raw_stream() && test.codec_name != "av2") {
            start.head = analyze_video_bitrate(environment_.ffprobe, test, cancel, {}, "%+#32");
        }
        return start;
    }

    // Returns the pre-fetched PartStart for `test` if its file identity still
    // matches, otherwise reads it synchronously.
    std::shared_ptr<const PartStart> part_start(const VideoInfo& test, const CancelToken& cancel) const {
        std::shared_future<std::shared_ptr<const PartStart>> ahead;
        {
            const std::lock_guard lock(starts_mutex_);
            if (const auto found = starts_ahead_.find(test.path);
                found != starts_ahead_.end() && found->second.identity == file_identity(test.path)) {
                ahead = found->second.start;
            }
        }
        if (ahead.valid()) {
            if (std::shared_ptr<const PartStart> read = ahead.get()) {
                return read;
            }
        }
        return std::make_shared<const PartStart>(read_part_start(test, cancel));
    }

    // Prefetches PartStart asynchronously when a ranged job starts (if its range
    // bitrate is not already cached) so part_rate() only waits on the interval
    // read. Deduplicated per file identity across jobs; errors return nullptr so
    // part_rate() retries and reports them directly.
    void read_part_start_ahead(std::size_t job) {
        const VmafJob& starting = scheduler_.jobs()[job];
        if (fake_ != FakeRun::none || (starting.options.range_start == 0 && starting.options.range_end == 0) ||
            (starting.cached_result && starting.cached_result->scored_bit_rate)) {
            return;
        }
        const VideoInfo& test = starting.distorted_info;
        std::string identity = file_identity(test.path);
        const std::lock_guard lock(starts_mutex_);
        if (const auto found = starts_ahead_.find(test.path);
            found != starts_ahead_.end() && found->second.identity == identity) {
            return;
        }
        starts_ahead_[test.path] = {
            std::move(identity),
            std::async(std::launch::async, [this, test]() -> std::shared_ptr<const PartStart> {
                try {
                    return std::make_shared<const PartStart>(read_part_start(test, cancel_));
                } catch (const std::exception&) {  // Includes Cancelled.
                    return nullptr;
                }
            }).share()};
    }

    // Prefetches range-seek verification alongside black-bar detection for jobs
    // that will GPU-decode a subrange (covers ranges with and without VMAF's
    // temporal margin, plus CVVDP's longer lookback). Skipped for CPU/FFmpeg-only
    // jobs (which verify in-pass if needed) and fully cached jobs.
    void prove_range_seeks_ahead_for(std::size_t job) const {
        const VmafJob& starting = scheduler_.jobs()[job];
        const VmafOptions& options = starting.options;
        if (fake_ != FakeRun::none || starting.tasks.empty() || !options.gpu_decode || options.resample_test ||
            !gpu_checks_for(options, starting.metric_keys, starting.perceptual_backends).gpu_kind) {
            return;
        }
        const VideoInfo& source = starting.source_info;
        std::vector<FrameRange> ranges{run_range(options, source, true), run_range(options, source, false)};
        const std::vector<std::string>& keys = starting.metric_keys;
        if (std::find(keys.begin(), keys.end(), "cvvdp") != keys.end()) {  // CVVDP reads further back.
            ranges.push_back(vship_ranges(options, source, starting.distorted_info,
                                          perceptual_step("cvvdp", options.n_subsample), {"cvvdp"})
                                 .pass);
        }
        prove_range_seeks_ahead(source, starting.distorted_info, ranges, environment_.ffmpeg, environment_.ffprobe,
                                cancel_);
    }

    // Builds a deduplicated FrameCounter for this run (reads container headers
    // always, full packet scans only if `read_whole_files_` is set). Returns an
    // empty counter for fake runs.
    FrameCounter frame_counter() const {
        if (fake_ != FakeRun::none) {
            return {};
        }
        return counting_each_file_once(container_frame_counter(environment_.ffprobe, cancel_, read_whole_files_));
    }

    // Extracts each job's SaveTarget, first rewriting jobs for FakeRun if active.
    static std::vector<std::optional<SaveTarget>> saves_of(std::vector<RunJob>& jobs, FakeRun faked) {
        if (faked != FakeRun::none) {
            fake_jobs(jobs);
        }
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

    // Returns deduplicated (reference file, save folder) pairs for jobs that save scores.
    std::vector<SavedReference> saved_references() const {
        std::vector<SavedReference> references;
        const std::vector<VmafJob>& jobs = scheduler_.jobs();
        for (std::size_t job = 0; job < jobs.size(); ++job) {
            if (!saves_[job]) {
                continue;
            }
            SavedReference reference{jobs[job].source_info.path, saves_[job]->folder};
            if (std::ranges::count(references, reference) == 0) {
                references.push_back(std::move(reference));
            }
        }
        return references;
    }

    // Marks `job` as ended; returns false if it had already ended.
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

    // Active run time excluding pauses, used for --video-timeout deadlines.
    double running_seconds() const { return cancel_.now() - cancel_.paused_seconds(); }

    // Applies any sampled bitrates to `result`, emits JobScores, and queues the
    // save (if enabled) using the same shared result pointer. Emitting first
    // guarantees ScoresSaved arrives after JobScores.
    void tell_scores(std::size_t job, JobScores::Kind kind, const ComparisonResult& result,
                     const std::string& message = {}, const std::string& stderr_tail = {},
                     const MetricFailures& failures = {}) {
        ComparisonResult copy = result;
        if (rates_ != nullptr) {
            rates_->apply(copy);
        }
        auto shared = std::make_shared<const ComparisonResult>(std::move(copy));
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
            read_part_start_ahead(job);
            prove_range_seeks_ahead_for(job);
            on_event_(JobStarted{job});
        };
        events.video_state = [this](std::size_t job, const VideoState& state) { on_event_(VideoChanged{job, state}); };
        events.result_updated = [this](std::size_t job, const ComparisonResult& result) {
            tell_scores(job, JobScores::Kind::so_far, result);
        };
        events.scores_withdrawn = [this](std::size_t job, const MetricResultSet& scores) {
            on_event_(ScoresWithdrawn{job, scores.keys()});
            if (saves_[job]) {
                saving_.take_back(job, scores);
            }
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
        events.job_failed = [this](std::size_t job, const std::string& message, const std::string& stderr_tail,
                                   FailureCause cause) {
            end(job);
            on_event_(JobFailed{job, message, stderr_tail, timed_out(job), cause});
        };
        events.job_facts = [this](std::size_t job, const RunFacts& facts) {
            auto shared = std::make_shared<const RunFacts>(facts);
            if (fake_ == FakeRun::none) {
                // Record per-metric speeds for Saved Results estimates and future
                // ETAs (speed_history.h) on the WriteQueue, using the current
                // CPU and last-probed GPU metadata.
                writes_.submit([shared, speeds = speeds_] {
                    record_run_speeds(*shared, this_machine({}, {}), speed_history_file());
                    speeds->read();
                });
            }
            on_event_(JobFacts{job, std::move(shared)});
        };
        events.cancelled = [this] { tell_cancelled(); };
        events.count_frames = count_frames_;
        if (fake_ == FakeRun::none) {
            writes_.submit([speeds = speeds_] { speeds->read(); });
            events.recorded_speed = [speeds = speeds_](const PassState& pass, long long pixels) {
                return speeds->of(pass, pixels);
            };
        }
        if (fake_ == FakeRun::none) {
            events.part_bit_rate = [this](const VideoInfo& test, long long first, long long end,
                                          const CancelToken& cancel) { return part_rate(test, first, end, cancel); };
        }
        return events;
    }

    // Runs a job task using the per-job CancelToken supplied by JobScheduler.
    TaskRunner task_runner() const {
        return [this](const VmafJob& job, const VmafOptions& options, const ProgressCallback& on_progress,
                      const StatusCallback& on_status, const CancelToken& token) {
            if (fake_ != FakeRun::none) {
                fake_task(fake_, job.distorted_info.nb_frames, on_progress, token);  // Never returns.
            }
            return run_job_task(environment_, job, options, on_progress, on_status, token);
        };
    }
    PerceptualRunner perceptual_runner() const {
        return [this](const VmafJob& job, const std::vector<std::string>& keys, bool together,
                      const PerceptualHooks& hooks, const CancelToken& token) {
            if (fake_ != FakeRun::none) {
                fake_task(fake_, job.distorted_info.nb_frames, hooks.on_progress, token);  // Never returns.
            }
            const PerceptualRequest request{environment_, job.source_info,         job.distorted_info,
                                            job.options,  job.perceptual_backends, job.cvvdp};
            return run_perceptual_task(request, keys, together, hooks, token);
        };
    }

    // Watchdog for --video-timeout: polls every 100 ms, marks expired jobs as
    // timed_out_, emits JobTimedOut, and cancels each expired job individually
    // so subsequent events carry timed_out = true. Not started when unset.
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
                continue;  // A cancelled run stops all jobs anyway.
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
    const SampledRates* const rates_;
    const FakeRun fake_;
    const RunEnvironment environment_;
    const bool read_whole_files_;
    const std::filesystem::path bitrate_folder_;  // Saved bitrate folder (empty to disable reading/saving).
    const bool read_saved_bitrate_;
    const std::optional<double> video_timeout_;
    const FrameCounter count_frames_;                     // Declared before scheduler_, whose events capture it.
    const std::vector<SavedRun> saved_;                   // Fully cached runs from the request.
    const std::vector<std::optional<SaveTarget>> saves_;  // Per-job save targets.
    WriteQueue& writes_;                                  // Process-wide queue (Session::writes).
    const std::shared_ptr<PassSpeeds> speeds_ = std::make_shared<PassSpeeds>();  // Declared before scheduler_.
    RunSaves saving_;  // Declared before scheduler_ so saves flush after scheduler_ is destroyed.
    // Guards the deadline/timeout state below.
    std::mutex mutex_;
    std::condition_variable woken_;
    std::vector<bool> ended_;      // Per job: true once a final result or failure event was emitted.
    std::vector<bool> timed_out_;  // Per job: true if cancelled by --video-timeout.
    Deadlines deadlines_;
    bool stopping_ = false;
    std::atomic<bool> cancel_told_ = false;
    // Concurrent GPU pass limit derived from cached GPU probe results (skips GPU enumeration if never probed, e.g. in unit tests).
    const int gpu_capacity_;
    // Prefetched PartStart futures keyed by test video path, paired with file identity.
    // Declared before scheduler_ so in-flight async reads finish cleanly before members above are destroyed.
    struct PartStartAhead {
        std::string identity;
        std::shared_future<std::shared_ptr<const PartStart>> start;
    };
    mutable std::mutex starts_mutex_;
    std::map<std::filesystem::path, PartStartAhead> starts_ahead_;
    JobScheduler scheduler_;  // Declared after all members used by its event callbacks.
    std::thread watch_;       // Declared last so it starts only after all other members are initialized.
};

// Executes run_comparisons() with optional live bitrate estimates (`rates`).
void run_jobs(Session& session, RunRequest request, const RunEventSink& on_event, const CancelToken& cancel,
              const SampledRates* rates) {
    Comparisons run(session, request, on_event, cancel, rates);
    // Background thread boundary: convert uncaught exceptions into JobFailed
    // events for unfinished jobs instead of terminating the process.
    try {
        run.run();
    } catch (const Cancelled&) {
        run.tell_cancelled();  // Unfinished jobs are cancelled with the run, not failed.
    } catch (const std::exception& error) {
        logger.error(std::string("The run failed: ") + error.what());
        run.fail_the_rest(error.what());
    }
    run.end_saves();
}

}  // namespace

void run_comparisons(Session& session, RunRequest request, const RunEventSink& on_event, const CancelToken& cancel) {
    run_jobs(session, std::move(request), on_event, cancel, nullptr);
}

RunEnvironment run_environment(const ToolsStatus& tools, const std::vector<RunJob>& jobs) {
    const bool gpu_decode =
        std::any_of(jobs.begin(), jobs.end(), [](const RunJob& job) { return job.job.options.gpu_decode; });
    return RunEnvironment{tools.ffmpeg.path,
                          format_version(tools.ffmpeg.version),
                          tools.ffmpeg.build,
                          tools.ffprobe.path,
                          gpu_decode ? DecodingCapabilities::remembered(tools.ffmpeg.path) : DecodingCapabilities{},
                          platform::logical_cores(),
                          platform::physical_cores()};
}

void SampledRates::add(const VideoInfo& estimate) {
    const std::lock_guard lock(mutex_);
    const auto same = std::ranges::find_if(
        estimates_, [&estimate](const VideoInfo& earlier) { return same_file(earlier.path, estimate.path); });
    if (same == estimates_.end()) {
        estimates_.push_back(estimate);
    } else {
        *same = estimate;
    }
}

void SampledRates::apply(ComparisonResult& result) const {
    const std::lock_guard lock(mutex_);
    for (const VideoInfo& estimate : estimates_) {
        for (VideoInfo* info : {&result.source_info, &result.distorted_info}) {
            if (same_file(info->path, estimate.path)) {
                info->take_bit_rate(estimate);
            }
        }
    }
}

ComparisonRun::ComparisonRun(Session& session, const Settings& settings, RunRequest request, RunEventSink on_event,
                             std::function<void()> on_end)
    : on_event_(std::move(on_event)),
      on_end_(std::move(on_end)),
      thread_([this, &session, settings, request = std::move(request)]() mutable {
          run(session, settings, std::move(request));
      }) {}

ComparisonRun::~ComparisonRun() {
    // Intentionally not flagged as a blocking call: called only when the owner is shutting down.
    if (thread_.joinable()) {
        thread_.join();
    }
}

void ComparisonRun::cancel() {
    logger.info("Run: cancel requested");
    cancel_.cancel();
}

void ComparisonRun::pause() {
    logger.info("Run: paused");
    cancel_.pause();
}

void ComparisonRun::resume() {
    logger.info("Run: resumed");
    cancel_.resume();
}

void ComparisonRun::rate_sampled(const VideoInfo& estimate) { rates_.add(estimate); }

void ComparisonRun::wait() {
    platform::blocking_call("run's end");
    if (thread_.joinable()) {
        thread_.join();
    }
}

void ComparisonRun::run(Session& session, const Settings& settings, RunRequest request) {
    // Background thread boundary: convert pre-run setup errors into JobFailed
    // events for all jobs instead of terminating the process.
    const std::size_t job_count = request.jobs.size();
    try {
        if (request.fake == FakeRun::none) {
            const ToolsStatus tools = check_tools(settings);
            if (!tools.ok()) {
                std::string why = "FFmpeg cannot be used:";
                for (const std::string& problem : tools.problems()) {
                    why += " " + problem;
                }
                throw std::runtime_error(why);
            }
            request.environment = run_environment(tools, request.jobs);
            environment_ = request.environment;
        }
        run_jobs(session, std::move(request), on_event_, cancel_, &rates_);
    } catch (const std::exception& error) {
        // Nothing started, so fail every job with the setup error.
        for (std::size_t job = 0; job < job_count; ++job) {
            tell_safely(on_event_, JobFailed{job, error.what(), "", false, FailureCause::other});
        }
    }
    on_end_();
}

}  // namespace vml
