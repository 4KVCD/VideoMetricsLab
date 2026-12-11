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

// A fake run's task (FakeRun): frames counted at about 120 a second to three
// fifths of the video, then held there, until the run is cancelled; paused
// while the run is. A failing one fails at once. Nothing is read or scored.
// It never returns: its job's real task is never run.
[[noreturn]] void fake_task(FakeRun fake, long long total, const ProgressCallback& on_progress,
                            const CancelToken& cancel) {
    if (fake == FakeRun::failing) {
        throw std::runtime_error("A fake failure (VML_DEV): nothing was scored.");
    }
    total = std::max(total, 1000LL);
    long long current = 0;
    // A step of 12 frames every tenth tick of 10 ms: a cancel is seen within
    // 10 ms.
    for (int tick = 0;; ++tick) {
        cancel.throw_if_cancelled();
        if (!cancel.paused() && tick % 10 == 0) {
            current = std::min(current + 12, total * 3 / 5);
            if (on_progress) {
                on_progress(current, total, 120.0);
            }
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
}

// The jobs of a fake run (FakeRun): without the saved scores a video's
// result is made from, a failed or cancelled fake video has no result, and
// so is never shown or saved again (a real run keeps and saves what was
// saved, with what it finished); and a video scored already, which has
// nothing planned, is given a task to fake rather than failing at once.
void fake_jobs(std::vector<RunJob>& jobs) {
    for (RunJob& run_job : jobs) {
        VmafJob& job = run_job.job;
        job.cached_result.reset();
        job.cached_metrics = MetricResultSet();
        if (job.tasks.empty()) {
            job.tasks.push_back(MetricTask{
                TaskKind::ffmpeg, job.metric_keys.empty() ? std::vector<std::string>{"psnr"} : job.metric_keys});
        }
        run_job.save.reset();  // nothing to save
    }
}

// Whether two paths name the same file, as the system compares names.
bool same_file(const std::filesystem::path& a, const std::filesystem::path& b) {
    const auto compared = [](const std::filesystem::path& path) {
        return platform::name_as_compared(platform::path_text(std::filesystem::path(path).make_preferred()));
    };
    return compared(a) == compared(b);
}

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

// A reference whose scores the run saves, and the saved scores' folder it
// saves them in.
struct SavedReference {
    std::filesystem::path file;
    std::filesystem::path folder;
    bool operator==(const SavedReference&) const = default;
};

// Makes the video fingerprint of each reference whose scores the run saves
// (fingerprint_ahead) as the run starts, where no saved comparison has it: a
// save records it (identity.json), so the first video's save would otherwise
// wait for the reference's five decodes, and every save queued after it too.
// A save asking for it meanwhile waits for this one. On a token of its own,
// not the run's: a cancelled run still saves what its videos finished, and
// those saves need it. Stops, ending the decodes under way, as it goes, once
// the saves are written.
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
// ends once its own saves are written, whatever else is queued. It knows which
// score files it wrote: scores that count no more are deleted from those alone.
class RunSaves {
public:
    RunSaves(WriteQueue& writes, const RunEventSink& on_event) : writes_(writes), on_event_(on_event) {}
    RunSaves(const RunSaves&) = delete;
    RunSaves& operator=(const RunSaves&) = delete;
    ~RunSaves() { end(); }

    // Saves `result`, job `job`'s, as `target` says, then tells ScoresSaved or
    // SaveFailed. The write shares the result: nothing is copied.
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

    // Saves `result` as `target` says, telling nothing: a failure is logged.
    void save_quietly(const SaveTarget& target, std::shared_ptr<const ComparisonResult> result) {
        write([target, result = std::move(result)] { store(target, *result, nullptr); },
              [label = target.label](const std::string& error) {
                  if (!error.empty()) {
                      logger.warning("Could not save the frame counts of " + label + ": " + error);
                  }
              });
    }

    // Deletes `scores`, job `job`'s, which count no more, from the files it saved them in.
    void take_back(std::size_t job, const MetricResultSet& scores) {
        write([this, job, scores] { files_[job].wrong.merge(withdraw_scores(scores, files_[job].written)); },
              [job](const std::string& error) {
                  if (!error.empty()) {
                      logger.warning("Could not delete withdrawn scores of video " + std::to_string(job + 1) + ": " +
                                     error);
                  }
              });
    }

    // Waits until every save asked for has been written and told, then tells (SaveFailed) of the withdrawn scores
    // whose files are still there: not before, as a later save of the metric made again replaces its file.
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
    // A job's score files: those the run wrote, and those of them that may still hold withdrawn scores.
    struct JobFiles {
        WrittenScores written;
        WrittenScores wrong;
    };

    static std::filesystem::path store(const SaveTarget& target, const ComparisonResult& result,
                                       WrittenScores* written) {
        return store_result(target.folder, result.source, target.test, target.recipe, result, target.label,
                            target.metrics, written);
    }
    // The same for job `job`, its files noted, also those written before a failure.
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

    // Waits until every save asked for has been written and told.
    void wait() {
        std::unique_lock lock(mutex_);
        written_.wait(lock, [this] { return pending_ == 0; });
    }

    // Queues `work`, then `told` with why it failed (empty: it did not). Every write goes through here: it is counted
    // (wait) until both have ended, or at once no more where it could not be queued.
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

    // A write has ended.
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
    std::map<std::size_t, JobFiles> files_;  // the write queue's, until wait() has returned
};

// What this PC has timed of whole passes, for the time left of a run. The file is read on the write queue: asking never
// waits for it, so a run's first moments may go without.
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

// One run of run_comparisons: the jobs' scheduler, their events turned into
// RunEvents, the saves, and the --video-timeout watch. `rates`: the bit rates
// sampled as it goes, or none.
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
            scheduler_.run();  // nothing read, not even ahead
            return;
        }
        if (!scheduler_.jobs().empty()) {
            run_the_jobs();
        }
        count_saved();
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
                on_event_(JobFailed{job, why, "", false, FailureCause::other});
            }
        }
    }

    // Waits for the run's saves (also done as it goes).
    void end_saves() { saving_.end(); }

private:
    struct SavesWritten {
        RunSaves& saves;
        ~SavesWritten() { saves.end(); }
    };

    void run_the_jobs() {
        // The first pass's process starts and loads its GPU drivers while the run looks ahead (the command line's
        // started earlier, as it read the videos: this one then does nothing).
        const ChildrenAhead children_ahead(cancel_, child_warm_up());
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

    // What the run's children started ahead warm up: what any of its jobs' passes uses.
    ChildWarmUp child_warm_up() const {
        ChildWarmUp warm_up;
        for (const VmafJob& job : scheduler_.jobs()) {
            add_child_warm_up(warm_up, gpu_checks_for(job.options, job.metric_keys, job.perceptual_backends));
        }
        return warm_up;
    }

    // The saved runs' frames, counted with the jobs' counter (each file read
    // once in the whole run), one after another; each counted told, and
    // saved again where it is saved. A pause holds it between videos.
    void count_saved() {
        if (saved_.empty()) {
            return;
        }
        if (cancel_.cancelled()) {
            tell_cancelled();  // nothing counted: no CountingSaved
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
                    // Counted, or refused (kept, so that it is not read again at every run); else its
                    // files could not be read: counted again next time.
                    if (counts.counted() || counts.counts_refused) {
                        changed.counts = counts;
                    }
                }
                // Scores of a part saved before their part's bitrate was read (KI-31).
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
                auto counted = std::make_shared<ComparisonResult>(result);  // the one copy the save needs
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

    // The bits per second of the test video's frames [first, end): its packets
    // as the Bitrate Viewer saved them where they are, else read with ffprobe
    // and saved (KI-31). A raw stream is always read, as the Bitrate Viewer
    // reads it. Read, with no packets of the part to rate it by: 0, saved as
    // such, so that the file isn't read again at each load (#365's review: a
    // film read whole over a share takes half a minute). A read that fails
    // (BitrateError: the file away, a share dropped) is tried again.
    std::optional<long long> part_rate(const VideoInfo& test, long long first, long long end,
                                       const CancelToken& cancel) const {
        const std::shared_ptr<const PartStart> start = part_start(test, cancel);
        if (start->saved) {
            return part_bit_rate(start->saved->data, first, end, test.fps).value_or(0);
        }
        // Only the part's packets, with a margin, after the first ones (where the first frame is): a run of ten
        // seconds of a film does not read the whole film.
        if (start->head) {
            const BitrateData& head = *start->head;
            const double base = first_frame_time(head);
            const std::string to =
                format_fixed(base + static_cast<double>(end) / test.fps + 2.0, 3);
            // A seek lands on a keyframe near its time, which may come after it: from further back until the
            // part's first frame is read, then from the start.
            for (double back = 2.0;; back *= 4) {
                const double from = base + static_cast<double>(first) / test.fps - back;
                const BitrateData part = analyze_video_bitrate(environment_.ffprobe, test, cancel, {},
                                                               (from > 0 ? format_fixed(from, 3) : "") + "%" + to);
                const bool reached = std::ranges::any_of(part.times, [&](double time) {
                    return std::llround((time - base) * test.fps) <= first;
                });
                if (reached || from <= 0) {
                    // A frame at each frame's time: the part's frames are those its times say. Else frames were
                    // dropped or added there (a variable frame rate): only the whole stream numbers its frames as
                    // scoring does (#365's review: a part where 24 fps ran at 19.2 was rated 25 % high).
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

    // What part_rate starts from: the test video's packets as the Bitrate Viewer saved them where they are; else,
    // where it reads only the part's packets, the video's head, its first packets, by which it places the part's
    // frames (where the first is). A raw stream, timed by counting its packets, and AV2, read by the app, are read
    // whole: neither.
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

    // The test video's PartStart, read as its job started (read_part_start_ahead) where it was and the file has not
    // changed since, else now.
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

    // Starts reading job `job`'s PartStart as the job starts, beside its scoring, so that its part's rate after it
    // waits for the part's own read alone: for a job with a range (a run of the whole videos scores no part) whose
    // part's rate is not saved already. Once a file: the run's other jobs of the same test video share it. What
    // fails is not kept: part_rate reads it again, and meets the failure itself.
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
                } catch (const std::exception&) {  // Cancelled too
                    return nullptr;
                }
            }).share()};
    }

    // Starts proving job `job`'s range seeks as it starts, beside its black-bar detection (prove_range_seeks_ahead),
    // for the passes that decode its videos on the GPU and so read them from a seek (a job with a metric on the GPU,
    // GPU decoding on): their metrics' frames with and without VMAF's look around, and CVVDP's. A run of FFmpeg's
    // or the CPU's decoding alone proves them in its pass, where they may need another proof (FFmpeg's graph reads
    // the file through). Nothing for a job whose scores are all saved.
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
        if (std::find(keys.begin(), keys.end(), "cvvdp") != keys.end()) {  // CVVDP's pass reads further back
            ranges.push_back(vship_ranges(options, source, starting.distorted_info,
                                          perceptual_step("cvvdp", options.n_subsample), {"cvvdp"})
                                 .pass);
        }
        prove_range_seeks_ahead(source, starting.distorted_info, ranges, environment_.ffmpeg, environment_.ffprobe,
                                cancel_);
    }

    // The counts files state, always (they cost nothing); whole files read
    // only when asked. Each file once: every test video's pairing asks for
    // the reference's, and a saved run's may be a job's. A fake run reads no
    // file.
    FrameCounter frame_counter() const {
        if (fake_ != FakeRun::none) {
            return {};
        }
        return counting_each_file_once(container_frame_counter(environment_.ffprobe, cancel_, read_whole_files_));
    }

    // Each job's save, and its job made ready to be faked where the run is.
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

    // The references of the jobs whose scores are saved, each once.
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
    // ScoresSaved comes after them. The event and the save share one copy,
    // with the bit rates sampled since the run started.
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
                // This PC's speed of each metric, for Saved Results' estimates and the time left of the videos that
                // follow (speed_history.h): written off the run's threads, after the saves queued before it.
                // Made on this PC's CPU and GPU as they are now (its last GPU probe's).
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

    // Each job on its own token (JobScheduler), given here as `token`.
    TaskRunner task_runner() const {
        return [this](const VmafJob& job, const VmafOptions& options, const ProgressCallback& on_progress,
                      const StatusCallback& on_status, const CancelToken& token) {
            if (fake_ != FakeRun::none) {
                fake_task(fake_, job.distorted_info.nb_frames, on_progress, token);  // never returns
            }
            return run_job_task(environment_, job, options, on_progress, on_status, token);
        };
    }
    PerceptualRunner perceptual_runner() const {
        return [this](const VmafJob& job, const std::vector<std::string>& keys, bool together,
                      const PerceptualHooks& hooks, const CancelToken& token) {
            if (fake_ != FakeRun::none) {
                fake_task(fake_, job.distorted_info.nb_frames, hooks.on_progress, token);  // never returns
            }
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
    const SampledRates* const rates_;
    const FakeRun fake_;
    const RunEnvironment environment_;
    const bool read_whole_files_;
    const std::filesystem::path bitrate_folder_;  // the saved bitrate's (empty: none read or saved)
    const bool read_saved_bitrate_;
    const std::optional<double> video_timeout_;
    const FrameCounter count_frames_;                     // before the scheduler, whose events take it
    const std::vector<SavedRun> saved_;                   // the request's
    const std::vector<std::optional<SaveTarget>> saves_;  // each job's
    WriteQueue& writes_;  // the process's (Session::writes)
    const std::shared_ptr<PassSpeeds> speeds_ = std::make_shared<PassSpeeds>();  // before the scheduler
    RunSaves saving_;  // before the scheduler: its saves are waited for after the scheduler has gone
    // Guards what follows.
    std::mutex mutex_;
    std::condition_variable woken_;
    std::vector<bool> ended_;      // each job: its result or failure told
    std::vector<bool> timed_out_;  // each job: stopped by --video-timeout
    Deadlines deadlines_;
    bool stopping_ = false;
    std::atomic<bool> cancel_told_ = false;
    // The GPU passes' (gpu_run_capacity), from the kept answer of the run's GPU checks: a run that asked none (the
    // unit tests) never lists the GPUs.
    const int gpu_capacity_;
    // Each test video's PartStart read ahead (read_part_start_ahead), with the file as it was then (file_identity).
    // Before the scheduler, whose jobs read them; their end waits for the reads still under way, which use only what
    // is above.
    struct PartStartAhead {
        std::string identity;
        std::shared_future<std::shared_ptr<const PartStart>> start;
    };
    mutable std::mutex starts_mutex_;
    std::map<std::filesystem::path, PartStartAhead> starts_ahead_;
    JobScheduler scheduler_;  // after what its events use
    std::thread watch_;       // last: started once the rest is made
};

// run_comparisons, with the bit rates sampled as it goes (`rates`, or none).
void run_jobs(Session& session, RunRequest request, const RunEventSink& on_event, const CancelToken& cancel,
              const SampledRates* rates) {
    Comparisons run(session, request, on_event, cancel, rates);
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
                          platform::logical_cores()};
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
    // Not told as a blocking call: the end of its owner, on purpose.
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
    // A background boundary: whatever goes wrong before the run starts fails
    // its videos, with why, rather than ending the program.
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
        // Nothing of the run began: every video ends with why.
        for (std::size_t job = 0; job < job_count; ++job) {
            tell_safely(on_event_, JobFailed{job, error.what(), "", false, FailureCause::other});
        }
    }
    on_end_();
}

}  // namespace vml
