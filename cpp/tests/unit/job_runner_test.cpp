// Running a list of videos' metrics (job_runner.h), with a stand-in for
// run_vmaf: a video's tasks run at once and make one result, a task that
// fails leaves the video's other metrics, a cancelled run keeps what had
// finished, videos take the CPU's lane and the GPU's one task at a time, and saved
// scores are kept instead of calculated again.
#include "../device_groups.h"
#include "vml/job_runner.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <future>
#include <map>
#include <mutex>
#include <numeric>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "job_standby.h"
#include "run_fixtures.h"
#include "test_data.h"
#include "test_scopes.h"
#include "vml/append.h"
#include "vml/decoding_trust.h"
#include "vml/device.h"
#include "vml/ffmpeg_run.h"
#include "vml/film_grain_detect.h"
#include "vml/film_grain_scoring.h"
#include "vml/gpu_cpu_metrics.h"
#include "vml/gpu_decoders.h"
#include "vml/isolated.h"
#include "vml/libvmaf_cpu.h"
#include "vml/metric_places.h"
#include "vml/metrics.h"
#include "vml/direct_metrics.h"
#include "vml/platform/this_process.h"
#include "vml/run_errors.h"
#include "vml/run_record.h"

namespace vml {

using test::job_of;
using test::output_with;
using test::result_with;

namespace {

// plan_tasks over the inputs a test sets, the decode not shared and no GPU check answered. Every field of
// PlanInputs is named: clang (-Wmissing-field-initializers) rejects a brace list that leaves fields out.
std::vector<MetricTask> plan_tasks_of(const VideoInfo& source, const VideoInfo& test, const VmafOptions& options,
                                      const std::vector<std::string>& metric_keys,
                                      const MetricBackends& metric_backends, const MetricResultSet& saved) {
    return plan_tasks({.source = source,
                       .test = test,
                       .options = options,
                       .metric_keys = metric_keys,
                       .metric_backends = metric_backends,
                       .saved = saved,
                       .share_decode = false,
                       .gpu = {}});
}

// A 1080p video.
VideoInfo full_hd(const std::string& path, const std::string& pix_fmt = "yuv420p") {
    VideoInfo info = test::video(1920, 1080, path);
    info.pix_fmt = pix_fmt;
    return info;
}

// A video's PSNR and XPSNR on the CPU, and its VMAF on the GPU.
VmafJob cpu_and_gpu(int subsample = 1) {
    return job_of({{TaskKind::ffmpeg, {"psnr", "xpsnr"}}, {TaskKind::gpu_vmaf, {"vmaf"}}}, subsample);
}

// Lets `count` callers go on once all of them have arrived. Waiting longer
// than a minute means the run never let them meet: they go on, and say so.
class Meeting {
public:
    explicit Meeting(int count) : left_(count) {}

    bool arrive_and_wait() {
        std::unique_lock lock(mutex_);
        if (--left_ == 0) {
            met_.notify_all();
            return true;
        }
        return met_.wait_for(lock, std::chrono::minutes(1), [this] { return left_ <= 0; });
    }

private:
    std::mutex mutex_;
    std::condition_variable met_;
    int left_;
};

// What a run reported, by video.
struct Reported {
    struct Partial {
        ComparisonResult result;
        std::string message;
        std::string stderr_tail;
        MetricFailures failures;
    };
    std::mutex mutex;
    std::vector<std::size_t> started;
    std::map<std::size_t, ComparisonResult> finished;
    std::map<std::size_t, std::string> failed;
    std::map<std::size_t, FailureCause> causes;
    std::map<std::size_t, Partial> partial;
    int updates = 0;
    int cancelled = 0;

    RunEvents events() {
        RunEvents events;
        test::hold_to_the_rules(events);
        events.job_started = [this](std::size_t index) {
            const std::lock_guard lock(mutex);
            started.push_back(index);
        };
        events.job_finished = [this](std::size_t index, const ComparisonResult& result) {
            const std::lock_guard lock(mutex);
            finished.emplace(index, result);
        };
        events.job_failed = [this](std::size_t index, const std::string& message, const std::string&,
                                   FailureCause cause) {
            const std::lock_guard lock(mutex);
            failed.emplace(index, message);
            causes.emplace(index, cause);
        };
        events.job_partially_failed = [this](std::size_t index, const ComparisonResult& result,
                                             const std::string& message, const std::string& stderr_tail,
                                             const MetricFailures& failures) {
            const std::lock_guard lock(mutex);
            partial.emplace(index, Partial{result, message, stderr_tail, failures});
        };
        events.result_updated = [this](std::size_t, const ComparisonResult&) {
            const std::lock_guard lock(mutex);
            ++updates;
        };
        events.cancelled = [this] {
            const std::lock_guard lock(mutex);
            ++cancelled;
        };
        return events;
    }
};

// A task's kind is written in the words it always was: the run record's "task" (task_kinds.h).
TEST(JobRunner, TaskKindsKeepTheirWrittenWords) {
    EXPECT_EQ(task_kind_text(TaskKind::ffmpeg), "ffmpeg");
    EXPECT_EQ(task_kind_text(TaskKind::gpu_vmaf), "vmaf_gpu");
    EXPECT_EQ(task_kind_text(TaskKind::vship_gpu), "perceptual");
    EXPECT_EQ(task_kind_text(TaskKind::direct_builtin), "perceptual_cpu");
}

// A device is written "cpu" or "gpu" wherever it is written as JSON: where
// SSIMULACRA2 and Butteraugli run, in the child processes' requests and the run
// record, and a pass's "on" (device.h). Other text is not a device.
TEST(JobRunner, DevicesKeepTheirWrittenWords) {
    EXPECT_EQ(device_text(Device::cpu), "cpu");
    EXPECT_EQ(device_text(Device::gpu), "gpu");
    const MetricBackends backends{{"butteraugli", Device::gpu}, {"ssimulacra2", Device::cpu}};
    EXPECT_EQ(nlohmann::json(backends).dump(), R"({"butteraugli":"gpu","ssimulacra2":"cpu"})");
    EXPECT_EQ(nlohmann::json::parse(R"({"butteraugli":"gpu","ssimulacra2":"cpu"})").get<MetricBackends>(),
              backends);
    EXPECT_EQ(device_named("GPU"), std::nullopt);
    EXPECT_THROW(nlohmann::json("unknown").get<Device>(), std::invalid_argument);
}

TEST(JobRunner, AVideosTasksRunAtOnceAndMakeOneResult) {
    const std::vector<VmafJob> jobs{cpu_and_gpu(2)};
    Meeting both(2);
    std::mutex mutex;
    std::vector<std::vector<std::string>> asked;  // the metrics each task was run with
    bool met = true;
    // Both tasks keep the choice of the GPU: the CPU's holds no VMAF it could
    // move there (HDR VMAF's features would take it).
    bool vmaf_on_gpu_as_planned = true;
    Reported reported;
    run_jobs(
        jobs, reported.events(),
        [&](const VmafJob&, const VmafOptions& options, const ProgressCallback&, const StatusCallback&,
            const CancelToken&) {
            const std::vector<std::string> keys = options.requested_metrics();
            const bool together = both.arrive_and_wait();
            const std::lock_guard lock(mutex);
            asked.push_back(keys);
            met = met && together;
            vmaf_on_gpu_as_planned = vmaf_on_gpu_as_planned && options.devices.on_gpu("vmaf");
            if (options.switches.on("vmaf")) {
                return result_with({{"vmaf", {0, 2, 4}}}, "version=vmaf_v0.6.1");
            }
            // XPSNR as a run of its own scores it: every frame.
            return result_with({{"psnr", {0, 2, 4}}, {"xpsnr", {0, 1, 2, 3, 4, 5}}});
        },
        CancelToken());

    EXPECT_TRUE(met);  // the CPU's lane and the GPU's at once
    EXPECT_TRUE(vmaf_on_gpu_as_planned);
    std::sort(asked.begin(), asked.end());
    EXPECT_EQ(asked, (std::vector<std::vector<std::string>>{{"psnr", "xpsnr"}, {"vmaf"}}));
    EXPECT_EQ(reported.started, std::vector<std::size_t>{0});
    EXPECT_EQ(reported.updates, 1);  // the first task's scores, kept while the other ran
    ASSERT_EQ(reported.finished.size(), 1u);
    const ComparisonResult& result = reported.finished.at(0);
    EXPECT_EQ(result.model, "version=vmaf_v0.6.1");  // from the task that calculated VMAF
    for (const std::string key : {"vmaf", "psnr", "xpsnr"}) {
        ASSERT_NE(result.metric_results.frame(key), nullptr) << key;
        const std::vector<int> expected = key == "xpsnr" ? std::vector<int>{0, 1, 2, 3, 4, 5}
                                                         : std::vector<int>{0, 2, 4};
        EXPECT_EQ(result.metric_results.frame(key)->frame, expected) << key;
    }
}

TEST(JobRunner, AVvcVideoOnVvdecVulkanShowsAsDecodedOnTheGpu) {
    std::vector<VmafJob> jobs{job_of({{TaskKind::ffmpeg, {"psnr"}}})};
    jobs[0].source_info.codec_name = "vvc";
    jobs[0].distorted_info.codec_name = "h264";
    Reported reported;
    RunEvents events = reported.events();
    std::vector<std::optional<HardwareDecoding>> shown;  // the plan after each status below
    test::hold_to_the_rules(
        events, [&shown](std::size_t, const VideoState& state) { shown.push_back(state.passes.at(0).decoding); });
    std::size_t before_statuses = 0;
    run_jobs(
        jobs, events,
        [&](const VmafJob&, const VmafOptions&, const ProgressCallback&, const StatusCallback& on_status,
            const CancelToken&) {
            before_statuses = shown.size();
            RunStatus planned{"Running", StatusKind::step};
            planned.decoding = HardwareDecoding{};
            on_status(planned);
            on_status({"VVC decoded on the GPU by vvdec-vulkan", StatusKind::vvdec_used});
            on_status({"it refused", StatusKind::vvdec_off});
            return result_with({{"psnr", {0, 1}}});
        },
        CancelToken());

    ASSERT_GE(shown.size(), before_statuses + 3);
    EXPECT_EQ(shown.at(before_statuses), HardwareDecoding{});
    EXPECT_EQ(shown.at(before_statuses + 1), (HardwareDecoding{std::string(vvdec_decoder), std::nullopt}));
    EXPECT_EQ(shown.at(before_statuses + 2), HardwareDecoding{});
}

// PSNR and XPSNR scored beside VMAF on the GPU from one decode (plan_tasks's
// share_decode) are one run of all three, each said where it is calculated.
TEST(JobRunner, CpuMetricsBesideTheGpusAreOneRun) {
    MetricTask shared{TaskKind::gpu_vmaf, {"vmaf", "psnr", "xpsnr"}};
    shared.beside_vmaf = {"psnr", "xpsnr"};
    const std::vector<VmafJob> jobs{job_of({shared})};
    std::vector<std::vector<std::string>> asked;
    std::set<std::string> said;
    Reported reported;
    RunEvents events = reported.events();
    test::hold_to_the_rules(events,
                            [&said](std::size_t, const VideoState& state) { said.insert(test::said_of(state)); });
    run_jobs(
        jobs, events,
        [&](const VmafJob&, const VmafOptions& options, const ProgressCallback& on_progress, const StatusCallback&,
            const CancelToken&) {
            asked.push_back(options.requested_metrics());
            on_progress(5, 10);
            return result_with({{"psnr", {0, 1}}, {"xpsnr", {0, 1}}, {"vmaf", {0, 1}}}, "version=vmaf_v0.6.1");
        },
        CancelToken());

    EXPECT_EQ(asked, (std::vector<std::vector<std::string>>{{"vmaf", "psnr", "xpsnr"}}));
    EXPECT_TRUE(said.contains("runs | CPU metrics: PSNR, XPSNR   50.0% | "
                              "GPU metrics: VMAF v0.6.1   50.0%"))
        << testing::PrintToString(said);
    ASSERT_EQ(reported.finished.size(), 1u);
    for (const std::string key : {"vmaf", "psnr", "xpsnr"}) {
        EXPECT_TRUE(reported.finished.at(0).has_metric(key)) << key;
    }
}

// The total is the videos' estimated length: a test video longer than it counts on past it (the Mac's JSONL
// ended at "done 249 of 246", 2026-12-07), and says so.
TEST(JobRunner, FramesDonePastTheEstimateHaveNoTotal) {
    const std::vector<VmafJob> jobs{job_of({MetricTask{TaskKind::ffmpeg, {"psnr"}}})};
    PassState running;
    Reported reported;
    RunEvents events = reported.events();
    test::hold_to_the_rules(events, [&running](std::size_t, const VideoState& state) {
        if (state.passes.at(0).phase == PassPhase::playing) {
            running = state.passes.at(0);
        }
    });
    run_jobs(
        jobs, events,
        [](const VmafJob&, const VmafOptions&, const ProgressCallback& on_progress, const StatusCallback&,
           const CancelToken&) {
            on_progress(9, 10);
            on_progress(12, 10);
            return result_with({{"psnr", {0, 1}}});
        },
        CancelToken());
    EXPECT_EQ(running.frames, 12);
    EXPECT_EQ(running.length, 10);
    EXPECT_TRUE(running.past_length);
}

TEST(JobRunner, AFailedTaskLeavesTheVideosOtherMetrics) {
    // The first video's VMAF fails on the GPU while its PSNR finishes; both
    // of the second video's tasks fail.
    const std::vector<VmafJob> jobs{cpu_and_gpu(), cpu_and_gpu()};
    Reported reported;
    run_jobs(
        jobs, reported.events(),
        [&](const VmafJob& job, const VmafOptions& options, const ProgressCallback&, const StatusCallback&,
            const CancelToken&) {
            if (options.switches.on("vmaf")) {
                throw VmafRunError("Vulkan ran out of memory.", "the end of its output");
            }
            if (&job == &jobs[1]) {
                throw VmafRunError("FFmpeg could not decode it.");
            }
            return result_with({{"psnr", {0, 1}}, {"xpsnr", {0, 1}}});
        },
        CancelToken());

    ASSERT_EQ(reported.partial.size(), 1u);
    const Reported::Partial& first = reported.partial.at(0);
    EXPECT_TRUE(first.result.has_metric("psnr"));
    EXPECT_FALSE(first.result.has_metric("vmaf"));
    EXPECT_EQ(first.message, "VMAF v0.6.1 failed: Vulkan ran out of memory.");
    EXPECT_EQ(first.stderr_tail, "the end of its output");
    EXPECT_EQ(first.failures, (MetricFailures{{"vmaf", "Vulkan ran out of memory."}}));
    // With nothing finished, the video fails, and the run goes on.
    ASSERT_EQ(reported.failed.size(), 1u);
    const std::string& second = reported.failed.at(1);
    EXPECT_TRUE(second == "Vulkan ran out of memory." || second == "FFmpeg could not decode it.") << second;
    EXPECT_TRUE(reported.finished.empty());
    EXPECT_EQ(reported.cancelled, 0);
}

// A video that fails as a whole says why by its error's type: its pictures end early (on either route), or the
// app's decoder, the only one for them, could not decode them; any other failure, a refusal of that decoder too,
// is another cause.
TEST(JobRunner, AFailedVideoSaysItsCause) {
    const std::vector<VmafJob> jobs{cpu_and_gpu(), cpu_and_gpu(), cpu_and_gpu(),
                                    cpu_and_gpu(), cpu_and_gpu(), cpu_and_gpu()};
    Reported reported;
    run_jobs(
        jobs, reported.events(),
        [&](const VmafJob& job, const VmafOptions& options, const ProgressCallback&, const StatusCallback&,
            const CancelToken&) -> ComparisonResult {
            const auto index = &job - jobs.data();
            if (index == 5) {  // one task cut short, the other failing with no frames: in either order, cut short
                if (options.switches.on("vmaf")) {
                    throw VmafCutShortError("Only 120 of the 1440 frames expected could be compared");
                }
                throw VmafRunError("FFmpeg finished but no metric log was produced.");
            }
            if (index == 0) {
                throw VmafCutShortError("Only 120 of the 1440 frames expected could be compared");
            }
            if (index == 1) {
                throw ComparisonCutShortError("Only 120 of the 1440 frames expected could be compared");
            }
            if (index == 2) {
                throw FilmGrainRefusal("VideoMetricsLab could not decode its pictures: bad slice", true);
            }
            if (index == 3) {
                throw FilmGrainRefusal("VideoMetricsLab's decoder does not decode it: 12 bits");
            }
            throw VmafRunError("FFmpeg exited with code 1", "Error while decoding stream");
        },
        CancelToken());
    ASSERT_EQ(reported.causes.size(), 6u);
    EXPECT_EQ(reported.causes.at(0), FailureCause::cut_short);
    EXPECT_EQ(reported.causes.at(1), FailureCause::cut_short);
    EXPECT_EQ(reported.causes.at(2), FailureCause::decode_failed);
    EXPECT_EQ(reported.causes.at(3), FailureCause::other);
    EXPECT_EQ(reported.causes.at(4), FailureCause::other);  // FFmpeg's text is not read
    EXPECT_EQ(reported.causes.at(5), FailureCause::cut_short);
    EXPECT_EQ(reported.failed.at(5), "Only 120 of the 1440 frames expected could be compared");  // its text with it
}

TEST(JobRunner, ACancelledRunKeepsWhatHadFinished) {
    const std::vector<VmafJob> jobs{cpu_and_gpu()};
    CancelToken cancel;
    Reported reported;
    RunEvents events = reported.events();
    // Cancelled once the GPU's VMAF is in, while the CPU's PSNR still runs.
    events.result_updated = [&cancel](std::size_t, const ComparisonResult&) { cancel.cancel(); };
    std::vector<RunFacts> facts;  // sent from the last lane, after the other's ended
    events.job_facts = [&facts](std::size_t, const RunFacts& sent) { facts.push_back(sent); };
    run_jobs(
        jobs, events,
        [](const VmafJob&, const VmafOptions& options, const ProgressCallback&, const StatusCallback&,
           const CancelToken& token) {
            if (options.switches.on("vmaf")) {
                return result_with({{"vmaf", {0, 1}}});
            }
            for (int waited = 0; !token.cancelled() && waited < 60000; ++waited) {
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
            throw Cancelled();
        },
        cancel);

    ASSERT_EQ(reported.finished.size(), 1u);
    EXPECT_TRUE(reported.finished.at(0).has_metric("vmaf"));
    EXPECT_FALSE(reported.finished.at(0).has_metric("psnr"));
    EXPECT_TRUE(reported.failed.empty());
    EXPECT_TRUE(reported.partial.empty());
    EXPECT_EQ(reported.cancelled, 1);
    ASSERT_EQ(facts.size(), 1u);
    const auto outcomes = facts[0].metrics;
    EXPECT_EQ(outcomes, (std::vector<std::pair<std::string, MetricOutcome>>{
                            {"psnr", {metric_cancelled, ""}},
                            {"xpsnr", {metric_cancelled, ""}},
                            {"vmaf", {metric_calculated, ""}}}));
}

// SSIMULACRA2 and Butteraugli on the CPU are one task of two passes: cancelled in the second, the first's scores stay.
TEST(JobRunner, ACancelledCpuPassKeepsTheScoresOfTheOneBefore) {
    VmafJob job = job_of({});
    job.metric_keys = {"ssimulacra2", "butteraugli"};
    job.tasks = {{TaskKind::direct_builtin, job.metric_keys}};
    CancelToken cancel;
    Reported reported;
    run_jobs(
        {job}, reported.events(),
        [](const VmafJob&, const VmafOptions&, const ProgressCallback&, const StatusCallback&, const CancelToken&) {
            return ComparisonResult();
        },
        [&cancel](const VmafJob&, const std::vector<std::string>& keys, bool, const DirectTaskHooks& hooks,
                  const CancelToken&) -> DirectTaskOutput {
            hooks.on_cpu(keys);
            hooks.on_pass(1, 2, {"ssimulacra2"});
            hooks.on_pass_done(output_with({{"ssimulacra2", {0, 1}}}, 2));
            hooks.on_pass(2, 2, {"butteraugli"});
            cancel.cancel();
            throw Cancelled();
        },
        false, gpu_pass_capacity, cancel);
    EXPECT_EQ(reported.updates, 1);  // shown as it finished
    ASSERT_EQ(reported.finished.size(), 1u);
    EXPECT_EQ(reported.finished.at(0).metric_results.keys(), std::vector<std::string>{"ssimulacra2"});
}

// A task made again, as its videos' pictures may have been wrong: the scores of its finished passes are withdrawn,
// and a Cancel before it has new ones leaves none, on the GPU and on the CPU.
TEST(JobRunner, ATaskMadeAgainKeepsNoScoresOfItsPasses) {
    for (const TaskKind kind : {TaskKind::vship_gpu, TaskKind::direct_builtin}) {
        VmafJob job = job_of({});
        job.metric_keys = {"ssimulacra2", "butteraugli"};
        job.tasks = {{kind, job.metric_keys}};
        CancelToken cancel;
        Reported reported;
        RunEvents events = reported.events();
        std::vector<std::string> withdrawn;
        events.scores_withdrawn = [&withdrawn](std::size_t, const MetricResultSet& scores) {
            withdrawn = scores.keys();
        };
        run_jobs(
            {job}, events,
            [](const VmafJob&, const VmafOptions&, const ProgressCallback&, const StatusCallback&, const CancelToken&) {
                return ComparisonResult();
            },
            [&cancel](const VmafJob&, const std::vector<std::string>&, bool, const DirectTaskHooks& hooks,
                      const CancelToken&) -> DirectTaskOutput {
                hooks.on_pass(1, 2, {"ssimulacra2"});
                hooks.on_pass_done(output_with({{"ssimulacra2", {0, 1}}}, 2));
                hooks.on_pass(2, 2, {"butteraugli"});
                hooks.on_scores_dropped();
                cancel.cancel();
                throw Cancelled();
            },
            true, gpu_pass_capacity, cancel);
        EXPECT_EQ(withdrawn, std::vector<std::string>{"ssimulacra2"});
        EXPECT_TRUE(reported.finished.empty());
        EXPECT_EQ(reported.cancelled, 1);
    }
}

// VMAF of a video FFmpeg decoded on the GPU, or with black bars that are not those found since, has ended when the
// GPU's decoding is found wrong in the video's SSIMULACRA2: VMAF is withdrawn and calculated again, once, or
// cancelled with the run. VMAF of pictures the app's decoder checked stays.
TEST(JobRunner, AFinishedTaskOfPicturesFoundWrongIsMadeAgain) {
    enum class Case { by_ffmpeg, saved_before, other_bars, checked, cancelled, cancel_saved };
    for (const Case which : {Case::by_ffmpeg, Case::saved_before, Case::other_bars, Case::checked,
                             Case::cancelled, Case::cancel_saved}) {
        const bool cancelled = which == Case::cancelled || which == Case::cancel_saved;
        const test::DecodingTrusted trusted;
        VmafJob job = job_of({{TaskKind::gpu_vmaf, {"vmaf"}}});
        job.metric_keys.push_back("ssimulacra2");
        job.tasks.push_back({TaskKind::direct_builtin, {"ssimulacra2"}});
        job.options.crop_mode = CropMode::automatic;
        if (which == Case::saved_before || which == Case::cancel_saved) {
            job.cached_result = result_with({{"vmaf", {5, 6}}});
            job.cached_result->source_crop = output_with({}).source_crop;
            job.cached_metrics = job.cached_result->metric_results;
        }
        CancelToken cancel;
        Reported reported;
        RunEvents events = reported.events();
        std::vector<std::string> withdrawn;
        events.scores_withdrawn = [&withdrawn](std::size_t, const MetricResultSet& scores) {
            append(withdrawn, scores.keys());
            EXPECT_EQ(scores.frame("vmaf")->frame, (std::vector<int>{0, 1}));
        };
        std::atomic<bool> restored = false;
        std::promise<void> vmaf_shown;
        events.result_updated = [&, shown = false](std::size_t, const ComparisonResult& result) mutable {
            if (cancelled) EXPECT_TRUE(withdrawn.empty());
            const auto* score = result.metric_results.frame("vmaf");
            if (score && score->frame == std::vector<int>{5, 6}) restored = true;
            if (!std::exchange(shown, true)) {
                vmaf_shown.set_value();
            }
        };
        const std::optional<CropBox> bars_found_since =
            which == Case::other_bars ? CropBox{3840, 1600, 0, 280} : output_with({}).source_crop;
        std::mutex mutex;
        VideoState last;
        test::hold_to_the_rules(events, [&mutex, &last](std::size_t, const VideoState& state) {
            const std::lock_guard lock(mutex);
            last = state;
        });
        std::atomic<int> vmaf_runs = 0;
        run_jobs(
            {job}, events,
            [&](const VmafJob&, const VmafOptions&, const ProgressCallback&, const StatusCallback& on_status,
                const CancelToken&) {
                if (++vmaf_runs == 1 && which != Case::other_bars && which != Case::checked) {
                    note_ffmpeg_gpu_decoding({"cuda", std::nullopt}, on_status);
                }
                if (vmaf_runs == 2) {
                    const std::lock_guard lock(mutex);
                    EXPECT_EQ(last.passes.back().phase, PassPhase::starting);
                    EXPECT_EQ(last.passes.back().restart, Restart::other_decoder);
                }
                ComparisonResult result = result_with({{"vmaf", {0, 1}}});
                result.source_crop = vmaf_runs == 1 ? output_with({}).source_crop : bars_found_since;
                return result;
            },
            [&](const VmafJob&, const std::vector<std::string>&, bool, const DirectTaskHooks&,
                const CancelToken&) -> DirectTaskOutput {
                vmaf_shown.get_future().wait();
                distrust_gpu_decoding("a wrong picture");
                if (cancelled) {
                    cancel.cancel();
                    throw Cancelled();
                }
                DirectTaskOutput output = output_with({{"ssimulacra2", {0, 1}}}, 2);
                output.source_crop = bars_found_since;
                return output;
            },
            false, gpu_pass_capacity, cancel);
        const bool again = which != Case::checked && !cancelled;
        EXPECT_EQ(vmaf_runs, again ? 2 : 1);
        EXPECT_EQ(restored.load(), which == Case::saved_before);
        EXPECT_EQ(withdrawn, which == Case::checked ? std::vector<std::string>{} : std::vector<std::string>{"vmaf"});
        EXPECT_EQ(reported.cancelled, cancelled ? 1 : 0);
        EXPECT_EQ(reported.finished.size(), cancelled ? 0u : 1u);
        if (!cancelled) {
            EXPECT_EQ(reported.finished.at(0).metric_results.keys(), (std::vector<std::string>{"vmaf", "ssimulacra2"}));
        }
    }
}

// A task that failed after one of its passes, whose pictures FFmpeg decoded on the GPU, is made again too once the
// GPU's decoding is found wrong in another task: the pass's scores are withdrawn, and the failure is forgotten.
TEST(JobRunner, AFailedTasksPassOfPicturesFoundWrongIsMadeAgain) {
    const test::DecodingTrusted trusted;
    VmafJob job = job_of({{TaskKind::ffmpeg, {"psnr"}}});
    append(job.metric_keys, std::vector<std::string>{"ssimulacra2", "cvvdp"});
    job.tasks.push_back({TaskKind::vship_gpu, {"ssimulacra2", "cvvdp"}});
    Reported reported;
    RunEvents events = reported.events();
    std::vector<std::string> withdrawn;
    events.scores_withdrawn = [&withdrawn](std::size_t, const MetricResultSet& scores) {
        append(withdrawn, scores.keys());
    };
    std::promise<void> failed;
    test::hold_to_the_rules(events, [&failed, told = false](std::size_t, const VideoState& state) mutable {
        const bool has_failed = std::any_of(state.passes.begin(), state.passes.end(), [](const PassState& pass) {
            return std::any_of(pass.metrics.begin(), pass.metrics.end(),
                               [](const MetricState& metric) { return metric.phase == MetricPhase::failed; });
        });
        if (has_failed && !std::exchange(told, true)) {
            failed.set_value();
        }
    });
    std::atomic<int> vship_runs = 0;
    run_jobs(
        {job}, events,
        [&failed](const VmafJob&, const VmafOptions&, const ProgressCallback&, const StatusCallback&,
                  const CancelToken&) {
            EXPECT_EQ(failed.get_future().wait_for(std::chrono::seconds(30)), std::future_status::ready);
            distrust_gpu_decoding("a wrong picture");
            return result_with({{"psnr", {0, 1}}});
        },
        [&vship_runs](const VmafJob&, const std::vector<std::string>&, bool, const DirectTaskHooks& hooks,
                      const CancelToken&) -> DirectTaskOutput {
            if (++vship_runs == 1) {
                note_ffmpeg_gpu_decoding({"cuda", std::nullopt}, hooks.on_status);
                hooks.on_pass_done(output_with({{"ssimulacra2", {0, 1}}}, 2));
                throw std::runtime_error("the device was lost");
            }
            return output_with({{"ssimulacra2", {0, 1}}, {"cvvdp", {0, 1}}}, 2);
        },
        true, gpu_pass_capacity, CancelToken());  // both in one task
    EXPECT_EQ(vship_runs, 2);
    EXPECT_EQ(withdrawn, std::vector<std::string>{"ssimulacra2"});
    ASSERT_EQ(reported.finished.size(), 1u);  // not partly failed
    EXPECT_EQ(reported.finished.at(0).metric_results.keys(),
              (std::vector<std::string>{"psnr", "ssimulacra2", "cvvdp"}));
}

// The same with a task for each of Vship's metrics: the one that failed is made again, the other stays as it is.
TEST(JobRunner, OnlyTheTaskOfPicturesFoundWrongIsMadeAgain) {
    const test::DecodingTrusted trusted;
    VmafJob job = job_of({{TaskKind::ffmpeg, {"psnr"}}});
    append(job.metric_keys, std::vector<std::string>{"ssimulacra2", "cvvdp"});
    job.tasks.push_back({TaskKind::vship_gpu, {"ssimulacra2", "cvvdp"}});
    Reported reported;
    RunEvents events = reported.events();
    std::vector<std::string> withdrawn;
    events.scores_withdrawn = [&withdrawn](std::size_t, const MetricResultSet& scores) {
        append(withdrawn, scores.keys());
    };
    std::promise<void> other_made;
    std::atomic<int> ssimulacra2_runs = 0;
    std::atomic<int> cvvdp_runs = 0;
    run_jobs(
        {job}, events,
        [&other_made](const VmafJob&, const VmafOptions&, const ProgressCallback&, const StatusCallback&,
                      const CancelToken&) {
            // CVVDP's task starts after SSIMULACRA2's has failed.
            EXPECT_EQ(other_made.get_future().wait_for(std::chrono::seconds(30)), std::future_status::ready);
            distrust_gpu_decoding("a wrong picture");
            ComparisonResult result = result_with({{"psnr", {0, 1}}});
            result.source_crop = output_with({}).source_crop;  // the same black bars found: CVVDP's scores stand
            return result;
        },
        [&](const VmafJob&, const std::vector<std::string>& keys, bool, const DirectTaskHooks& hooks,
            const CancelToken&) -> DirectTaskOutput {
            if (keys == std::vector<std::string>{"cvvdp"}) {
                if (++cvvdp_runs == 1) {
                    other_made.set_value();
                }
                return output_with({{"cvvdp", {0, 1}}}, 2);
            }
            EXPECT_EQ(keys, std::vector<std::string>{"ssimulacra2"});
            if (++ssimulacra2_runs == 1) {
                note_ffmpeg_gpu_decoding({"cuda", std::nullopt}, hooks.on_status);
                hooks.on_pass_done(output_with({{"ssimulacra2", {0}}}, 1));
                throw std::runtime_error("the device was lost");
            }
            return output_with({{"ssimulacra2", {0, 1}}}, 2);
        },
        false, gpu_pass_capacity, CancelToken());
    EXPECT_EQ(ssimulacra2_runs, 2);
    EXPECT_EQ(cvvdp_runs, 1);
    EXPECT_EQ(withdrawn, std::vector<std::string>{"ssimulacra2"});
    ASSERT_EQ(reported.finished.size(), 1u);  // not partly failed
    EXPECT_EQ(reported.finished.at(0).metric_results.keys(),
              (std::vector<std::string>{"psnr", "ssimulacra2", "cvvdp"}));
}

// A video found to end early by one of Vship's metrics fails the others waiting too, without decoding it again.
TEST(JobRunner, AVideoCutShortIsFoundOnce) {
    VmafJob job = job_of({});
    job.metric_keys = {"ssimulacra2", "cvvdp"};
    job.tasks = {{TaskKind::vship_gpu, {"ssimulacra2", "cvvdp"}}};
    Reported reported;
    int runs = 0;
    run_jobs(
        {job}, reported.events(),
        [](const VmafJob&, const VmafOptions&, const ProgressCallback&, const StatusCallback&, const CancelToken&)
            -> ComparisonResult { throw std::logic_error("no task of FFmpeg's"); },
        [&runs](const VmafJob&, const std::vector<std::string>&, bool, const DirectTaskHooks&,
                const CancelToken&) -> DirectTaskOutput {
            ++runs;
            throw ComparisonCutShortError("Only 120 of the 1440 frames expected could be compared");
        },
        false, gpu_pass_alone, CancelToken());
    EXPECT_EQ(runs, 1);
    EXPECT_EQ(reported.causes.at(0), FailureCause::cut_short);
}

// A task made again starts while the later videos' tasks of the other queue run, though its own queue had run out.
TEST(JobRunner, ATaskMadeAgainDoesNotWaitForTheVideosAfter) {
    const test::DecodingTrusted trusted;
    VmafJob first = job_of({{TaskKind::gpu_vmaf, {"vmaf"}}});
    first.metric_keys.push_back("ssimulacra2");
    first.tasks.push_back({TaskKind::direct_builtin, {"ssimulacra2"}});
    VmafJob after = job_of({});
    after.metric_keys = {"ssimulacra2"};
    after.tasks = {{TaskKind::direct_builtin, after.metric_keys}};
    std::array<std::promise<void>, 2> vmaf_made;
    std::atomic<std::size_t> vmaf_runs = 0;
    std::atomic<int> ssimulacra2_runs = 0;
    const auto made = [&vmaf_made](std::size_t run) {
        return vmaf_made[run].get_future().wait_for(std::chrono::minutes(1)) == std::future_status::ready;
    };
    Reported reported;
    RunEvents events = reported.events();
    events.result_updated = [&](std::size_t, const ComparisonResult& result) {
        if (result.has_metric("vmaf") && vmaf_runs == 1) {
            vmaf_made[0].set_value();
        }
    };
    run_jobs(
        {first, after}, events,
        [&](const VmafJob&, const VmafOptions&, const ProgressCallback&, const StatusCallback& on_status,
            const CancelToken&) {
            if (++vmaf_runs == 1) {
                note_ffmpeg_gpu_decoding({"cuda", std::nullopt}, on_status);
            } else {
                vmaf_made[1].set_value();
            }
            return result_with({{"vmaf", {0, 1}}});
        },
        [&](const VmafJob&, const std::vector<std::string>&, bool, const DirectTaskHooks&, const CancelToken&) {
            if (++ssimulacra2_runs == 1) {
                EXPECT_TRUE(made(0));
                distrust_gpu_decoding("a wrong picture");
            } else {
                EXPECT_TRUE(made(1));  // while this video's task runs
            }
            return output_with({{"ssimulacra2", {0, 1}}}, 2);
        },
        false, gpu_pass_capacity, CancelToken());
    EXPECT_EQ(vmaf_runs, 2u);
    EXPECT_EQ(reported.finished.size(), 2u);
}

// What the run's cancel stopped is canceled, not failed.
TEST(JobRunner, ACancelledTaskIsShownCancelled) {
    const std::vector<VmafJob> jobs{cpu_and_gpu()};
    CancelToken cancel;
    Reported reported;
    RunEvents events = reported.events();
    // Cancelled once the GPU's VMAF is in, while the CPU's PSNR runs.
    events.result_updated = [&cancel](std::size_t, const ComparisonResult&) { cancel.cancel(); };
    VideoState last;
    test::hold_to_the_rules(events, [&last](std::size_t, const VideoState& state) { last = state; });
    std::promise<void> cpu_started;
    run_jobs(
        jobs, events,
        [&cpu_started, under_way = cpu_started.get_future().share()](
            const VmafJob&, const VmafOptions& options, const ProgressCallback& on_progress, const StatusCallback&,
            const CancelToken& token) {
            if (options.switches.on("vmaf")) {
                // The cancel finds the CPU's task under way.
                EXPECT_EQ(under_way.wait_for(std::chrono::seconds(30)), std::future_status::ready);
                return result_with({{"vmaf", {0, 1}}});
            }
            on_progress(5, 10);
            cpu_started.set_value();
            for (int waited = 0; !token.cancelled() && waited < 60000; ++waited) {
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
            throw Cancelled();
        },
        cancel);

    EXPECT_EQ(last.end, VideoEnd::canceled);
    std::vector<std::pair<std::string, MetricPhase>> metrics;
    for (const PassState& pass : last.passes) {
        for (const MetricState& metric : pass.metrics) {
            metrics.emplace_back(metric.key, metric.phase);
        }
    }
    EXPECT_EQ(metrics, (std::vector<std::pair<std::string, MetricPhase>>{{"psnr", MetricPhase::canceled},
                                                                         {"xpsnr", MetricPhase::canceled},
                                                                         {"vmaf", MetricPhase::done}}));
}

// A cancelled run checks no frame pairing, and the video's result, kept and
// saved again with what had finished, keeps the saved verdict: one saved as
// out of sync stays so.
TEST(JobRunner, ACancelledRunKeepsTheSavedFramePairingVerdict) {
    VmafJob job = cpu_and_gpu();
    job.metric_keys.push_back("ssim");
    job.cached_result = result_with({{"ssim", {0, 1}}});
    job.cached_result->frames_short = FramesShort{235, 240, 235, 240, 240, 240};
    job.cached_metrics = job.cached_result->metric_results;
    CancelToken cancel;
    Reported reported;
    RunEvents events = reported.events();
    events.result_updated = [&cancel](std::size_t, const ComparisonResult&) { cancel.cancel(); };
    run_jobs(
        {job}, events,
        [](const VmafJob&, const VmafOptions& options, const ProgressCallback&, const StatusCallback&,
           const CancelToken& token) {
            if (options.switches.on("vmaf")) {
                return result_with({{"vmaf", {0, 1}}});
            }
            for (int waited = 0; !token.cancelled() && waited < 60000; ++waited) {
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
            throw Cancelled();
        },
        cancel);

    ASSERT_EQ(reported.finished.size(), 1u);
    EXPECT_TRUE(reported.finished.at(0).has_metric("vmaf"));
    EXPECT_EQ(reported.finished.at(0).frames_short, job.cached_result->frames_short);
}

// A run's time, the clock of its CancelToken, which its tasks move on.
class FakeClock {
public:
    double now() {
        const std::lock_guard lock(mutex_);
        return now_;
    }
    void advance(double seconds) {
        const std::lock_guard lock(mutex_);
        now_ += seconds;
    }

private:
    std::mutex mutex_;
    double now_ = 100.0;
};

// Each video's facts say how each metric came out (calculated, saved,
// failed with why) and how long each pass took, its paused time apart, with
// its frames and decoders.
TEST(JobRunner, AVideosFactsSayHowItsMetricsCameOutAndHowLongItsPassesTook) {
    VmafJob job = cpu_and_gpu();
    job.metric_keys.emplace_back("ssim");
    job.cached_result = result_with({{"ssim", {0, 1}}});
    job.cached_metrics = job.cached_result->metric_results;
    job.distorted_info.codec_name = "hevc";
    job.distorted_info.pix_fmt = "yuv444p";
    job.distorted_info.width = 1920;
    job.distorted_info.height = 1080;
    FakeClock clock;
    CancelToken cancel([&clock] { return clock.now(); });
    Reported reported;
    RunEvents events = reported.events();
    std::vector<RunFacts> facts;
    events.job_facts = [&facts](std::size_t, const RunFacts& sent) { facts.push_back(sent); };
    VideoState shown;
    events.video_state = [&shown](std::size_t, const VideoState& state) { shown = state; };
    const HardwareDecoding decode{"cuda", std::nullopt};
    run_jobs(
        {job}, events,
        [&](const VmafJob&, const VmafOptions& options, const ProgressCallback& progress, const StatusCallback& status,
            const CancelToken&) {
            if (options.switches.on("vmaf")) {
                throw VmafRunError("Vulkan ran out of memory.");
            }
            RunStatus planned{"", StatusKind::decoding_why};
            planned.decoding_why = {"", "its picture size changes partway through"};
            status(planned);
            status({"Calculating", StatusKind::step, Activity::none, Restart::none, decode});
            clock.advance(1.0);
            progress(24, 48);
            cancel.pause();
            clock.advance(2.0);
            cancel.resume();
            clock.advance(1.0);
            progress(40, 48);  // the last report comes before the end
            ComparisonResult result = result_with({{"psnr", {0, 1}}, {"xpsnr", {0, 1}}});
            result.compared_frame_count = 48;
            return result;
        },
        cancel);

    ASSERT_EQ(facts.size(), 1u);
    const RunFacts& video = facts[0];
    EXPECT_EQ(video.seconds, 4.0);
    EXPECT_EQ(video.paused_seconds, 2.0);
    EXPECT_FALSE(video.started_utc.empty());
    EXPECT_EQ(video.settings.metrics, (std::vector<std::string>{"psnr", "xpsnr", "vmaf", "ssim"}));
    EXPECT_EQ(video.metrics, (std::vector<std::pair<std::string, MetricOutcome>>{
                                 {"psnr", {metric_calculated, ""}},
                                 {"xpsnr", {metric_calculated, ""}},
                                 {"vmaf", {metric_failed, "Vulkan ran out of memory."}},
                                 {"ssim", {metric_saved, ""}}}));
    ASSERT_EQ(video.passes.size(), 2u);
    const auto cpu = std::find_if(video.passes.begin(), video.passes.end(),
                                  [](const PassTiming& pass) { return pass.task == TaskKind::ffmpeg; });
    ASSERT_NE(cpu, video.passes.end());
    // A second to its first report, of 24 frames, then the other 24 in three seconds less the pause's two: 24 fps,
    // not the 48 frames over that one second. The test video, decoded
    // in software, says why, in the results JSON too: as the run said when it made its plan (it knew of the size
    // change), not as its file's details alone would (4:4:4)
    const std::string why = "its picture size changes partway through";
    EXPECT_EQ(
        *cpu,
        (PassTiming{
            TaskKind::ffmpeg, {"psnr", "xpsnr"}, Device::cpu, 4.0, 2.0, 1.0, 48, 24.0, "done", decode, {"", why}}));
    // Its last progress says that speed too, though two reports are too few to measure one from.
    EXPECT_TRUE(std::any_of(shown.passes.begin(), shown.passes.end(), [](const PassState& pass) {
        return pass.phase == PassPhase::ended && pass.frames == 40 && pass.fps == 24.0;
    }));
    nlohmann::ordered_json entry;
    add_video_record(entry, &video, nullptr, "");
    const auto planned = std::find_if(entry["decode_plan"].begin(), entry["decode_plan"].end(),
                                      [](const auto& plan) { return plan["metrics"].size() == 2; });
    ASSERT_NE(planned, entry["decode_plan"].end());
    EXPECT_EQ((*planned)["decoders"],
              (nlohmann::ordered_json{{"source", "cuda"}, {"test", "software"}, {"test_why", why}}));
    const auto gpu = std::find_if(video.passes.begin(), video.passes.end(),
                                  [](const PassTiming& pass) { return pass.task != TaskKind::ffmpeg; });
    EXPECT_EQ(gpu->on, Device::gpu);
    EXPECT_EQ(gpu->end, "failed");
}

// The seconds of a range of frames the results JSON says CVVDP scored are those the run scores: of the frames the
// leads pair, from the lead's second on. A resolution test has no leads, whatever the options say.
TEST(JobRunner, CvvdpsSecondsInTheResultsFollowTheLeads) {
    const auto seconds = [](const VmafOptions& options, long long start) {
        RunFacts facts;
        facts.settings.source.fps = facts.settings.test.fps = 24.0;
        facts.settings.source.nb_frames = 1440;
        facts.settings.test.nb_frames = options.resample_test ? 1440 : 720;
        facts.settings.metrics = {"cvvdp"};
        facts.settings.options = options;
        facts.settings.options.set_compared_range({start, 1400, RangeUnit::frames});
        nlohmann::ordered_json entry;
        add_video_record(entry, &facts, nullptr, "");
        return entry["settings"]["range"]["cvvdp_seconds"];
    };
    VmafOptions options;
    options.leads.source = 720;
    EXPECT_EQ(seconds(options, 1000), (nlohmann::ordered_json{{"start", 42}, {"end", 58}}));
    EXPECT_EQ(seconds(options, 500), (nlohmann::ordered_json{{"start", 30}, {"end", 58}}));
    options.resample_test = ResampleTarget{1280, "720p"};
    EXPECT_EQ(seconds(options, 500), (nlohmann::ordered_json{{"start", 21}, {"end", 58}}));
}

// The results JSON's compared frames are the reference's frames the run
// compared, after its lead: from the earliest any metric's scores start at
// (a CPU metric scores every frame of a subsampled run from the lead, the
// libvmaf pass from its first multiple of the step), not from the range as
// typed. Without frame numbers, from the result's own leads: none for a
// resolution test, whatever the options say.
TEST(JobRunner, TheComparedFramesStartAtTheLead) {
    const auto compared = [](const VmafOptions& options, const ComparisonResult& result) {
        RunFacts facts;
        facts.settings.source.fps = 24.0;
        facts.settings.options = options;
        nlohmann::ordered_json entry;
        add_video_record(entry, &facts, &result, "");
        return entry["settings"]["compared_frames"];
    };
    VmafOptions options;
    options.leads.source = 24;
    std::vector<int> every;
    std::vector<int> fifth;
    for (int frame = 24; frame < 72; ++frame) {
        every.push_back(frame);
        if (frame % 5 == 0) {
            fifth.push_back(frame);
        }
    }
    ComparisonResult led = result_with({{"psnr", every}});
    led.leads.source = 24;
    led.compared_frame_count = 48;
    EXPECT_EQ(compared(options, led), (nlohmann::ordered_json{{"first", 24}, {"last", 71}, {"count", 48}}));

    options.n_subsample = 5;
    ComparisonResult subsampled = result_with({{"psnr", fifth}, {"ssimulacra2", every}});
    subsampled.leads.source = 24;
    subsampled.compared_frame_count = 48;
    EXPECT_EQ(compared(options, subsampled)["first"], 24);

    // CVVDP's whole seconds start before the frame metrics' range: the frame metrics say
    options.n_subsample = 1;
    ComparisonResult with_cvvdp = result_with({{"psnr", every}});
    SequenceMetricResult seconds;
    seconds.key = "cvvdp";
    seconds.frame = {0, 24, 48};
    seconds.values = {9.0F, 9.0F, 9.0F};
    with_cvvdp.metric_results.add(std::move(seconds));
    with_cvvdp.compared_frame_count = 48;
    EXPECT_EQ(compared(options, with_cvvdp)["first"], 24);

    // No frame numbers: the range from frame 10, with the result's lead of 24, starts at 24 (25 at every 5th)
    options.n_subsample = 1;
    options.range_start = 10;
    options.range_end = 72;
    options.range_unit = RangeUnit::frames;
    ComparisonResult whole_score;
    SequenceMetricResult cvvdp;
    cvvdp.key = "cvvdp";
    cvvdp.score = 9.5;
    whole_score.metric_results.add(std::move(cvvdp));
    whole_score.leads.source = 24;
    whole_score.compared_frame_count = 48;
    EXPECT_EQ(compared(options, whole_score)["first"], 24);
    options.n_subsample = 5;
    EXPECT_EQ(compared(options, whole_score)["first"], 25);
    whole_score.leads.source = 0;  // a resolution test's result: no lead applied
    options.n_subsample = 1;
    EXPECT_EQ(compared(options, whole_score)["first"], 10);
}

TEST(MetricResults, SnapshotsKeepTheirSeriesAndUseRegistryOrderForTheFrameAxis) {
    auto scores = result_with({{"xpsnr", {0, 1, 2, 3}}, {"vmaf", {0, 3}}}).metric_results;
    SequenceMetricResult video;
    video.key = "cvvdp";
    video.score = 9;
    scores.add(video);
    const auto saved = scores;
    ASSERT_EQ(saved.frame_axis().size(), 2U);
    EXPECT_EQ(saved.frame_axis().back(), 3);

    scores.remove(scores.keys().front());
    scores.add(FrameMetricResult{"vmaf", {}, {}, {}, {}});
    EXPECT_TRUE(scores.frame_axis().empty());
    scores.remove("vmaf");
    EXPECT_TRUE(scores.frame_axis().empty());
    video.score = 7;
    scores.add(video);
    EXPECT_EQ(saved.sequence("cvvdp")->score, 9);
    EXPECT_EQ(scores.sequence("cvvdp")->score, 7);
    EXPECT_TRUE(saved.has("xpsnr"));
    EXPECT_EQ(saved.frame_axis().size(), 2U);
    scores.add_all(saved);
    EXPECT_EQ(scores.keys(), (std::vector<std::string>{"cvvdp", "xpsnr", "vmaf"}));
    EXPECT_EQ(scores.sequence("cvvdp")->score, 9);
    EXPECT_EQ(scores.frame_axis().size(), 2U);
}

// A subsampled run's compared frames are those it scored, not its span: frames 100 to the end of 240 at every 7th
// scored 105 to 238, 20 frames (the span of 140 said 105 to 244, past the video's end). The CLI's "frames compared"
// says the same count.
TEST(JobRunner, TheComparedFramesOfASubsampledRunAreThoseScored) {
    std::vector<int> seventh;
    for (int frame = 105; frame < 240; frame += 7) {
        seventh.push_back(frame);
    }
    ComparisonResult result = result_with({{"vmaf", seventh}, {"psnr", seventh}});
    result.compared_frame_count = 140;
    RunFacts facts;
    facts.settings.source.fps = 24.0;
    facts.settings.options.n_subsample = 7;
    facts.settings.options.set_compared_range({100, 0, RangeUnit::frames});
    nlohmann::ordered_json entry;
    add_video_record(entry, &facts, &result, "");
    EXPECT_EQ(entry["settings"]["compared_frames"],
              (nlohmann::ordered_json{{"first", 105}, {"last", 238}, {"count", 20}}));
    EXPECT_EQ(scored_frame_count(result), 20);
    ComparisonResult no_frames;  // CVVDP alone: its span
    no_frames.compared_frame_count = 140;
    EXPECT_EQ(scored_frame_count(no_frames), 140);
}

// An FFmpeg pass whose metrics the GPU calculated all (MS-SSIM without VMAF)
// is a GPU pass; one with a metric on the CPU beside them stays a CPU pass.
TEST(JobRunner, AnFfmpegPassIsOnTheGpuWhereTheGpuCalculatedAllItsMetrics) {
    for (const auto& [keys, on] : {std::pair{std::vector<std::string>{"ms_ssim"}, Device::gpu},
                                   std::pair{std::vector<std::string>{"psnr", "ms_ssim"}, Device::cpu}}) {
        std::vector<RunFacts> facts;
        Reported reported;
        RunEvents events = reported.events();
        events.job_facts = [&facts](std::size_t, const RunFacts& sent) { facts.push_back(sent); };
        CancelToken cancel;
        run_jobs(
            {job_of({{TaskKind::ffmpeg, keys}})}, events,
            [&keys](const VmafJob&, const VmafOptions&, const ProgressCallback&, const StatusCallback& status,
                    const CancelToken&) {
                status({metrics_on_gpu_text(keys, {"ms_ssim"}), StatusKind::metrics_on_gpu});
                std::vector<std::pair<std::string, std::vector<int>>> scores;
                for (const std::string& key : keys) {
                    scores.emplace_back(key, std::vector<int>{0, 1});
                }
                return result_with(scores);
            },
            cancel);
        ASSERT_EQ(facts.size(), 1u);
        ASSERT_EQ(facts[0].passes.size(), 1u);
        EXPECT_EQ(facts[0].passes[0].on, on) << keys.size();
    }
}

// VMAF YUV asked for alone, its U and V scored beside VMAF's GPU pass: they are
// named VMAF YUV, on the GPU (as planned, then as the scorer says), and it is
// done once its U and V are.
TEST(JobRunner, AYuvMetricsPlanesAreShownAsIt) {
    MetricTask gpu{TaskKind::gpu_vmaf, {"vmaf", "vmaf_yuv_u", "vmaf_yuv_v"}};
    gpu.beside_vmaf = {"vmaf_yuv_u", "vmaf_yuv_v"};
    gpu.gpu_planned = gpu.beside_vmaf;
    // PSNR on the CPU, finishing after VMAF's pass, so that the line shows that pass done.
    VmafJob job = job_of({gpu, {TaskKind::ffmpeg, {"psnr"}}});
    job.metric_keys = {"vmaf", "psnr", "vmaf_yuv"};
    std::mutex mutex;
    std::vector<std::vector<std::string>> on_gpu;  // its metrics under way in each state sent
    PlaceView gpu_last;
    Reported reported;
    RunEvents events = reported.events();
    test::hold_to_the_rules(events, [&](std::size_t, const VideoState& state) {
        const std::lock_guard lock(mutex);
        for (const PlaceView& place : view_of(state).places) {
            EXPECT_EQ(place.metrics, place.place == Device::gpu ? 2 : 1);
            if (place.place == Device::gpu) {
                gpu_last = place;
                for (const MetricGroup& group : place.groups) {
                    on_gpu.push_back(group.names);
                }
            }
        }
    });
    std::promise<void> gpu_kept;
    std::once_flag kept_once;
    events.result_updated = [&](std::size_t, const ComparisonResult&) {
        std::call_once(kept_once, [&gpu_kept] { gpu_kept.set_value(); });
    };
    std::future<void> gpu_done = gpu_kept.get_future();
    run_jobs(
        {job}, events,
        [&gpu_done](const VmafJob&, const VmafOptions& options, const ProgressCallback& progress,
                    const StatusCallback& status, const CancelToken&) {
            if (!options.switches.on("vmaf")) {
                gpu_done.wait_for(std::chrono::minutes(1));  // a guard: it comes as VMAF's pass ends
                return result_with({{"psnr", {0, 1}}});
            }
            status({metrics_on_gpu_text({"vmaf_yuv_u", "vmaf_yuv_v"}, {"vmaf_yuv_u", "vmaf_yuv_v"}),
                    StatusKind::metrics_on_gpu});
            progress(1, 2);
            return result_with({{"vmaf", {0, 1}}, {"vmaf_yuv_u", {0, 1}}, {"vmaf_yuv_v", {0, 1}}});
        },
        CancelToken());
    ASSERT_GE(on_gpu.size(), 2u);
    for (const std::vector<std::string>& names : on_gpu) {
        EXPECT_EQ(names, (std::vector<std::string>{"VMAF v0.6.1", "VMAF YUV"}));
    }
    EXPECT_TRUE(gpu_last.groups.empty());  // done
}

TEST(JobRunner, VideosTakeTheCpusLaneAndTheGpusOneAtATime) {
    // Three videos with metrics on the CPU only, then two with VMAF on the
    // GPU only.
    std::vector<VmafJob> jobs;
    for (int i = 0; i < 3; ++i) {
        jobs.push_back(job_of({{TaskKind::ffmpeg, {"psnr"}}}));
    }
    for (int i = 0; i < 2; ++i) {
        jobs.push_back(job_of({{TaskKind::gpu_vmaf, {"vmaf"}}}));
    }
    jobs[2].options.n_threads = 5;  // a thread count the user chose is kept
    Meeting first_two(2);
    std::mutex mutex;
    std::map<bool, int> running;  // tasks running at once, on the GPU or not
    std::map<bool, int> most;
    std::map<bool, int> started;  // tasks started, on the GPU or not
    std::vector<std::size_t> cpu_order;
    std::vector<int> threads(jobs.size());
    bool met = true;
    Reported reported;
    run_jobs(
        jobs, reported.events(),
        [&](const VmafJob& job, const VmafOptions& options, const ProgressCallback&, const StatusCallback&,
            const CancelToken&) {
            const bool on_gpu = options.switches.on("vmaf");
            bool first = false;
            {
                const std::lock_guard lock(mutex);
                most[on_gpu] = std::max(most[on_gpu], ++running[on_gpu]);
                first = started[on_gpu]++ == 0;
                threads[static_cast<std::size_t>(&job - jobs.data())] = options.n_threads;
                if (!on_gpu) {
                    cpu_order.push_back(static_cast<std::size_t>(&job - jobs.data()));
                }
            }
            // The first CPU task and the first GPU task run at once.
            const bool together = !first || first_two.arrive_and_wait();
            const std::lock_guard lock(mutex);
            met = met && together;
            --running[on_gpu];
            return result_with({{on_gpu ? "vmaf" : "psnr", {0}}});
        },
        CancelToken());

    EXPECT_TRUE(met);
    EXPECT_EQ(most[false], 1);
    EXPECT_EQ(most[true], 1);
    EXPECT_EQ(cpu_order, (std::vector<std::size_t>{0, 1, 2}));  // in list order
    // "Auto" threads stay Auto (every core): the CPU runs one task at a time.
    EXPECT_EQ(threads, (std::vector<int>{0, 0, 5, 0, 0}));
    EXPECT_EQ(reported.finished.size(), jobs.size());
}

// Vship's task with its metrics in one pass (Settings > GPU metrics), beside
// VMAF on the GPU: each of its passes' scores is kept as the pass finishes,
// its state has its passes, and a metric that failed while the others
// finished is reported like a failed task.
// SSIMULACRA2 and Butteraugli chosen for the CPU are a task of their own;
// CVVDP stays on the GPU.
TEST(JobRunner, VshipsPassesAreKeptAsTheyFinish) {
    VmafJob job = job_of({{TaskKind::gpu_vmaf, {"vmaf"}}});
    job.metric_keys = {"vmaf", "ssimulacra2", "butteraugli"};
    job.tasks.push_back({TaskKind::vship_gpu, {"ssimulacra2", "butteraugli"}});
    const std::vector<VmafJob> jobs{job};
    Reported reported;
    std::mutex mutex;
    std::vector<std::vector<std::vector<std::string>>> passes_shown;
    std::vector<double> ended_fps;  // of each state's passes that ended after a progress report
    FakeClock clock;
    RunEvents events = reported.events();
    test::hold_to_the_rules(events, [&](std::size_t, const VideoState& state) {
        std::vector<std::vector<std::string>> passes;
        for (const PassState& pass : state.passes) {
            passes.emplace_back();
            for (const MetricState& metric : pass.metrics) {
                passes.back().push_back(metric.key);
            }
        }
        const std::lock_guard lock(mutex);
        for (const PassState& pass : state.passes) {
            if (pass.phase == PassPhase::ended && pass.frames > 0) {
                ended_fps.push_back(pass.fps);
            }
        }
        passes_shown.push_back(passes);
    });
    int updates_seen_by_second_pass = -1;
    run_jobs(
        jobs, events,
        [](const VmafJob&, const VmafOptions&, const ProgressCallback&, const StatusCallback&, const CancelToken&) {
            return result_with({{"vmaf", {0, 1}}});
        },
        [&](const VmafJob&, const std::vector<std::string>& keys, bool together, const DirectTaskHooks& hooks,
            const CancelToken&) {
            EXPECT_EQ(keys, (std::vector<std::string>{"ssimulacra2", "butteraugli"}));
            EXPECT_TRUE(together);
            hooks.on_pass(1, 2, {"ssimulacra2"});
            hooks.on_progress(24, 96);
            clock.advance(2.0);
            hooks.on_progress(48, 96);
            hooks.on_pass_done(output_with({{"ssimulacra2", {0, 1}}}, 20));  // 28 of the frames were around its part
            {
                const std::lock_guard lock(reported.mutex);
                updates_seen_by_second_pass = reported.updates;
            }
            hooks.on_pass(2, 2, {"butteraugli"});
            DirectTaskOutput output = output_with({{"ssimulacra2", {0, 1}}}, 2);
            output.failures = {{"butteraugli", "out of GPU memory"}};
            return output;
        },
        true, gpu_pass_capacity, CancelToken([&clock] { return clock.now(); }));

    // SSIMULACRA2's pass, ended by its scores: 24 frames in the 2 s after its first report, in every state from then on.
    EXPECT_FALSE(ended_fps.empty());
    EXPECT_TRUE(std::all_of(ended_fps.begin(), ended_fps.end(), [](double fps) { return fps == 12.0; }));
    EXPECT_GE(updates_seen_by_second_pass, 1);  // the first pass's scores, kept before the second started
    // The planned pass from the start, while the task waits for VMAF, then the passes as they start.
    const std::vector<std::vector<std::string>> one_each{{"vmaf"}, {"ssimulacra2"}, {"butteraugli"}};
    ASSERT_FALSE(passes_shown.empty());
    EXPECT_EQ(passes_shown.front(), (std::vector<std::vector<std::string>>{{"vmaf"}, {"ssimulacra2", "butteraugli"}}));
    EXPECT_EQ(passes_shown.back(), one_each);
    ASSERT_EQ(reported.partial.size(), 1u);
    const Reported::Partial& partial = reported.partial.at(0);
    EXPECT_TRUE(partial.result.has_metric("vmaf"));
    EXPECT_TRUE(partial.result.has_metric("ssimulacra2"));
    EXPECT_FALSE(partial.result.has_metric("butteraugli"));
    EXPECT_EQ(partial.message, "Butteraugli failed: out of GPU memory");
    EXPECT_EQ(partial.failures, (MetricFailures{{"butteraugli", "out of GPU memory"}}));

    VideoInfo source;
    source.path = "reference.mkv";
    source.width = 3840;
    source.height = 2160;
    source.fps = 25.0;
    source.codec_name = "hevc";
    source.pix_fmt = "yuv420p10le";
    VideoInfo test = source;
    test.path = "encode.mkv";
    test.fps = 24.0;
    VmafOptions options;
    options.switches.set("vmaf", false);
    const std::vector<MetricTask> planned =
        plan_tasks_of(source, test, options, {"ssimulacra2", "butteraugli", "cvvdp"},
                      {{"ssimulacra2", Device::cpu}, {"butteraugli", Device::gpu}}, {});
    ASSERT_EQ(planned.size(), 2u);
    EXPECT_EQ(planned[0].kind, TaskKind::vship_gpu);
    EXPECT_EQ(planned[0].metric_keys, (std::vector<std::string>{"butteraugli", "cvvdp"}));
    EXPECT_EQ(planned[1].kind, TaskKind::direct_builtin);
    EXPECT_EQ(planned[1].metric_keys, std::vector<std::string>{"ssimulacra2"});
}

// A metric that failed in a pass of Vship's task, the task then failing too, is reported once with its pass's
// reason: in job_partially_failed's failures in its task's place, the task's other metrics with the task's reason.
TEST(JobRunner, AMetricFailedInAPassOfAFailedTaskKeepsThePassesReason) {
    VmafJob job = job_of({{TaskKind::gpu_vmaf, {"vmaf"}}});
    job.metric_keys = {"vmaf", "ssimulacra2", "butteraugli"};
    job.tasks.push_back({TaskKind::vship_gpu, {"ssimulacra2", "butteraugli"}});
    Reported reported;
    RunEvents events = reported.events();
    std::vector<RunFacts> facts;  // sent from the last task's thread
    events.job_facts = [&facts](std::size_t, const RunFacts& sent) { facts.push_back(sent); };
    run_jobs(
        {job}, events,
        [](const VmafJob&, const VmafOptions&, const ProgressCallback&, const StatusCallback&, const CancelToken&) {
            return result_with({{"vmaf", {0, 1}}});
        },
        [](const VmafJob&, const std::vector<std::string>&, bool, const DirectTaskHooks& hooks,
           const CancelToken&) -> DirectTaskOutput {
            hooks.on_pass(1, 2, {"butteraugli"});
            DirectTaskOutput output = output_with({}, 2);
            output.failures = {{"butteraugli", "out of GPU memory"}};
            hooks.on_pass_done(output);
            throw DirectRunError("Vship stopped.");
        },
        true, gpu_pass_capacity, CancelToken());

    ASSERT_EQ(reported.partial.size(), 1u);
    const Reported::Partial& partial = reported.partial.at(0);
    EXPECT_TRUE(partial.result.has_metric("vmaf"));
    EXPECT_EQ(partial.message,
              "SSIMULACRA2, Butteraugli failed: Vship stopped.\nButteraugli failed: out of GPU memory");
    EXPECT_EQ(partial.failures,
              (MetricFailures{{"ssimulacra2", "Vship stopped."}, {"butteraugli", "out of GPU memory"}}));
    ASSERT_EQ(facts.size(), 1u);
    const auto failed_because = [&facts](const std::string& key) {
        for (const auto& [metric, outcome] : facts[0].metrics) {
            if (metric == key && outcome.status == metric_failed) {
                return outcome.why;
            }
        }
        return std::string("(not failed)");
    };
    EXPECT_EQ(failed_because("butteraugli"), "out of GPU memory");
    EXPECT_EQ(failed_because("ssimulacra2"), "Vship stopped.");
}

// Otherwise each of Vship's metrics is a task of its own (arrange_gpu_tasks),
// and the video's scores so far add up every task's: those finished, and the
// passes of one still running.
TEST(JobRunner, VshipsMetricsAreTasksWhoseScoresAddUp) {
    VmafJob job = job_of({{TaskKind::gpu_vmaf, {"vmaf"}}});
    job.metric_keys = {"vmaf", "ssimulacra2", "butteraugli"};
    job.tasks.push_back({TaskKind::vship_gpu, {"ssimulacra2", "butteraugli"}});
    const std::vector<VmafJob> jobs{job};
    Reported reported;
    RunEvents events = reported.events();
    std::vector<ComparisonResult> so_far;
    events.result_updated = [&](std::size_t, const ComparisonResult& result) {
        const std::lock_guard lock(reported.mutex);
        so_far.push_back(result);
    };
    std::vector<std::vector<std::string>> asked;
    bool both_with_the_first_pass = false;
    run_jobs(
        jobs, events,
        [](const VmafJob&, const VmafOptions&, const ProgressCallback&, const StatusCallback&, const CancelToken&) {
            return result_with({{"vmaf", {0, 1}}});
        },
        [&](const VmafJob&, const std::vector<std::string>& keys, bool together, const DirectTaskHooks& hooks,
            const CancelToken&) {
            EXPECT_FALSE(together);
            asked.push_back(keys);
            if (keys == std::vector<std::string>{"ssimulacra2"}) {
                return output_with({{"ssimulacra2", {0, 1}}}, 2);
            }
            hooks.on_pass_done(output_with({{"butteraugli", {0}}}, 1));
            {
                const std::lock_guard lock(reported.mutex);
                both_with_the_first_pass = !so_far.empty() && so_far.back().has_metric("ssimulacra2") &&
                                           so_far.back().has_metric("butteraugli");
            }
            return output_with({{"butteraugli", {0, 1}}}, 2);
        },
        false, gpu_pass_capacity, CancelToken());

    EXPECT_EQ(asked, (std::vector<std::vector<std::string>>{{"ssimulacra2"}, {"butteraugli"}}));
    EXPECT_TRUE(both_with_the_first_pass);
    ASSERT_EQ(reported.finished.size(), 1u);
    const ComparisonResult& result = reported.finished.at(0);
    EXPECT_TRUE(result.has_metric("vmaf"));
    EXPECT_TRUE(result.has_metric("ssimulacra2"));
    EXPECT_TRUE(result.has_metric("butteraugli"));
}

// A video whose VMAF's pass may score SSIMULACRA2 beside VMAF.
VmafJob job_with_vship_beside() {
    VmafJob job = job_of({{TaskKind::gpu_vmaf, {"vmaf"}}});
    job.metric_keys = {"vmaf", "ssimulacra2"};
    job.tasks.push_back({TaskKind::vship_gpu, {"ssimulacra2"}});
    job.tasks[0].hosts_side_scorers = true;
    job.gpu_answers.vship_beside = true;
    return job;
}

// What VMAF's pass was asked to score of Vship's beside VMAF and did not goes to a pass of Vship's own, after it:
// VMAF's scores are sent first and stand, the run says why, and each metric ends with its scores or its reason. So
// too where the GPU has too little memory for both: VMAF's pass is then not asked.
TEST(JobRunner, WhatVmafsPassLeavesOfVshipsHasAPassAfterIt) {
    VmafJob job = job_with_vship_beside();
    job.cvvdp.resize_to_display = true;
    struct Ran {
        int vship_passes = 0;
        std::vector<std::string> beside;  // what VMAF's pass was asked to score beside it
        bool vmaf_in = false;  // VMAF's scores were sent before the pass of Vship's own began
        std::string shared;    // the video's lines while VMAF's pass scores both
        std::string own;       // as the pass of Vship's own begins
        ComparisonResult result;
        MetricFailures failures;
        std::string message;  // what the window says of the failures
        std::vector<PassTiming> passes;
        std::vector<std::string> ends() const {
            std::vector<std::string> found;
            for (const PassTiming& pass : passes) {
                found.push_back(pass.end);
            }
            return found;
        }
    };
    using Ends = std::vector<std::string>;  // of VMAF's pass, then of Vship's own
    CancelToken cancel;
    // The video's run, where VMAF's pass answers with `vmaf` and Vship's own with `vship`.
    const auto run = [&job, &cancel](const std::function<ComparisonResult()>& vmaf,
                                     const std::function<DirectTaskOutput()>& vship, bool vmaf_to_cpu = false) {
        Ran ran;
        Reported reported;
        RunEvents events = reported.events();
        std::string said;
        bool vmaf_in = false;
        test::hold_to_the_rules(events,
                                [&said](std::size_t, const VideoState& state) { said = test::said_of(state); });
        events.result_updated = [&](std::size_t, const ComparisonResult& so_far) {
            vmaf_in = so_far.has_metric("vmaf");
        };
        events.job_facts = [&ran](std::size_t, const RunFacts& facts) { ran.passes = facts.passes; };
        run_jobs(
            {job}, events,
            [&](const VmafJob&, const VmafOptions& options, const ProgressCallback& on_progress,
                const StatusCallback& on_status, const CancelToken&) {
                on_progress(10, 100);
                ran.shared = said;
                if (vmaf_to_cpu) {
                    on_status({.text = "VMAF on the CPU",
                               .kind = StatusKind::gpu_vmaf_failed,
                               .restart = Restart::gpu_error,
                               .restarting = {"vmaf"},
                               .to_cpu = {"vmaf"}});
                }
                ran.beside = options.vship_beside;
                EXPECT_TRUE(options.cvvdp_beside.same_as(job.cvvdp));  // the display chosen goes with the metrics
                return vmaf();
            },
            [&](const VmafJob&, const std::vector<std::string>& keys, bool, const DirectTaskHooks& hooks,
                const CancelToken&) {
                EXPECT_EQ(keys, std::vector<std::string>{"ssimulacra2"});
                ++ran.vship_passes;
                ran.vmaf_in = vmaf_in;
                ran.own = said;
                hooks.on_pass(1, 1, keys);
                DirectTaskOutput output = vship();
                hooks.on_pass_done(output);
                return output;
            },
            false, gpu_pass_capacity, cancel);
        if (!reported.finished.empty()) {
            ran.result = reported.finished.at(0);
        } else if (!reported.partial.empty()) {
            ran.result = reported.partial.at(0).result;
            ran.failures = reported.partial.at(0).failures;
            ran.message = reported.partial.at(0).message;
        }
        return ran;
    };
    const auto refused = [] {
        ComparisonResult result = result_with({{"vmaf", {0, 1}}});
        result.metric_failures["ssimulacra2"] = "FFmpeg decodes the videos";
        return result;
    };
    const auto scored = [] { return output_with({{"ssimulacra2", {0, 1}}}, 2); };

    const Ran beside =
        run([] { return result_with({{"vmaf", {0, 1}}, {"ssimulacra2", {0, 1}}}); }, scored);
    EXPECT_EQ(beside.beside, std::vector<std::string>{"ssimulacra2"});
    EXPECT_EQ(beside.vship_passes, 0);
    EXPECT_EQ(beside.shared, "runs | GPU metrics: VMAF v0.6.1, SSIMULACRA2   10.0%");
    EXPECT_EQ(beside.ends(), Ends{"done"});
    EXPECT_TRUE(beside.result.has_metric("vmaf") && beside.result.has_metric("ssimulacra2"));

    const Ran handed_over = run(refused, scored);
    EXPECT_EQ(handed_over.vship_passes, 1);
    EXPECT_TRUE(handed_over.vmaf_in);
    EXPECT_EQ(handed_over.own, "Starting over after an error | GPU metrics 2 of 2: SSIMULACRA2");
    EXPECT_TRUE(handed_over.result.has_metric("vmaf") && handed_over.result.has_metric("ssimulacra2"));
    EXPECT_TRUE(handed_over.failures.empty());
    ASSERT_EQ(handed_over.passes.size(), 2u);
    EXPECT_EQ(handed_over.passes[0].task, TaskKind::gpu_vmaf);
    EXPECT_EQ(handed_over.passes[0].metric_keys, std::vector<std::string>{"vmaf"});
    EXPECT_EQ(handed_over.passes[0].on, Device::gpu);
    EXPECT_EQ(handed_over.passes[1].task, TaskKind::vship_gpu);
    EXPECT_EQ(handed_over.passes[1].metric_keys, std::vector<std::string>{"ssimulacra2"});
    EXPECT_EQ(handed_over.passes[1].on, Device::gpu);
    EXPECT_EQ(handed_over.ends(), (Ends{"done", "done"}));

    const Ran vmaf_on_the_cpu = run(refused, scored, true);
    EXPECT_EQ(vmaf_on_the_cpu.own, "Starting over after an error | CPU metrics done | GPU metrics: SSIMULACRA2");
    EXPECT_TRUE(vmaf_on_the_cpu.result.has_metric("vmaf") && vmaf_on_the_cpu.result.has_metric("ssimulacra2"));
    EXPECT_TRUE(vmaf_on_the_cpu.failures.empty());
    EXPECT_EQ(vmaf_on_the_cpu.ends(), (Ends{"failed", "done", "done"}));

    const Ran vship_failed_too = run(refused, []() -> DirectTaskOutput { throw DirectRunError("no GPU"); });
    EXPECT_TRUE(vship_failed_too.result.has_metric("vmaf"));
    EXPECT_EQ(vship_failed_too.failures, (MetricFailures{{"ssimulacra2", "no GPU"}}));
    EXPECT_EQ(vship_failed_too.ends(), (Ends{"done", "failed"}));

    const Ran vmaf_failed = run([]() -> ComparisonResult { throw VmafRunError("no model"); }, scored);
    EXPECT_EQ(vmaf_failed.vship_passes, 1);
    EXPECT_TRUE(vmaf_failed.result.has_metric("ssimulacra2"));
    EXPECT_EQ(vmaf_failed.failures, (MetricFailures{{"vmaf", "no model"}}));
    EXPECT_EQ(vmaf_failed.message, "VMAF v0.6.1 failed: no model");
    EXPECT_EQ(vmaf_failed.ends(), (Ends{"failed", "done"}));

    const Ran cancelled = run(refused, [&cancel]() -> DirectTaskOutput {
        cancel.cancel();
        throw Cancelled();
    });
    EXPECT_TRUE(cancelled.result.has_metric("vmaf"));
    EXPECT_FALSE(cancelled.result.has_metric("ssimulacra2"));
    EXPECT_EQ(cancelled.ends(), (Ends{"done", "cancelled"}));

    cancel = CancelToken();
    // As in the app, whose scorers have processes of their own: the free memory is read only then.
    struct Apart {
        Apart() { set_isolation_program(platform::executable_path()); }
        ~Apart() { set_isolation_program(std::nullopt); }
    } const apart;
    const test::ScopedVariable little_memory("VML_GPU_MEMORY_BUDGET_MB", "1024");
    const Ran in_turn = run([] { return result_with({{"vmaf", {0, 1}}}); }, scored);
    EXPECT_TRUE(in_turn.beside.empty());
    EXPECT_EQ(in_turn.vship_passes, 1);
    EXPECT_TRUE(in_turn.vmaf_in);
    EXPECT_EQ(in_turn.shared, "runs | GPU metrics 1 of 2: VMAF v0.6.1   10.0%");
    EXPECT_EQ(in_turn.own, "Starting | GPU metrics 2 of 2: SSIMULACRA2");
    EXPECT_TRUE(in_turn.result.has_metric("vmaf") && in_turn.result.has_metric("ssimulacra2"));
}

// Where the GPU's memory does not take all of Vship's metrics beside VMAF, the one that takes the most leaves first, to
// a pass of its own after VMAF's, and the others stay.
TEST(JobRunner, TheMetricThatTakesTheMostMemoryLeavesVmafsPassFirst) {
    VmafJob job = job_with_vship_beside();
    job.metric_keys = {"vmaf", "ssimulacra2", "butteraugli"};
    job.tasks[1].metric_keys = {"ssimulacra2", "butteraugli"};
    for (VideoInfo* video : {&job.source_info, &job.distorted_info}) {
        video->width = 1920;
        video->height = 1080;
        video->pix_fmt = "yuv420p10le";
    }
    const std::vector<MetricTask> tasks = merge_shared_passes(arrange_gpu_tasks(job.tasks, false, 1920, 1080),
                                                           true, true, 1920, 1080);
    struct Apart {  // as in the app, whose scorers have processes of their own: the free memory is read only then
        Apart() { set_isolation_program(platform::executable_path()); }
        ~Apart() { set_isolation_program(std::nullopt); }
    } const apart;
    // Just too little for all
    const test::ScopedVariable memory("VML_GPU_MEMORY_BUDGET_MB",
                                      std::to_string(tasks[0].gpu_cost.memory_mb + gpu_memory_reserve_mb - 50));
    std::vector<std::string> beside;
    std::vector<std::vector<std::string>> own_passes;
    Reported reported;
    run_jobs(
        {job}, reported.events(),
        [&beside](const VmafJob&, const VmafOptions& options, const ProgressCallback&, const StatusCallback&,
                  const CancelToken&) {
            beside = options.vship_beside;
            return result_with({{"vmaf", {0, 1}}, {"ssimulacra2", {0, 1}}});
        },
        [&own_passes](const VmafJob&, const std::vector<std::string>& keys, bool, const DirectTaskHooks&,
                      const CancelToken&) {
            own_passes.push_back(keys);
            return output_with({{"butteraugli", {0, 1}}}, 2);
        },
        false, gpu_pass_capacity, CancelToken());
    EXPECT_EQ(beside, std::vector<std::string>{"ssimulacra2"});
    EXPECT_EQ(own_passes, (std::vector<std::vector<std::string>>{{"butteraugli"}}));
    ASSERT_EQ(reported.finished.size(), 1u);
    EXPECT_EQ(reported.finished.at(0).metric_results.keys(),
              (std::vector<std::string>{"vmaf", "ssimulacra2", "butteraugli"}));
}

// After the hand-over the two are tasks of their own: where VMAF's pictures are found wrong as Vship's pass ends, VMAF
// alone is withdrawn and made again, and SSIMULACRA2 neither withdrawn nor asked for again.
TEST(JobRunner, AWithdrawalAfterTheHandOverLeavesVshipsScores) {
    const test::DecodingTrusted trusted;
    Reported reported;
    RunEvents events = reported.events();
    std::vector<std::string> withdrawn;
    events.scores_withdrawn = [&withdrawn](std::size_t, const MetricResultSet& scores) {
        append(withdrawn, scores.keys());
    };
    int vmaf_runs = 0;
    int vship_runs = 0;
    run_jobs(
        {job_with_vship_beside()}, events,
        [&vmaf_runs](const VmafJob&, const VmafOptions& options, const ProgressCallback&,
                     const StatusCallback& on_status, const CancelToken&) {
            ComparisonResult result = result_with({{"vmaf", {0, 1}}});
            if (++vmaf_runs == 1) {
                note_ffmpeg_gpu_decoding({"cuda", std::nullopt}, on_status);
                result.metric_failures["ssimulacra2"] = "FFmpeg decodes the videos";
            } else {
                EXPECT_TRUE(options.vship_beside.empty());
            }
            return result;
        },
        [&vship_runs](const VmafJob&, const std::vector<std::string>&, bool, const DirectTaskHooks&,
                      const CancelToken&) {
            ++vship_runs;
            distrust_gpu_decoding("a wrong picture");
            return output_with({{"ssimulacra2", {0, 1}}}, 2);
        },
        false, gpu_pass_capacity, CancelToken());
    EXPECT_EQ(vmaf_runs, 2);
    EXPECT_EQ(vship_runs, 1);
    EXPECT_EQ(withdrawn, std::vector<std::string>{"vmaf"});
    ASSERT_EQ(reported.finished.size(), 1u);  // not partly failed
    EXPECT_EQ(reported.finished.at(0).metric_results.keys(), (std::vector<std::string>{"vmaf", "ssimulacra2"}));
}

// A run of two 10 s videos at 24 fps (240 frames each by their length) that
// scored 235 pairs: one of them has fewer frames, or both have gaps
// (frame_pairing.h). Without a frame counter its result says the frames may
// be out of step; with one, counted, whether they are; with a range, it
// says nothing and counts nothing. A metric scored every 2nd frame up to its
// last reaches the end. The counts come from the run's videos, by path.
TEST(JobRunner, AResultShortOfTheVideosLengthsSaysTheirFramesMayBeOutOfStep) {
    const auto job_scoring = [](std::vector<int> frames, long long range_end = 0) {
        VmafJob job = job_of({{TaskKind::ffmpeg, {"psnr"}}});
        job.source_info.path = "reference.mkv";
        job.distorted_info.path = "encode.mkv";
        for (VideoInfo* video : {&job.source_info, &job.distorted_info}) {
            video->duration = 10.0;
            video->fps = 24.0;
        }
        job.options.range_end = range_end;
        return std::pair{job, frames};
    };
    std::vector<int> short_frames(235);
    std::iota(short_frames.begin(), short_frames.end(), 0);
    std::vector<int> every_second;
    for (int frame = 0; frame < 240; frame += 2) {
        every_second.push_back(frame);
    }
    const auto finished = [](const std::pair<VmafJob, std::vector<int>>& run, const FrameCounter& count) {
        Reported reported;
        RunEvents events = reported.events();
        events.count_frames = count;
        run_jobs(
            {run.first}, events,
            [&run](const VmafJob& job, const VmafOptions&, const ProgressCallback&, const StatusCallback&,
                   const CancelToken&) {
                ComparisonResult result = result_with({{"psnr", run.second}});
                result.source_info = job.source_info;
                result.distorted_info = job.distorted_info;
                result.leads = job.options.pair_leads();
                return result;
            },
            CancelToken());
        return reported.finished.at(0).frames_short;
    };
    int counted = 0;
    const auto counts = [&counted](long long reference, long long encode) -> FrameCounter {
        return [&counted, reference, encode](const VideoInfo& video) -> std::optional<long long> {
            ++counted;
            return video.path == "reference.mkv" ? reference : encode;
        };
    };

    const FramesShort uncounted{235, 240, std::nullopt, std::nullopt, 240, 240};
    EXPECT_EQ(finished(job_scoring(short_frames), nullptr), uncounted);
    EXPECT_EQ(finished(job_scoring(short_frames), counts(235, 240)),
              (FramesShort{235, 240, 235, 240, 240, 240}));  // out of step
    EXPECT_TRUE(finished(job_scoring(short_frames), counts(235, 235))->in_step());
    // A count far above what the length holds (an interlaced video's fields):
    // refused, and kept so (FramesShort::to_count).
    FramesShort refused = uncounted;
    refused.counts_refused = true;
    EXPECT_EQ(finished(job_scoring(short_frames), counts(470, 240)), refused);
    EXPECT_EQ(counted, 6);
    EXPECT_EQ(finished(job_scoring(short_frames, 5), counts(235, 240)), std::nullopt);
    EXPECT_EQ(finished(job_scoring(every_second), counts(235, 240)), std::nullopt);
    EXPECT_EQ(counted, 6);  // neither counted
    // A refusal saved with the same pairs is the run's too: not read again.
    auto saved_refusal = job_scoring(short_frames);
    saved_refusal.first.cached_result = result_with({{"psnr", short_frames}});
    saved_refusal.first.cached_result->frames_short = refused;
    EXPECT_EQ(finished(saved_refusal, counts(470, 240)), refused);
    EXPECT_EQ(counted, 6);

    // A reference lead of 20 frames: the pairs from it (frames 20 to 199,
    // 180 of them) against each length less its lead. Counted, the reference
    // with the gaps (200 frames, 180 after the lead) against a test that
    // filled them (219) is out of step, not left without a verdict.
    std::vector<int> from_the_lead(180);
    std::iota(from_the_lead.begin(), from_the_lead.end(), 20);
    auto led = job_scoring(from_the_lead);
    led.first.options.leads.source = 20;
    const std::optional<FramesShort> led_short = finished(led, counts(200, 219));
    ASSERT_TRUE(led_short);
    EXPECT_EQ(*led_short, (FramesShort{180, 220, 180, 219, 220, 240}));
    EXPECT_FALSE(led_short->in_step());
    // A lead of 22 at a step of 5: the run scores frames 25, 30, ... 235 of
    // the reference; counted from the lead, as the lengths are, nothing is
    // short (not a pair called undecoded for the step's rounding).
    std::vector<int> every_fifth;
    for (int frame = 25; frame < 240; frame += 5) {
        every_fifth.push_back(frame);
    }
    auto stepped = job_scoring(every_fifth);
    stepped.first.options.leads.source = 22;
    stepped.first.options.n_subsample = 5;
    EXPECT_EQ(finished(stepped, counts(240, 240)), std::nullopt);
}

// A video with perceptual metrics alone has a result made from its job, with
// the perceptual task's black-bar crops and frame count.
TEST(JobRunner, PerceptualMetricsAloneMakeAResult) {
    VmafJob job = job_of({});
    job.source_info.path = "reference.mkv";
    job.source_info.fps = 25.0;
    job.distorted_info.path = "encode.mkv";
    job.result_distorted_path = "named encode.mkv";
    job.metric_keys = {"ssimulacra2"};
    job.tasks = {{TaskKind::vship_gpu, {"ssimulacra2"}}};
    const std::vector<VmafJob> jobs{job};
    Reported reported;
    run_jobs(
        jobs, reported.events(),
        [](const VmafJob&, const VmafOptions&, const ProgressCallback&, const StatusCallback&,
           const CancelToken&) -> ComparisonResult { throw std::logic_error("no FFmpeg task"); },
        [](const VmafJob&, const std::vector<std::string>&, bool, const DirectTaskHooks&, const CancelToken&) {
            return output_with({{"ssimulacra2", {0, 3, 6}}}, 9);
        },
        false, gpu_pass_capacity, CancelToken());

    ASSERT_EQ(reported.finished.size(), 1u);
    const ComparisonResult& result = reported.finished.at(0);
    EXPECT_EQ(result.source, std::filesystem::path("reference.mkv"));
    EXPECT_EQ(result.distorted, std::filesystem::path("named encode.mkv"));
    EXPECT_EQ(result.fps, 25.0);  // the source's
    EXPECT_EQ(result.compared_frame_count, 9);
    EXPECT_EQ(result.source_crop, (CropBox{3840, 1608, 0, 276}));
    ASSERT_NE(result.metric_results.frame("ssimulacra2"), nullptr);
    EXPECT_EQ(result.metric_results.frame("ssimulacra2")->frame, (std::vector<int>{0, 3, 6}));
}

// A resolution test's run of CVVDP on another display is named by its job
// (that display's row), not as the test's own run is.
TEST(JobRunner, AResolutionTestsRunIsNamedByItsJob) {
    VmafJob job = job_of({});
    job.source_info.path = "reference.mkv";
    job.distorted_info.path = "reference.mkv";
    job.options.resample_test = resample_target_of_width(1280);
    job.result_distorted_path = "reference [downscale-720p-upscale] [CVVDP on TV].mkv";
    job.metric_keys = {"cvvdp"};
    job.tasks = {{TaskKind::vship_gpu, {"cvvdp"}}};
    const std::vector<VmafJob> jobs{job};
    Reported reported;
    run_jobs(
        jobs, reported.events(),
        [](const VmafJob&, const VmafOptions&, const ProgressCallback&, const StatusCallback&,
           const CancelToken&) -> ComparisonResult { throw std::logic_error("no FFmpeg task"); },
        [](const VmafJob&, const std::vector<std::string>&, bool, const DirectTaskHooks&, const CancelToken&) {
            return output_with({{"cvvdp", {0, 1}}}, 2);
        },
        false, gpu_pass_capacity, CancelToken());

    ASSERT_EQ(reported.finished.size(), 1u);
    EXPECT_EQ(reported.finished.at(0).distorted, *job.result_distorted_path);
    EXPECT_TRUE(reported.finished.at(0).resample_target);
}

// A run that keeps all of FFmpeg's metrics from the saved scores builds on
// the saved result, but with its videos' film grain as the run reads and
// scores them: one saved before either was known has none, and the new
// scores would be saved under another identity.
TEST(JobRunner, AResultBuiltOnSavedScoresHasTheVideosFilmGrainAsScored) {
    VmafJob job = job_of({});
    job.source_info.film_grain = 0u;
    job.distorted_info.film_grain = film_grain_h274;
    job.distorted_info.with_film_grain = false;
    job.metric_keys = {"vmaf", "ssimulacra2"};
    job.tasks = {{TaskKind::vship_gpu, {"ssimulacra2"}}};
    job.cached_result = result_with({{"vmaf", {0, 3, 6}}}, "version=vmaf_v0.6.1");  // no film grain read
    job.cached_result->source_crop = CropBox{3840, 1608, 0, 276};  // the box output_with's task finds
    job.cached_metrics = job.cached_result->metric_results;
    const std::vector<VmafJob> jobs{job};
    Reported reported;
    run_jobs(
        jobs, reported.events(),
        [](const VmafJob&, const VmafOptions&, const ProgressCallback&, const StatusCallback&,
           const CancelToken&) -> ComparisonResult { throw std::logic_error("no FFmpeg task"); },
        [](const VmafJob&, const std::vector<std::string>&, bool, const DirectTaskHooks&, const CancelToken&) {
            return output_with({{"ssimulacra2", {0, 3, 6}}}, 9);
        },
        false, gpu_pass_capacity, CancelToken());

    ASSERT_EQ(reported.finished.size(), 1u);
    const ComparisonResult& result = reported.finished.at(0);
    EXPECT_TRUE(result.has_metric("vmaf") && result.has_metric("ssimulacra2"));
    EXPECT_EQ(result.source_info.film_grain, 0u);
    EXPECT_EQ(result.distorted_info.film_grain, film_grain_h274);
    EXPECT_EQ(result.distorted_info.with_film_grain, false);
}

// Saved scores of another black-bar box are not mixed with the run's new ones:
// the detection changes between versions, and they would mix different pictures.
TEST(JobRunner, SavedScoresOfOtherBlackBarsAreNotKeptBesideNewOnes) {
    VmafJob job = job_of({});
    job.metric_keys = {"vmaf", "ssimulacra2"};
    job.tasks = {{TaskKind::vship_gpu, {"ssimulacra2"}}};
    job.cached_result = result_with({{"vmaf", {0, 3, 6}}}, "version=vmaf_v0.6.1");
    job.cached_result->source_crop = CropBox{3840, 1600, 0, 280};
    job.cached_metrics = job.cached_result->metric_results;
    const std::vector<VmafJob> jobs{job};
    Reported reported;
    run_jobs(
        jobs, reported.events(),
        [](const VmafJob&, const VmafOptions&, const ProgressCallback&, const StatusCallback&,
           const CancelToken&) -> ComparisonResult { throw std::logic_error("no FFmpeg task"); },
        [](const VmafJob&, const std::vector<std::string>&, bool, const DirectTaskHooks&, const CancelToken&) {
            return output_with({{"ssimulacra2", {0, 3, 6}}}, 9);  // its box: 3840x1608
        },
        false, gpu_pass_capacity, CancelToken());

    ASSERT_EQ(reported.partial.size(), 1u);
    const ComparisonResult& result = reported.partial.at(0).result;
    EXPECT_EQ(reported.partial.at(0).failures.size(), 1u);
    EXPECT_FALSE(result.has_metric("vmaf"));
    EXPECT_TRUE(result.has_metric("ssimulacra2"));
    EXPECT_EQ(result.source_crop, (CropBox{3840, 1608, 0, 276}));
}

// Saved scores, scored on frames 0 and 1.
MetricResultSet saved_scores(const std::vector<std::string>& keys) {
    std::vector<std::pair<std::string, std::vector<int>>> metrics;
    for (const std::string& key : keys) {
        metrics.emplace_back(key, std::vector<int>{0, 1});
    }
    return result_with(metrics).metric_results;
}

// Each saved score a run keeps is left out of its tasks: FFmpeg's metrics
// as SSIMULACRA2, Butteraugli and CVVDP are.
TEST(JobRunner, SavedScoresAreNotCalculatedAgain) {
    VideoInfo source = full_hd("reference.mkv");
    VideoInfo test = full_hd("encode.mkv");
    VmafOptions options;
    test::put(options.devices, "vmaf", MetricDevice::cpu);  // VMAF with FFmpeg's other metrics
    test::put(options.devices, "psnr", MetricDevice::cpu);
    test::put(options.devices, "ssim", MetricDevice::cpu);
    test::put(options.devices, "xpsnr", MetricDevice::cpu);
    const std::vector<std::string> asked{"vmaf", "psnr", "ssimulacra2", "butteraugli"};

    std::vector<MetricTask> planned =
        plan_tasks_of(source, test, options, asked, {}, saved_scores({"vmaf", "ssimulacra2"}));
    ASSERT_EQ(planned.size(), 2u);
    EXPECT_EQ(planned[0].kind, TaskKind::ffmpeg);
    EXPECT_EQ(planned[0].metric_keys, std::vector<std::string>{"psnr"});
    EXPECT_EQ(planned[1].kind, TaskKind::vship_gpu);
    EXPECT_EQ(planned[1].metric_keys, std::vector<std::string>{"butteraugli"});

    planned = plan_tasks_of(source, test, options, asked, {}, saved_scores({"vmaf", "psnr", "butteraugli"}));
    ASSERT_EQ(planned.size(), 1u);
    EXPECT_EQ(planned[0].kind, TaskKind::vship_gpu);
    EXPECT_EQ(planned[0].metric_keys, std::vector<std::string>{"ssimulacra2"});

    const std::vector<std::string> every{"vmaf", "vmaf_neg", "vmaf_v1", "psnr", "ssim", "xpsnr"};
    planned = plan_tasks_of(source, test, options, every, {}, saved_scores({"vmaf", "vmaf_v1", "psnr", "ssim"}));
    ASSERT_EQ(planned.size(), 1u);
    EXPECT_EQ(planned[0].metric_keys, (std::vector<std::string>{"vmaf_neg", "xpsnr"}));

    // With VMAF on the GPU, NEG missing beside a VMAF saved from the CPU (one
    // with a model file of its own) is calculated where the two would be, on
    // the CPU, and alone: the saved VMAF is not calculated again.
    test::put(options.devices, "vmaf", MetricDevice::gpu);
    options.model = "model_path=C\\:/models/own.json";
    MetricResultSet cpu_vmaf = saved_scores({"vmaf"});
    FrameMetricResult made_on_cpu = *cpu_vmaf.frame("vmaf");
    made_on_cpu.provenance.compute_backend = "cpu";
    cpu_vmaf = MetricResultSet();
    cpu_vmaf.add(made_on_cpu);
    planned = plan_tasks_of(source, test, options, {"vmaf", "vmaf_neg"}, {}, cpu_vmaf);
    ASSERT_EQ(planned.size(), 1u);
    EXPECT_EQ(planned[0].kind, TaskKind::ffmpeg);
    EXPECT_EQ(planned[0].metric_keys, std::vector<std::string>{"vmaf_neg"});
}

// With frames skipped, XPSNR's pass scores every frame: SSIMULACRA2 and 3-SSIM still share GPU VMAF's decode, which
// skips frames for each metric, but not a pass that XPSNR is in.
TEST(JobRunner, WithFramesSkippedOnlyXpsnrsPassHostsNoOtherMetrics) {
    const VideoInfo source = full_hd("reference.mkv");
    const VideoInfo test = full_hd("encode.mkv");
    const MetricBackends backends;
    const MetricResultSet saved;
    const auto hosts = [&](const std::vector<std::string>& keys, int subsample) {
        VmafOptions options;
        options.n_subsample = subsample;
        const std::vector<MetricTask> tasks = plan_tasks({.source = source,
                                                          .test = test,
                                                          .options = options,
                                                          .metric_keys = keys,
                                                          .metric_backends = backends,
                                                          .saved = saved,
                                                          .share_decode = true,
                                                          .gpu = {.engine = EnginePlace{true, 0},
                                                                  .vmaf = GpuVmafBackend{GpuApi::vulkan, 0, "Vulkan"},
                                                                  .vship_beside = true},
                                                          .share_side_scorers = true});
        return std::ranges::any_of(tasks, &MetricTask::hosts_side_scorers);
    };
    EXPECT_TRUE(hosts({"vmaf", "xpsnr", "ssimulacra2", "3ssim"}, 3));
    EXPECT_FALSE(hosts({"xpsnr", "ssimulacra2", "3ssim"}, 3));
    EXPECT_TRUE(hosts({"xpsnr", "ssimulacra2", "3ssim"}, 1));
    EXPECT_TRUE(hosts({"psnr", "ssimulacra2", "3ssim"}, 3));
}

// PSNR reads the pictures VMAF reads, so GPU VMAF's pass takes it along where Vship could not read them, as with 12-bit
// video. Not where the GPU VVC decoder decodes: its pictures reach VMAF alone.
TEST(JobRunner, GpuVmafsPassTakesPsnrAlongForVideoVshipCannotRead) {
    const VideoInfo test = full_hd("encode.mkv", "yuv420p10le");
    const VideoInfo deep = full_hd("reference.mov", "yuv422p12le");
    VideoInfo vvc = full_hd("reference.vvc", "yuv420p10le");
    vvc.codec_name = "vvc";
    const std::vector<std::string> keys{"vmaf", "psnr"};
    const MetricBackends backends;
    const MetricResultSet saved;
    VmafOptions options;
    options.vvc_on_gpu = true;
    GpuVmafBackend verified{GpuApi::vulkan, 0, "Vulkan"};
    verified.verified_12_bit = true;
    const auto takes_psnr = [&](const VideoInfo& source) {
        const std::vector<MetricTask> tasks = plan_tasks({.source = source,
                                                          .test = test,
                                                          .options = options,
                                                          .metric_keys = keys,
                                                          .metric_backends = backends,
                                                          .saved = saved,
                                                          .share_decode = true,
                                                          .gpu = {.engine = EnginePlace{true, 0}, .vmaf = verified},
                                                          .share_side_scorers = false});
        return std::ranges::any_of(tasks, &MetricTask::hosts_engine_lane);
    };
    EXPECT_TRUE(takes_psnr(deep));
    EXPECT_FALSE(takes_psnr(vvc));
}

// 3-SSIM reads both videos as decoded, so PSNR's pass, which has one bit depth for both, hosts it only where the videos
// have the same. The planner must know: 3-SSIM would otherwise start only after PSNR's pass has turned it down.
TEST(JobRunner, OnlyVideosThatSuitItShareAPassWithThreeSsim) {
    const std::vector<std::string> keys{"psnr", "3ssim"};
    const VideoInfo source = full_hd("reference.mkv");
    const VideoInfo test = full_hd("encode.mkv");
    const VideoInfo deep = full_hd("encode10.mkv", "yuv420p10le");
    const MetricBackends backends;
    const MetricResultSet saved;
    const auto hosts = [&](const VideoInfo& other) {
        const VmafOptions options;
        const std::vector<MetricTask> tasks = plan_tasks({.source = source,
                                                          .test = other,
                                                          .options = options,
                                                          .metric_keys = keys,
                                                          .metric_backends = backends,
                                                          .saved = saved,
                                                          .share_decode = true,
                                                          .gpu = {.engine = EnginePlace{true, 0}},
                                                          .share_side_scorers = true});
        return std::ranges::any_of(tasks, &MetricTask::hosts_side_scorers);
    };
    EXPECT_TRUE(hosts(test));
    EXPECT_FALSE(hosts(deep));

    VmafOptions skipping;
    skipping.n_subsample = 3;
    EXPECT_TRUE(structural_can_share(keys, source, test, skipping));
    skipping.set_compared_range({60, 120, RangeUnit::frames});
    EXPECT_FALSE(structural_can_share(keys, source, test, skipping));
    VmafOptions smaller;
    smaller.resample_test = resample_target_of_width(1280);
    EXPECT_FALSE(structural_can_share(keys, source, test, smaller));
}

// VMAF YUV is planned as VMAF's U and V, on the CPU in a task of their own
// beside VMAF's (each heavy there: plan_tasks), and made from the three:
// (6 VMAF + U + V) / 8 of each frame, its Y VMAF's score. The U and V asked
// for it alone are kept, to be saved with it, and a failure of theirs is
// VMAF YUV's.
TEST(JobRunner, VmafYuvIsMadeFromVmafAndItsChromaPlanes) {
    VideoInfo source = full_hd("reference.mkv");
    VideoInfo test = full_hd("encode.mkv");
    VmafJob job;
    job.source_info = source;
    job.distorted_info = test;
    test::put(job.options.devices, "vmaf", MetricDevice::cpu);
    test::put(job.options.devices, "psnr", MetricDevice::cpu);
    job.metric_keys = {"vmaf", "psnr", "vmaf_yuv", "vmaf_yuv_y"};
    for (const std::string& key : job.metric_keys) {
        job.options.set_metric_enabled(key, true);
    }
    EXPECT_EQ(plan_tasks_of(source, test, job.options, job.metric_keys, {}, saved_scores({"vmaf_yuv"}))[0].metric_keys,
              (std::vector<std::string>{"vmaf", "psnr"}));
    job.tasks = plan_tasks_of(source, test, job.options, job.metric_keys, {}, {});
    ASSERT_EQ(job.tasks.size(), 2u);
    EXPECT_EQ(job.tasks[0].metric_keys, (std::vector<std::string>{"vmaf", "psnr"}));
    EXPECT_EQ(job.tasks[1].metric_keys, (std::vector<std::string>{"vmaf_yuv_u", "vmaf_yuv_v"}));

    const auto scores = [](const std::string& key, std::vector<float> values) {
        return FrameMetricResult{key, {0, 1}, {0.0, 1 / 24.0}, std::move(values), {}};
    };
    const std::map<std::string, std::vector<float>> scored{
        {"vmaf", {80, 90}}, {"psnr", {40, 41}}, {"vmaf_yuv_u", {60, 70}}, {"vmaf_yuv_v", {40, 50}}};
    VmafJob second = job;
    second.label = "second";
    std::mutex mutex;
    std::set<std::vector<std::string>> asked;
    Reported reported;
    run_jobs(
        {job, second}, reported.events(),
        [&](const VmafJob& video, const VmafOptions& options, const ProgressCallback&, const StatusCallback&,
            const CancelToken&) {
            const std::vector<std::string> keys = options.requested_metrics();
            {
                const std::lock_guard lock(mutex);
                asked.insert(keys);
            }
            ComparisonResult result;
            for (const std::string& key : keys) {
                if (key == "vmaf_yuv_v" && video.label == "second") {  // its V cannot be scored
                    result.metric_failures[key] = "its chroma is too small";
                } else {
                    result.metric_results.add(scores(key, scored.at(key)));
                }
            }
            return result;
        },
        CancelToken());

    EXPECT_EQ(asked, (std::set<std::vector<std::string>>{{"vmaf", "psnr"}, {"vmaf_yuv_u", "vmaf_yuv_v"}}));
    ASSERT_EQ(reported.finished.size(), 1u);
    const MetricResultSet& made = reported.finished.at(0).metric_results;
    ASSERT_NE(made.frame("vmaf_yuv"), nullptr);
    EXPECT_EQ(made.frame("vmaf_yuv")->values, (std::vector<float>{72.5F, 82.5F}));
    EXPECT_EQ(made.frame("vmaf_yuv_y")->values, made.frame("vmaf")->values);
    EXPECT_EQ(made.keys(),
              (std::vector<std::string>{"vmaf", "psnr", "vmaf_yuv_u", "vmaf_yuv_v", "vmaf_yuv", "vmaf_yuv_y"}));
    ASSERT_EQ(reported.partial.size(), 1u);
    const Reported::Partial& failed = reported.partial.begin()->second;
    EXPECT_FALSE(failed.result.has_metric("vmaf_yuv"));
    EXPECT_TRUE(failed.result.has_metric("vmaf_yuv_u"));  // scored, so saved
    EXPECT_EQ(failed.failures, (MetricFailures{{"vmaf_yuv", "its chroma is too small"}}));
    EXPECT_EQ(failed.message, "VMAF YUV (6:1:1) failed: its chroma is too small");
}

// PSNR YUV whose Y is saved with its scores as calculated (a saved PSNR's)
// is planned as its U and V alone and made of the three as a run of all
// three planes makes it (yuv_score), its Y PSNR's; SSIM YUV, whose SSIM was
// saved without such scores (before they were saved), is calculated whole.
TEST(JobRunner, PsnrYuvTakesASavedPsnrAndCalculatesOnlyItsChroma) {
    VideoInfo source = full_hd("reference.mkv");
    VideoInfo test = full_hd("encode.mkv");
    VmafJob job;
    job.source_info = source;
    job.distorted_info = test;
    job.options.switches.set("vmaf", false);
    job.metric_keys = {"psnr", "ssim", "psnr_yuv", "ssim_yuv"};
    for (const std::string& key : job.metric_keys) {
        job.options.set_metric_enabled(key, true);
    }
    job.cached_result = result_with({{"ssim", {0, 1}}});
    FrameMetricResult psnr{"psnr", {0, 1}, {0.0, 1 / 24.0}, {40.123457F, 41.5F}, {}};
    psnr.exact = {40.1234567891, 41.5};
    job.cached_result->metric_results.add(psnr);
    job.cached_metrics = job.cached_result->metric_results;
    job.tasks = plan_tasks_of(source, test, job.options, job.metric_keys, {}, job.cached_metrics);
    ASSERT_EQ(job.tasks.size(), 1u);
    EXPECT_EQ(job.tasks[0].metric_keys, (std::vector<std::string>{"psnr_yuv_u", "psnr_yuv_v", "ssim_yuv", "ssim_yuv_y",
                                                                   "ssim_yuv_u", "ssim_yuv_v"}));

    const std::map<std::string, std::vector<double>> calculated{
        {"psnr_yuv_u", {30.2500001, 31.0}}, {"psnr_yuv_v", {35.0000004, 36.0}}, {"ssim_yuv", {0.9, 0.95}},
        {"ssim_yuv_y", {0.9, 0.95}},        {"ssim_yuv_u", {0.9, 0.95}},        {"ssim_yuv_v", {0.9, 0.95}}};
    Reported reported;
    run_jobs(
        {job}, reported.events(),
        [&](const VmafJob&, const VmafOptions& options, const ProgressCallback&, const StatusCallback&,
            const CancelToken&) {
            ComparisonResult result;
            for (const std::string& key : options.requested_metrics()) {
                const std::vector<double>& scores = calculated.at(key);
                std::vector<float> rounded;
                for (const double score : scores) {
                    rounded.push_back(static_cast<float>(score));
                }
                FrameMetricResult metric{key, {0, 1}, {0.0, 1 / 24.0}, std::move(rounded), {}};
                metric.exact = scores;
                result.metric_results.add(std::move(metric));
            }
            return result;
        },
        CancelToken());

    ASSERT_EQ(reported.finished.size(), 1u);
    const MetricResultSet& made = reported.finished.at(0).metric_results;
    ASSERT_NE(made.frame("psnr_yuv"), nullptr);
    EXPECT_EQ(made.frame("psnr_yuv")->values,
              (std::vector<float>{static_cast<float>(yuv_score("psnr_yuv", 40.1234567891, 30.2500001, 35.0000004)),
                                  static_cast<float>(yuv_score("psnr_yuv", 41.5, 31.0, 36.0))}));
    ASSERT_NE(made.frame("psnr_yuv_y"), nullptr);
    EXPECT_EQ(made.frame("psnr_yuv_y")->values, psnr.values);
    EXPECT_EQ(made.frame("ssim_yuv")->values, (std::vector<float>{0.9F, 0.95F}));
}

// A saved PSNR with its scores as calculated is kept for PSNR YUV, PSNR not
// asked for, as its Y; a rounded SSIM is not kept for SSIM YUV.
TEST(JobRunner, AYuvMetricKeepsItsSavedPlainMetricAsItsY) {
    MetricResultSet saved = result_with({{"psnr", {0, 1}}, {"ssim", {0, 1}}}).metric_results;
    FrameMetricResult psnr = *saved.frame("psnr");
    psnr.exact = {40.1234567891, 41.5};
    saved.add(psnr);
    MetricResultSet kept;
    keep_exact_lumas(kept, saved, {"psnr_yuv", "ssim_yuv"});
    EXPECT_EQ(kept.keys(), (std::vector<std::string>{"psnr_yuv_y"}));
    EXPECT_EQ(kept.frame("psnr_yuv_y")->exact, psnr.exact);
}

// A YUV metric that is calculated has its planes calculated with it, asked
// for or not, to be saved; one already saved does not bring them in.
TEST(JobRunner, PlanesAreCalculatedWithTheirMetric) {
    VideoInfo source = full_hd("reference.mkv");
    VideoInfo test = full_hd("encode.mkv");
    const VmafOptions options;
    const std::vector<std::string> asked{"psnr_yuv", "ssim_yuv"};
    std::vector<MetricTask> planned = plan_tasks_of(source, test, options, asked, {}, {});
    std::vector<std::string> keys;
    for (const MetricTask& task : planned) {
        keys.insert(keys.end(), task.metric_keys.begin(), task.metric_keys.end());
    }
    for (const char* plane : {"psnr_yuv_y", "psnr_yuv_u", "psnr_yuv_v", "ssim_yuv_y", "ssim_yuv_u", "ssim_yuv_v"}) {
        EXPECT_TRUE(std::find(keys.begin(), keys.end(), plane) != keys.end()) << plane;
    }
    planned = plan_tasks_of(source, test, options, asked, {}, saved_scores({"psnr_yuv"}));
    ASSERT_EQ(planned.size(), 1u);
    EXPECT_EQ(planned[0].metric_keys, (std::vector<std::string>{"ssim_yuv", "ssim_yuv_y", "ssim_yuv_u", "ssim_yuv_v"}));
}

// A metric that has a GPU route but runs on the CPU (set there, or the GPU
// checks found no GPU for it) is alone in its task: the first keeps the
// CPU-only metrics, each other one has a task of its own, and SSIMULACRA2
// and Butteraugli share their task, scored one at a time in it. Where the GPU
// takes them, the plan is one task, as before.
TEST(JobRunner, AMetricWithAGpuRouteOnTheCpuIsAloneInItsTask) {
    VideoInfo source = full_hd("reference.mkv");
    VideoInfo test = full_hd("encode.mkv");
    using Keys = std::vector<std::string>;
    const auto shape = [](const std::vector<MetricTask>& tasks) {
        std::vector<std::tuple<TaskKind, Keys, bool>> made;
        for (const MetricTask& task : tasks) {
            made.emplace_back(task.kind, task.metric_keys, task.heavy_cpu);
        }
        return made;
    };
    const TaskKind ffmpeg = TaskKind::ffmpeg;
    const TaskKind vship = TaskKind::vship_gpu;
    const TaskKind vship_cpu = TaskKind::direct_builtin;

    // Set to the CPU: VMAF takes VMAF YUV's U and V there with it, and CAMBI and CIEDE2000 set to the CPU too.
    VmafOptions options;
    test::put(options.devices, "vmaf", MetricDevice::cpu);
    test::put(options.devices, "cambi", MetricDevice::cpu);
    test::put(options.devices, "ciede2000", MetricDevice::cpu);
    test::put(options.devices, "psnr", MetricDevice::cpu);
    test::put(options.devices, "ssim", MetricDevice::cpu);
    EXPECT_EQ(
        shape(plan_tasks_of(source, test, options,
                            {"vmaf", "psnr", "ssim", "cambi", "ciede2000", "vmaf_yuv", "ssimulacra2", "butteraugli"},
                            {{"ssimulacra2", Device::cpu}, {"butteraugli", Device::cpu}}, {})),
        (std::vector<std::tuple<TaskKind, Keys, bool>>{
            {ffmpeg, {"vmaf", "psnr", "ssim"}, true},
            {ffmpeg, {"cambi"}, true},
            {ffmpeg, {"ciede2000"}, true},
            {ffmpeg, {"vmaf_yuv_u", "vmaf_yuv_v"}, true},
            {vship_cpu, {"ssimulacra2", "butteraugli"}, true}}));
    // CAMBI and CIEDE2000 set to the GPU with VMAF on the CPU: the engine's pass of their own all the same.
    test::put(options.devices, "cambi", MetricDevice::gpu);
    test::put(options.devices, "ciede2000", MetricDevice::gpu);
    EXPECT_EQ(shape(plan_tasks_of(source, test, options, {"vmaf", "psnr", "cambi", "ciede2000", "vmaf_yuv"}, {}, {})),
              (std::vector<std::tuple<TaskKind, Keys, bool>>{{ffmpeg, {"vmaf", "psnr"}, true},
                                                                   {ffmpeg, {"vmaf_yuv_u", "vmaf_yuv_v"}, true},
                                                                   {ffmpeg, {"cambi", "ciede2000"}, false}}));

    // VMAF on the GPU, CAMBI and MS-SSIM set to the CPU: CAMBI, the first heavy one, keeps the CPU's metrics in a
    // task beside VMAF's, MS-SSIM (never a task of its own) with it; CIEDE2000, set to the GPU, in the engine's pass.
    // On a PC whose GPU scores VMAF, said rather than checked: the check takes seconds and needs such a GPU.
    test::put(options.devices, "vmaf", MetricDevice::gpu);
    test::put(options.devices, "cambi", MetricDevice::cpu);
    test::put(options.devices, "ms_ssim", MetricDevice::cpu);
    const GpuAnswers vmaf_on_vulkan{std::nullopt, {}, GpuVmafBackend{GpuApi::vulkan, 0, "Vulkan (test)", false}};
    EXPECT_EQ(
        shape(plan_tasks(
            {source, test, options, {"vmaf", "psnr", "ms_ssim", "cambi", "ciede2000"}, {}, {}, false, vmaf_on_vulkan})),
        (std::vector<std::tuple<TaskKind, Keys, bool>>{{ffmpeg, {"psnr", "ms_ssim", "cambi"}, true},
                                                             {TaskKind::gpu_vmaf, {"vmaf"}, false},
                                                             {ffmpeg, {"ciede2000"}, false}}));
    test::put(options.devices, "cambi", MetricDevice::gpu);
    test::put(options.devices, "ms_ssim", MetricDevice::gpu);

    // Set to the GPU on a PC whose checks found no Vulkan engine and no GPU for Vship.
    const Keys asked{"psnr", "cambi", "ciede2000", "vmaf_yuv", "ssimulacra2", "butteraugli"};
    const GpuAnswers no_gpu{EnginePlace{}, {VshipBuild::fast}, std::nullopt};
    EXPECT_EQ(
        shape(plan_tasks({source, test, options, asked, {}, {}, false, no_gpu})),
        (std::vector<std::tuple<TaskKind, Keys, bool>>{{ffmpeg, {"psnr", "cambi"}, true},
                                                             {ffmpeg, {"ciede2000"}, true},
                                                             {ffmpeg, {"vmaf_yuv_u", "vmaf_yuv_v"}, true},
                                                             {vship, {"ssimulacra2", "butteraugli"}, true}}));
    // The GPU takes them: CAMBI and CIEDE2000 in the engine's pass of their own (EnginesMetricsAreAGpuPassOfTheirOwn),
    // after Vship's pass.
    EXPECT_EQ(shape(plan_tasks_of(source, test, options, asked, {}, {})),
              (std::vector<std::tuple<TaskKind, Keys, bool>>{
                  {ffmpeg, {"psnr", "vmaf_yuv_u", "vmaf_yuv_v"}, false},
                  {vship, {"ssimulacra2", "butteraugli"}, false},
                  {ffmpeg, {"cambi", "ciede2000"}, false}}));
    // VMAF sent to the CPU by a model file, VMAF on the GPU still set: CAMBI, set to the GPU, in the engine's pass;
    // set to the CPU, it is a task of its own.
    options.model = "model_path=C\\:/models/own.json";
    EXPECT_EQ(shape(plan_tasks_of(source, test, options, {"vmaf", "psnr", "cambi"}, {}, {})),
              (std::vector<std::tuple<TaskKind, Keys, bool>>{{ffmpeg, {"vmaf", "psnr"}, true},
                                                                   {ffmpeg, {"cambi"}, false}}));
    test::put(options.devices, "cambi", MetricDevice::cpu);
    EXPECT_EQ(shape(plan_tasks_of(source, test, options, {"vmaf", "psnr", "cambi"}, {}, {})),
              (std::vector<std::tuple<TaskKind, Keys, bool>>{{ffmpeg, {"vmaf", "psnr"}, true},
                                                                   {ffmpeg, {"cambi"}, true}}));
}

// CIEDE2000, CAMBI, MS-SSIM and MS-SSIM YUV, where the Vulkan engine takes them, are a GPU pass of their own, in
// the engine's lane: apart from the CPU-only metrics, and alone when asked alone. Without the engine they stay with
// the CPU-only metrics, and so do those it cannot take at a size known before the run (odd: MS-SSIM YUV, with
// MS-SSIM, and CIEDE2000).
TEST(JobRunner, EnginesMetricsAreAGpuPassOfTheirOwn) {
    VideoInfo source = full_hd("reference.mkv");
    VideoInfo test = full_hd("encode.mkv");
    using Keys = std::vector<std::string>;
    using Shape = std::vector<std::pair<Keys, bool>>;
    const auto shape = [](const std::vector<MetricTask>& tasks) {
        Shape made;
        for (const MetricTask& task : tasks) {
            EXPECT_EQ(task.kind, TaskKind::ffmpeg);
            EXPECT_FALSE(task.engine_lane && task.heavy_cpu);
            // The video's state has the engine lane's metrics on the GPU before its scorer says so.
            EXPECT_EQ(task.gpu_planned, task.engine_lane ? task.metric_keys : Keys{});
            made.emplace_back(task.metric_keys, task.engine_lane);
        }
        return made;
    };
    const auto in_registry_order = [](const Keys& keys) {
        Keys ordered;
        for (const MetricDefinition& metric : metrics()) {
            if (std::find(keys.begin(), keys.end(), metric.key) != keys.end()) {
                ordered.emplace_back(metric.key);
            }
        }
        return ordered;
    };
    VmafOptions options;
    test::put(options.devices, "vmaf", MetricDevice::gpu);
    test::put(options.devices, "psnr", MetricDevice::cpu);
    options.crop_mode = CropMode::none;
    const Keys asked{"psnr", "ms_ssim", "cambi", "ciede2000"};
    EXPECT_EQ(shape(plan_tasks_of(source, test, options, asked, {}, {})),
              (Shape{{{"psnr"}, false}, {in_registry_order({"ms_ssim", "cambi", "ciede2000"}), true}}));
    EXPECT_EQ(shape(plan_tasks_of(source, test, options, {"ms_ssim"}, {}, {})), (Shape{{{"ms_ssim"}, true}}));
    // VMAF YUV's U and V, which follow VMAF's place, the engine: planned for the GPU too.
    const std::vector<MetricTask> chroma =
        plan_tasks_of(source, test, options, {"psnr", "vmaf_yuv_u", "vmaf_yuv_v"}, {}, {});
    ASSERT_EQ(chroma.size(), 1u);
    EXPECT_EQ(chroma[0].gpu_planned, (Keys{"vmaf_yuv_u", "vmaf_yuv_v"}));
    EXPECT_TRUE(chroma[0].reserves_gpu());
    EXPECT_EQ(arrange_gpu_tasks(chroma, false, 3840, 2160).front().gpu_cost.weight, 5);
    const auto hdr = plan_tasks_of(source, test, options, {"vmaf_hdr", "psnr"}, {}, {});
    ASSERT_EQ(hdr.size(), 1u);
    EXPECT_TRUE(hdr.front().reserves_gpu());
    const auto planned = arrange_gpu_tasks(hdr, false, 3840, 2160, 24, true);
    EXPECT_EQ(planned.front().gpu_cost.memory_mb,
              gpu_task_cost(false, {"vmaf_hdr"}, 3840, 2160, false, 24, true).memory_mb);
    test::put(options.devices, "vmaf", MetricDevice::cpu);
    EXPECT_FALSE(plan_tasks_of(source, test, options, {"vmaf_hdr"}, {}, {}).front().reserves_gpu());
    test::put(options.devices, "vmaf", MetricDevice::gpu);
    // No engine: on the CPU, as before (AMetricWithAGpuRouteOnTheCpuIsAloneInItsTask).
    for (const MetricTask& task :
         plan_tasks({source, test, options, asked, {}, {}, false, GpuAnswers{EnginePlace{}, {}, std::nullopt}})) {
        EXPECT_FALSE(task.engine_lane);
    }
    // An odd size goes as an even one, the metrics of the chroma too.
    source.width = test.width = 1919;
    EXPECT_EQ(shape(plan_tasks_of(source, test, options, asked, {}, {})),
              (Shape{{{"psnr"}, false}, {in_registry_order({"ms_ssim", "cambi", "ciede2000"}), true}}));
}

// A metric set to the GPU that the engine will not take, known before the run (CAMBI of an 8-bit encode of a 10-bit
// source: its enc_bitdepth), stays with the CPU-only metrics and makes their task heavy,
// as when it is set to the CPU: libvmaf calculates it on the CPU, and in the engine's lane it would hold the GPU.
TEST(JobRunner, AMetricTheEngineRefusesIsAHeavyCpuMetric) {
    VideoInfo source = full_hd("reference.mkv", "yuv420p10le");
    VideoInfo test = full_hd("encode.mkv", "yuv420p10le");
    using Keys = std::vector<std::string>;
    using Shape = std::vector<std::tuple<Keys, bool, bool>>;  // keys, engine lane, heavy
    const auto shape = [](const std::vector<MetricTask>& tasks) {
        Shape made;
        for (const MetricTask& task : tasks) {
            made.emplace_back(task.metric_keys, task.engine_lane, task.heavy_cpu);
        }
        return made;
    };
    VmafOptions options;
    test::put(options.devices, "psnr", MetricDevice::cpu);
    options.crop_mode = CropMode::none;
    const Keys asked{"psnr", "cambi", "ciede2000"};
    EXPECT_EQ(shape(plan_tasks_of(source, test, options, asked, {}, {})),
              (Shape{{{"psnr"}, false, false}, {{"cambi", "ciede2000"}, true, false}}));
    test.pix_fmt = "yuv420p";
    EXPECT_EQ(shape(plan_tasks_of(source, test, options, asked, {}, {})),
              (Shape{{{"psnr", "cambi"}, false, true}, {{"ciede2000"}, true, false}}));
}

// VMAF's pass on the GPU takes the fast metrics of the CPU along (share_decode), never a slow one: MS-SSIM, CAMBI and
// CIEDE2000 on the CPU, set there or refused by the engine, have tasks of the CPU's with their own decoders, and the
// GPU's passes do not go at their pace.
TEST(JobRunner, ASlowCpuMetricNeverJoinsVmafsPass) {
    const VideoInfo source = full_hd("reference.mkv", "yuv420p10le");
    VideoInfo test = full_hd("encode.mkv", "yuv420p10le");
    using Keys = std::vector<std::string>;
    using Shape = std::vector<std::tuple<TaskKind, Keys, Keys, bool>>;  // kind, metrics, those beside, heavy
    VmafOptions options;
    options.crop_mode = CropMode::none;
    test::put(options.devices, "vmaf", MetricDevice::gpu);
    GpuAnswers gpu{std::nullopt, {}, GpuVmafBackend{GpuApi::vulkan, 0, "Vulkan (test)", false}};
    const auto planned = [&](const Keys& asked) {
        Shape made;
        for (const MetricTask& task : plan_tasks({.source = source,
                                                  .test = test,
                                                  .options = options,
                                                  .metric_keys = asked,
                                                  .metric_backends = {},
                                                  .saved = {},
                                                  .share_decode = true,
                                                  .gpu = gpu})) {
            made.emplace_back(task.kind, task.metric_keys, task.beside_vmaf, task.heavy_cpu);
        }
        return made;
    };
    const TaskKind ffmpeg = TaskKind::ffmpeg;
    const TaskKind vmaf = TaskKind::gpu_vmaf;

    for (const char* const key : {"ms_ssim", "cambi", "ciede2000", "psnr", "ssim", "xpsnr"}) {
        test::put(options.devices, key, MetricDevice::cpu);
    }
    EXPECT_EQ(planned({"vmaf", "psnr", "ms_ssim", "cambi", "ciede2000"}),
              (Shape{{ffmpeg, {"ms_ssim", "cambi"}, {}, true},
                     {ffmpeg, {"ciede2000"}, {}, true},
                     {vmaf, {"vmaf", "psnr"}, {"psnr"}, false}}));
    EXPECT_EQ(planned({"vmaf", "ms_ssim"}), (Shape{{ffmpeg, {"ms_ssim"}, {}, false}, {vmaf, {"vmaf"}, {}, false}}));
    // XPSNR needs the intervening frames even when CIEDE2000 and VMAF use a sample.
    options.n_subsample = 2;
    EXPECT_EQ(planned({"vmaf", "xpsnr", "ciede2000"}),
              (Shape{{ffmpeg, {"ciede2000"}, {}, true}, {ffmpeg, {"xpsnr"}, {}, false},
                     {vmaf, {"vmaf"}, {}, false}}));
    EXPECT_EQ(planned({"psnr", "xpsnr"}), (Shape{{ffmpeg, {"psnr", "xpsnr"}, {}, false}}));
    EXPECT_EQ(planned({"vmaf", "xpsnr"}), (Shape{{vmaf, {"vmaf", "xpsnr"}, {"xpsnr"}, false}}));
    EXPECT_EQ(planned({"vmaf", "psnr", "ssim", "xpsnr"}),
              (Shape{{vmaf, {"vmaf", "psnr", "ssim", "xpsnr"}, {"psnr", "ssim", "xpsnr"}, false}}));
    options.n_subsample = 1;

    // Set to the GPU, and CAMBI refused by the engine: an 8-bit encode of a 10-bit source.
    for (const char* const key : {"ms_ssim", "cambi", "ciede2000"}) {
        test::put(options.devices, key, MetricDevice::gpu);
    }
    EXPECT_EQ(planned({"vmaf", "psnr", "cambi"}),
              (Shape{{vmaf, {"vmaf", "psnr"}, {"psnr"}, false}, {ffmpeg, {"cambi"}, {}, false}}));
    test.pix_fmt = "yuv420p";
    EXPECT_EQ(planned({"vmaf", "psnr", "cambi"}),
              (Shape{{ffmpeg, {"cambi"}, {}, true}, {vmaf, {"vmaf", "psnr"}, {"psnr"}, false}}));
}

// The engine's pass waits in the GPU's queue: it runs on the GPU's lane, after VMAF's pass and never beside it, and
// the CPU's task on a lane of its own.
TEST(JobRunner, TheEnginesPassRunsOnTheGpusLane) {
    std::vector<MetricTask> tasks{
        {TaskKind::ffmpeg, {"psnr"}}, {TaskKind::gpu_vmaf, {"vmaf"}}, {TaskKind::ffmpeg, {"ms_ssim"}}};
    tasks[2].engine_lane = true;
    std::mutex mutex;
    std::map<std::string, std::thread::id> lane_of;
    Reported reported;
    run_jobs(
        {job_of(tasks)}, reported.events(),
        [&](const VmafJob&, const VmafOptions& options, const ProgressCallback&, const StatusCallback&,
            const CancelToken&) {
            const std::string key = options.requested_metrics().front();
            {
                const std::lock_guard lock(mutex);
                lane_of[key] = std::this_thread::get_id();
            }
            return result_with({{key, {0}}});
        },
        CancelToken());

    ASSERT_EQ(lane_of.size(), 3u);
    EXPECT_EQ(lane_of["ms_ssim"], lane_of["vmaf"]);
    EXPECT_NE(lane_of["psnr"], lane_of["vmaf"]);
    ASSERT_EQ(reported.finished.size(), 1u);
    EXPECT_EQ(reported.finished.at(0).metric_results.keys(), (std::vector<std::string>{"psnr", "vmaf", "ms_ssim"}));
}

// A video's tasks with a metric that has a GPU route on the CPU (heavy_cpu)
// run one at a time, in either queue; a light one runs beside them. A heavy
// one in the GPU's queue (as Vship's is without a GPU for it) keeps the CPU's
// heavy task waiting, and the CPU's lane takes the light task meanwhile, so
// the GPU's task meets the light one (or, if the CPU's heavy task starts
// first, the GPU's waits for it and then meets the light one).
TEST(JobRunner, AVideosHeavyTasksRunOneAtATime) {
    std::vector<MetricTask> tasks{
        {TaskKind::gpu_vmaf, {"vmaf"}}, {TaskKind::ffmpeg, {"cambi"}}, {TaskKind::ffmpeg, {"psnr"}}};
    tasks[0].heavy_cpu = true;
    tasks[1].heavy_cpu = true;
    const VmafJob job = job_of(tasks);
    Meeting heavy_and_light(2);
    std::mutex mutex;
    int heavy_running = 0;
    int most_heavy = 0;
    bool met = true;
    std::vector<int> threads;
    Reported reported;
    run_jobs(
        {job}, reported.events(),
        [&](const VmafJob&, const VmafOptions& options, const ProgressCallback&, const StatusCallback&,
            const CancelToken&) {
            const std::vector<std::string> keys = options.requested_metrics();
            const bool heavy = keys.front() != "psnr";
            {
                const std::lock_guard lock(mutex);
                heavy_running += heavy ? 1 : 0;
                most_heavy = std::max(most_heavy, heavy_running);
                threads.push_back(options.n_threads);
            }
            const bool first = keys.front() == "vmaf";
            const bool together = (!first && heavy) || heavy_and_light.arrive_and_wait();
            const std::lock_guard lock(mutex);
            met = met && together;
            heavy_running -= heavy ? 1 : 0;
            return result_with({{keys.front(), {0}}});
        },
        CancelToken());

    EXPECT_TRUE(met);
    EXPECT_EQ(most_heavy, 1);
    EXPECT_EQ(threads, (std::vector<int>{0, 0, 0}));  // "Auto": every core, one CPU task at a time
    ASSERT_EQ(reported.finished.size(), 1u);
    EXPECT_EQ(reported.finished.at(0).metric_results.keys(), (std::vector<std::string>{"vmaf", "cambi", "psnr"}));
}

// The CPU's task says why a failed check of the GPU sent metrics to it, of
// those it calculates only: one note for each reason, with its metrics.
TEST(JobRunner, AFallbackNoteNamesOnlyTheMetricsCalculated) {
    const std::vector<std::pair<std::string, std::string>> failures{
        {"vmaf", "no Vulkan device"}, {"vmaf_neg", "no Vulkan device"}, {"vmaf_v1", "out of memory"}};
    EXPECT_EQ(fallback_notes(failures, {"vmaf_neg", "vmaf_v1", "psnr"}),
              (std::vector<FallbackNote>{
                  {"gpu_fallback",
                   "The GPU check failed (no Vulkan device); calculating VMAF NEG on the CPU",
                   {Backup::cpu_without_gpu, {"vmaf_neg"}, "no Vulkan device"}},
                  {"gpu_fallback",
                   "The GPU check failed (out of memory); calculating VMAF v1 on the CPU",
                   {Backup::cpu_without_gpu, {"vmaf_v1"}, "out of memory"}}}));
    EXPECT_TRUE(fallback_notes(failures, {"psnr"}).empty());
}

// Backfill the chosen metrics and their model metadata only. Keep sampled PSNR alongside full XPSNR.
TEST(JobRunner, AMetricCalculatedAloneJoinsTheSavedScores) {
    VmafJob neg = job_of({{TaskKind::ffmpeg, {"vmaf_neg"}}});
    neg.metric_keys = {"vmaf", "vmaf_neg", "vmaf_v1", "vmaf_hdr"};
    neg.cached_result = result_with(
        {{"vmaf", {0, 1}}, {"vmaf_v1", {0, 1}}, {"vmaf_hdr", {0, 1}}, {"ssim", {0, 1}}}, "version=vmaf_4k_v0.6.1");
    neg.cached_result->model_v1 = "vmaf_v1_4k";
    neg.cached_result->model_choice_v1 = "4k";
    neg.cached_result->model_hdr = "hdr_vmaf_3d0h";
    neg.cached_result->model_choice_hdr = "hdr_vmaf_3d0h";
    neg.cached_metrics = neg.cached_result->metric_results;
    neg.cached_metrics.remove("ssim");
    VmafJob xpsnr = job_of({{TaskKind::ffmpeg, {"xpsnr"}}}, 2);
    xpsnr.metric_keys = {"psnr", "xpsnr"};
    xpsnr.cached_result = result_with({{"psnr", {0, 2, 4}}});
    xpsnr.cached_metrics = xpsnr.cached_result->metric_results;
    Reported reported;
    run_jobs(
        {neg, xpsnr}, reported.events(),
        [](const VmafJob& job, const VmafOptions&, const ProgressCallback&, const StatusCallback&, const CancelToken&) {
            return job.metric_keys.front() == "vmaf" ? result_with({{"vmaf_neg", {0, 1}}})
                                                     : result_with({{"xpsnr", {0, 1, 2, 3, 4}}});
        },
        CancelToken());

    ASSERT_EQ(reported.finished.size(), 2u);
    const ComparisonResult& with_neg = reported.finished.at(0);
    EXPECT_EQ(with_neg.model, "version=vmaf_4k_v0.6.1");
    EXPECT_EQ(with_neg.model_v1, "vmaf_v1_4k");
    EXPECT_EQ(with_neg.model_choice_v1, std::optional<std::string>("4k"));
    EXPECT_EQ(with_neg.model_hdr, "hdr_vmaf_3d0h");
    EXPECT_EQ(with_neg.model_choice_hdr, neg.cached_result->model_choice_hdr);
    EXPECT_FALSE(with_neg.has_metric("ssim"));
    for (const auto& key : neg.metric_keys) {
        ASSERT_TRUE(with_neg.metric_results.frame(key)) << key;
        EXPECT_EQ(with_neg.metric_results.frame(key)->values, (std::vector<float>{0.0F, 1.0F})) << key;
    }
    const ComparisonResult& with_xpsnr = reported.finished.at(1);
    ASSERT_TRUE(with_xpsnr.metric_results.frame("xpsnr"));
    EXPECT_EQ(with_xpsnr.metric_results.frame("xpsnr")->frame, (std::vector<int>{0, 1, 2, 3, 4}));
    EXPECT_EQ(with_xpsnr.metric_results.frame("psnr")->frame, (std::vector<int>{0, 2, 4}));
}

// The saved scores a run keeps fill in its result where it calculates none,
// with the saved VMAF's model; a score it calculates replaces the saved one.
TEST(JobRunner, SavedScoresFillInWhatTheRunDoesNotCalculate) {
    // The first video's VMAF is saved and not calculated; the second's is
    // calculated again with its PSNR (VMAF on the CPU), as a run planned
    // otherwise would.
    std::vector<VmafJob> jobs{job_of({{TaskKind::ffmpeg, {"psnr"}}}), job_of({{TaskKind::ffmpeg, {"vmaf", "psnr"}}})};
    for (VmafJob& job : jobs) {
        job.metric_keys = {"vmaf", "psnr", "ssimulacra2"};
        job.cached_result = result_with({{"vmaf", {0, 1}}, {"ssimulacra2", {0, 1}}}, "version=vmaf_4k_v0.6.1");
        job.cached_metrics = job.cached_result->metric_results;
    }
    Reported reported;
    run_jobs(
        jobs, reported.events(),
        [](const VmafJob&, const VmafOptions& options, const ProgressCallback&, const StatusCallback&,
           const CancelToken&) {
            if (!options.switches.on("vmaf")) {
                return result_with({{"psnr", {0, 1}}});
            }
            ComparisonResult result = result_with({{"psnr", {0, 1}}}, "version=vmaf_v0.6.1");
            result.metric_results.add(FrameMetricResult{"vmaf", {0, 1}, {0.0, 1 / 24.0}, {80.0F, 90.0F}, {}});
            return result;
        },
        CancelToken());

    ASSERT_EQ(reported.finished.size(), 2u);
    for (const auto& [index, result] : reported.finished) {
        for (const std::string key : {"vmaf", "psnr", "ssimulacra2"}) {
            EXPECT_TRUE(result.has_metric(key)) << index << " " << key;
        }
    }
    const ComparisonResult& kept = reported.finished.at(0);
    EXPECT_EQ(kept.model, "version=vmaf_4k_v0.6.1");
    EXPECT_EQ(kept.metric_results.frame("vmaf")->values, (std::vector<float>{0.0F, 1.0F}));
    const ComparisonResult& replaced = reported.finished.at(1);
    EXPECT_EQ(replaced.model, "version=vmaf_v0.6.1");
    EXPECT_EQ(replaced.metric_results.frame("vmaf")->values, (std::vector<float>{80.0F, 90.0F}));
}

// Cancelled before it calculated anything, a video is cancelled, whatever of
// it is saved.
TEST(JobRunner, AVideoCancelledBeforeAnyScoreIsCancelledWhateverIsSaved) {
    VmafJob job = job_of({{TaskKind::ffmpeg, {"psnr"}}});
    job.metric_keys = {"vmaf", "psnr"};
    job.cached_result = result_with({{"vmaf", {0, 1}}}, "version=vmaf_v0.6.1");
    job.cached_metrics = job.cached_result->metric_results;
    const std::vector<VmafJob> jobs{job};
    CancelToken cancel;
    Reported reported;
    run_jobs(
        jobs, reported.events(),
        [&cancel](const VmafJob&, const VmafOptions&, const ProgressCallback&, const StatusCallback&,
                  const CancelToken&) -> ComparisonResult {
            cancel.cancel();
            throw Cancelled();
        },
        cancel);

    EXPECT_TRUE(reported.finished.empty());
    EXPECT_TRUE(reported.partial.empty());
    EXPECT_TRUE(reported.failed.empty());
    EXPECT_EQ(reported.cancelled, 1);
}

// What a run calculates names CIEDE2000, CAMBI, MS-SSIM and VMAF YUV's U and V as the
// GPU's where it may take them, not as CPU metrics the line then calls GPU
// metrics: each where it is set to the GPU, whatever VMAF's place. Once VMAF's
// backend is known, U and V only on the Vulkan engine's.
TEST(JobRunner, CpuMetricsTheGpuMayTakeAreNamedSo) {
    const std::vector<std::string> keys{"psnr", "cambi", "ciede2000"};
    VmafOptions gpu;  // CAMBI/CIEDE2000/MS-SSIM on GPU; PSNR/SSIM kept on CPU here to test mixed CPU+GPU text
    test::put(gpu.devices, "psnr", MetricDevice::cpu);
    test::put(gpu.devices, "ssim", MetricDevice::cpu);
    VmafOptions cpu;
    for (const char* const key : {"psnr", "ssim", "cambi", "ciede2000", "ms_ssim"}) {
        test::put(cpu.devices, key, MetricDevice::cpu);
    }
    EXPECT_EQ(cpu_metrics_text(keys, gpu), "PSNR; CAMBI and CIEDE2000 (\xCE\x94" "E) on the GPU where it can");
    EXPECT_EQ(cpu_metrics_text({"ciede2000"}, gpu), "CIEDE2000 (\xCE\x94" "E) on the GPU where it can");
    EXPECT_EQ(cpu_metrics_text(keys, cpu), "PSNR, CAMBI, CIEDE2000 (\xCE\x94" "E)");
    VmafOptions cambi_cpu = gpu;
    test::put(cambi_cpu.devices, "cambi", MetricDevice::cpu);
    EXPECT_EQ(cpu_metrics_text(keys, cambi_cpu), "PSNR, CAMBI; CIEDE2000 (\xCE\x94" "E) on the GPU where it can");
    EXPECT_EQ(cpu_metrics_text({"psnr", "ssim"}, gpu), "PSNR, SSIM");
    EXPECT_EQ(cpu_metrics_text({"psnr", "ssim"}, VmafOptions{}), "PSNR and SSIM on the GPU where it can");
    EXPECT_EQ(cpu_metrics_text({"psnr", "ms_ssim"}, gpu), "PSNR; MS-SSIM on the GPU where it can");
    EXPECT_EQ(cpu_metrics_text({"psnr", "ms_ssim"}, cpu), "PSNR, MS-SSIM");
    const std::vector<std::string> chroma{"psnr", "vmaf_yuv_u", "vmaf_yuv_v"};
    EXPECT_EQ(cpu_metrics_text(chroma, gpu), "PSNR; VMAF U and VMAF V on the GPU where it can");
    EXPECT_EQ(cpu_metrics_text(chroma, may_run_on_gpu(chroma, true, false, {"psnr"})), "PSNR, VMAF U, VMAF V");
    EXPECT_EQ(cpu_metrics_text({"psnr", "vmaf_yuv"}, gpu), "PSNR; VMAF YUV (6:1:1) on the GPU where it can");
    // HDR VMAF's features may go to the GPU in the CPU's task too (hdr_plan).
    EXPECT_EQ(cpu_metrics_text({"vmaf_hdr", "psnr", "cambi"}, gpu),
              "PSNR; HDR VMAF and CAMBI on the GPU where it can");
}

// A standby CPU fallback task (e.g. structural metrics dropped from a GPU pass) must
// still run when every initially-active task belongs to the GPU pool.
TEST(JobRunner, StandbyCpuFallbackRunsWhenOnlyGpuTaskStarts) {
    VmafJob job = job_of({MetricTask{TaskKind::gpu_vmaf, {"vmaf"}}});
    job.metric_keys.push_back("3ssim");
    job.tasks[0].metric_keys.push_back("3ssim");
    job.tasks[0].structural_beside = {"3ssim"};
    job.tasks[0].hosts_side_scorers = true;
    MetricTask fallback{TaskKind::direct_builtin, {}};
    fallback.stands_by_for = {"3ssim"};
    job.tasks.push_back(fallback);
    const std::vector<VmafJob> jobs{job};
    std::vector<std::vector<std::string>> perceptual_asked;
    Reported reported;
    run_jobs(
        jobs, reported.events(),
        [](const VmafJob&, const VmafOptions&, const ProgressCallback&, const StatusCallback&, const CancelToken&) {
            // Return VMAF without 3ssim so JobRun wakes the standby CPU fallback task.
            return result_with({{"vmaf", {0, 1}}}, "version=vmaf_v0.6.1");
        },
        [&](const VmafJob&, const std::vector<std::string>& keys, bool, const DirectTaskHooks&,
            const CancelToken&) {
            perceptual_asked.push_back(keys);
            return output_with({{"3ssim", {0, 1}}});
        },
        true, gpu_pass_capacity, CancelToken());

    EXPECT_EQ(perceptual_asked, (std::vector<std::vector<std::string>>{{"3ssim"}}));
    ASSERT_EQ(reported.finished.size(), 1u);
    EXPECT_TRUE(reported.finished.at(0).has_metric("vmaf"));
    EXPECT_TRUE(reported.finished.at(0).has_metric("3ssim"));
}

// Pure standby helpers peel off the largest-VRAM standby task first and promote
// only standby tasks that received metrics.
TEST(JobStandby, DropsLargestVramStandbyAndPromotesReadyTasks) {
    MetricTask host{TaskKind::gpu_vmaf, {"vmaf", "ssimulacra2", "3ssim"}};
    host.hosts_side_scorers = true;
    host.vship_beside = {"ssimulacra2"};
    host.structural_beside = {"3ssim"};
    host.gpu_cost = {.weight = 100, .memory_mb = 3000};

    MetricTask small_standby{TaskKind::direct_builtin, {}};
    small_standby.stands_by_for = {"3ssim"};
    small_standby.memory_beside_mb = 120;

    MetricTask big_standby{TaskKind::vship_gpu, {}};
    big_standby.stands_by_for = {"ssimulacra2"};
    big_standby.memory_beside_mb = 1400;

    std::vector<MetricTask> plan{host, small_standby, big_standby};
    ASSERT_EQ(job_parts::next_standby_to_drop(plan, 0, 2000), std::optional<std::size_t>{2});
    job_parts::transfer_keys_to_standby(plan, 0, 2, plan[2].stands_by_for);
    EXPECT_EQ(plan[0].gpu_cost.memory_mb, 1600);
    EXPECT_EQ(plan[0].metric_keys, (std::vector<std::string>{"vmaf", "3ssim"}));
    EXPECT_TRUE(plan[0].vship_beside.empty());
    EXPECT_EQ(job_parts::next_standby_to_drop(plan, 0, 2000), std::nullopt);

    const std::vector<std::size_t> promoted = job_parts::promote_ready_standby(plan);
    EXPECT_EQ(promoted, (std::vector<std::size_t>{2}));
    EXPECT_FALSE(plan[2].stands_by());
    EXPECT_TRUE(plan[1].stands_by());
}

}  // namespace
}  // namespace vml
