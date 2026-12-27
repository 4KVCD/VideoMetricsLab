// Scheduler contracts with in-memory videos, fake scorers and explicit synchronization between worker lanes.
#include "../device_groups.h"
#include "vml/job_runner.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <future>
#include <map>
#include <mutex>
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

using Keys = std::vector<std::string>;
using Tasks = std::vector<MetricTask>;

// A 1080p video.
VideoInfo full_hd(const std::string& path, const std::string& pix_fmt = "yuv420p") {
    VideoInfo info = test::video(1920, 1080, path);
    info.pix_fmt = pix_fmt;
    return info;
}

std::vector<int> frame_indices(int first, int end, int step = 1) {
    std::vector<int> indices;
    for (int frame = first; frame < end; frame += step) indices.push_back(frame);
    return indices;
}

ComparisonResult two_frames(const Keys& keys) {
    std::vector<std::pair<std::string, std::vector<int>>> scores;
    for (const auto& key : keys) {
        scores.emplace_back(key, std::vector<int>{0, 1});
    }
    return result_with(scores);
}

MetricResultSet saved_scores(const Keys& keys) {
    return two_frames(keys).metric_results;
}

void on_cpu(VmafOptions& options, const Keys& keys) {
    for (const auto& key : keys) {
        test::put(options.devices, key, MetricDevice::cpu);
    }
}

VmafJob with_direct(VmafJob job, TaskKind kind, const Keys& keys) {
    append(job.metric_keys, keys);
    job.tasks.push_back({kind, keys});
    return job;
}

ComparisonResult no_ffmpeg(const VmafJob&, const VmafOptions&, const ProgressCallback&, const StatusCallback&,
                           const CancelToken&) {
    throw std::logic_error("no FFmpeg task");
}

ComparisonResult score_vmaf(const VmafJob&, const VmafOptions&, const ProgressCallback&, const StatusCallback&,
                            const CancelToken&) {
    return result_with({{"vmaf", {0, 1}}});
}

// A one-way signal between lanes. A broken scheduler should fail a check instead of hanging the suite.
class Signal {
public:
    void send() { std::call_once(once_, [this] { sent_.set_value(); }); }
    bool wait() const { return ready_.wait_for(std::chrono::seconds(30)) == std::future_status::ready; }

private:
    std::once_flag once_;
    std::promise<void> sent_;
    std::shared_future<void> ready_ = sent_.get_future().share();
};

// A video's PSNR and XPSNR on the CPU, and its VMAF on the GPU.
VmafJob cpu_and_gpu(int subsample = 1) {
    return job_of({{TaskKind::ffmpeg, {"psnr", "xpsnr"}}, {TaskKind::gpu_vmaf, {"vmaf"}}}, subsample);
}

// Two calls must overlap. Wait only for the other caller, with a guard for a deadlocked scheduler.
class Meeting {
public:
    bool arrive_and_wait() {
        if (++arrived_ == 2) both_.send();
        return both_.wait();
    }

private:
    std::atomic<int> arrived_{0};
    Signal both_;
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
    Keys withdrawn;
    int updates = 0;
    int cancelled = 0;

    RunEvents events(test::StateWatcher watch = {}) {
        RunEvents events;
        test::hold_to_the_rules(events, std::move(watch));
        events.scores_withdrawn = [this](std::size_t, const MetricResultSet& scores) {
            const std::lock_guard lock(mutex);
            append(withdrawn, scores.keys());
        };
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

TEST(JobRunner, RunRecordsKeepTheirTaskAndDeviceNames) {
    EXPECT_EQ(task_kind_text(TaskKind::ffmpeg), "ffmpeg");
    EXPECT_EQ(task_kind_text(TaskKind::gpu_vmaf), "vmaf_gpu");
    EXPECT_EQ(task_kind_text(TaskKind::vship_gpu), "perceptual");
    EXPECT_EQ(task_kind_text(TaskKind::direct_builtin), "perceptual_cpu");
    EXPECT_EQ(device_text(Device::cpu), "cpu");
    EXPECT_EQ(device_text(Device::gpu), "gpu");
    const MetricBackends backends{{"butteraugli", Device::gpu}, {"ssimulacra2", Device::cpu}};
    EXPECT_EQ(nlohmann::json(backends).dump(), R"({"butteraugli":"gpu","ssimulacra2":"cpu"})");
    EXPECT_EQ(nlohmann::json::parse(R"({"butteraugli":"gpu","ssimulacra2":"cpu"})").get<MetricBackends>(),
              backends);
    EXPECT_EQ(device_named("GPU"), std::nullopt);
    EXPECT_THROW(nlohmann::json("unknown").get<Device>(), std::invalid_argument);
}

TEST(JobRunner, SharedAndSeparateDecodesReportTheSameThreeMetrics) {
    const Keys requested{"vmaf", "psnr", "xpsnr"};
    for (const bool shared : {false, true}) {
        SCOPED_TRACE(shared ? "shared GPU decode" : "two independent lanes");
        MetricTask gpu{TaskKind::gpu_vmaf, requested};
        gpu.beside_vmaf = {"psnr", "xpsnr"};
        const auto job = shared ? job_of({gpu}) : cpu_and_gpu(2);
        Meeting both;
        std::mutex mutex;
        std::vector<Keys> asked;
        std::set<std::string> said;
        Reported reported;
        auto events = reported.events([&](std::size_t, const VideoState& state) {
            if (shared) said.insert(test::said_of(state));
        });
        run_jobs(
            {job}, events,
            [&](const VmafJob&, const VmafOptions& options, const ProgressCallback& progress, const StatusCallback&,
                const CancelToken&) {
                if (shared) {
                    asked.push_back(options.requested_metrics());
                    progress(5, 10);
                    return result_with({{"psnr", {0, 1}}, {"xpsnr", {0, 1}}, {"vmaf", {0, 1}}}, "version=vmaf_v0.6.1");
                }
                EXPECT_TRUE(both.arrive_and_wait());
                EXPECT_TRUE(options.devices.on_gpu("vmaf"));
                const std::lock_guard lock(mutex);
                asked.push_back(options.requested_metrics());
                if (options.switches.on("vmaf")) return result_with({{"vmaf", {0, 2, 4}}}, "version=vmaf_v0.6.1");
                // XPSNR always scores every frame.
                return result_with({{"psnr", {0, 2, 4}}, {"xpsnr", {0, 1, 2, 3, 4, 5}}});
            },
            CancelToken());

        ASSERT_EQ(reported.finished.size(), 1u);
        const auto& result = reported.finished.at(0);
        EXPECT_EQ(result.model, "version=vmaf_v0.6.1");
        EXPECT_EQ(reported.started, std::vector<std::size_t>{0});
        if (shared) {
            EXPECT_EQ(asked, std::vector<Keys>{requested});
            EXPECT_TRUE(said.contains("runs | CPU metrics: PSNR, XPSNR   50.0% | GPU metrics: VMAF v0.6.1   50.0%"))
                << testing::PrintToString(said);
        } else {
            std::sort(asked.begin(), asked.end());
            EXPECT_EQ(asked, (std::vector<Keys>{{"psnr", "xpsnr"}, {"vmaf"}}));
            EXPECT_EQ(reported.updates, 1);
        }
        for (const auto& key : requested) {
            ASSERT_TRUE(result.has_metric(key)) << key;
            const auto* scores = result.metric_results.frame(key);
            ASSERT_NE(scores, nullptr) << key;
            const int step = shared || key == "xpsnr" ? 1 : 2;
            EXPECT_EQ(scores->frame, frame_indices(0, shared ? 2 : 6, step)) << key;
        }
    }
}

TEST(JobRunner, PassStateTracksDecoderChangesAndProgressPastTheEstimate) {
    auto job = job_of({{TaskKind::ffmpeg, {"psnr"}}});
    job.source_info.codec_name = "vvc";
    job.distorted_info.codec_name = "h264";
    Reported reported;
    std::vector<std::optional<HardwareDecoding>> shown;
    PassState running;
    auto events = reported.events([&](std::size_t, const VideoState& state) {
        const auto& pass = state.passes.at(0);
        shown.push_back(pass.decoding);
        if (pass.phase == PassPhase::playing) running = pass;
    });
    std::size_t before_statuses = 0;
    run_jobs(
        {job}, events,
        [&](const VmafJob&, const VmafOptions&, const ProgressCallback& progress, const StatusCallback& on_status,
            const CancelToken&) {
            before_statuses = shown.size();
            RunStatus planned{"Running", StatusKind::step};
            planned.decoding = HardwareDecoding{};
            on_status(planned);
            on_status({"VVC decoded on the GPU by vvdec-vulkan", StatusKind::vvdec_used});
            on_status({"it refused", StatusKind::vvdec_off});
            progress(9, 10);
            progress(12, 10);
            return two_frames({"psnr"});
        },
        CancelToken());

    ASSERT_GE(shown.size(), before_statuses + 3);
    EXPECT_EQ(shown.at(before_statuses), HardwareDecoding{});
    EXPECT_EQ(shown.at(before_statuses + 1), (HardwareDecoding{std::string(vvdec_decoder), std::nullopt}));
    EXPECT_EQ(shown.at(before_statuses + 2), HardwareDecoding{});
    EXPECT_EQ(running.frames, 12);
    EXPECT_EQ(running.length, 10);
    EXPECT_TRUE(running.past_length);
}

TEST(JobRunner, TaskFailuresPreserveOtherScoresAndReportTheRightVideoCause) {
    const std::vector<VmafJob> jobs(8, cpu_and_gpu());
    const std::string short_video = "Only 120 of the 1440 frames expected could be compared";
    Reported reported;
    run_jobs(
        jobs, reported.events(),
        [&](const VmafJob& job, const VmafOptions& options, const ProgressCallback&, const StatusCallback&,
            const CancelToken&) -> ComparisonResult {
            const auto index = &job - jobs.data();
            switch (index) {
            case 0:  // Partial failure.
            case 1:  // Both tasks fail.
                if (options.switches.on("vmaf")) {
                    throw VmafRunError("Vulkan ran out of memory.", "the end of its output");
                }
                if (index == 1) throw VmafRunError("FFmpeg could not decode it.");
                return two_frames({"psnr", "xpsnr"});
            case 2: throw VmafCutShortError(short_video);
            case 3: throw ComparisonCutShortError(short_video);
            case 4: throw FilmGrainRefusal("VideoMetricsLab could not decode its pictures: bad slice", true);
            case 5: throw FilmGrainRefusal("VideoMetricsLab's decoder does not decode it: 12 bits");
            case 6: throw VmafRunError("FFmpeg exited with code 1", "Error while decoding stream");
            default:  // A short stream takes precedence over a missing log in either order.
                if (options.switches.on("vmaf")) throw VmafCutShortError(short_video);
                throw VmafRunError("FFmpeg finished but no metric log was produced.");
            }
        },
        CancelToken());

    ASSERT_EQ(reported.partial.size(), 1u);
    const Reported::Partial& first = reported.partial.at(0);
    EXPECT_TRUE(first.result.has_metric("psnr"));
    EXPECT_FALSE(first.result.has_metric("vmaf"));
    EXPECT_EQ(first.message, "VMAF v0.6.1 failed: Vulkan ran out of memory.");
    EXPECT_EQ(first.stderr_tail, "the end of its output");
    EXPECT_EQ(first.failures, (MetricFailures{{"vmaf", "Vulkan ran out of memory."}}));
    ASSERT_EQ(reported.failed.size(), 7u);
    const std::string& second = reported.failed.at(1);
    EXPECT_TRUE(second == "Vulkan ran out of memory." || second == "FFmpeg could not decode it.") << second;
    EXPECT_TRUE(reported.finished.empty());
    EXPECT_EQ(reported.cancelled, 0);
    using enum FailureCause;
    EXPECT_EQ(reported.causes, (std::map<std::size_t, FailureCause>{
        {1, other}, {2, cut_short}, {3, cut_short}, {4, decode_failed}, {5, other}, {6, other}, {7, cut_short}}));
    EXPECT_EQ(reported.failed.at(7), short_video);
}

// Cancel while the CPU is scoring. The saved verdict, if any, survives without checking the partial run's frames.
TEST(JobRunner, CancellationKeepsCompletedScoresAndTheSavedPairingVerdict) {
    for (const bool cached : {false, true}) {
        SCOPED_TRACE(cached ? "with saved SSIM" : "no saved scores");
        VmafJob job = cpu_and_gpu();
        if (cached) {
            job.metric_keys.push_back("ssim");
            job.cached_result = two_frames({"ssim"});
            job.cached_result->frames_short = FramesShort{235, 240, 235, 240, 240, 240};
            job.cached_metrics = job.cached_result->metric_results;
        }
        CancelToken cancel;
        Signal started;
        Signal cancelled;
        Reported reported;
        VideoState last;
        RunEvents events = reported.events([&](std::size_t, const VideoState& state) { last = state; });
        events.result_updated = [&](std::size_t, const ComparisonResult& result) {
            EXPECT_TRUE(result.has_metric("vmaf"));
            cancel.cancel();
            cancelled.send();
        };
        std::vector<RunFacts> facts;
        events.job_facts = [&](std::size_t, const RunFacts& sent) { facts.push_back(sent); };
        run_jobs(
            {job}, events,
            [&](const VmafJob&, const VmafOptions& options, const ProgressCallback& progress, const StatusCallback&,
                const CancelToken& token) {
                if (options.switches.on("vmaf")) {
                    EXPECT_TRUE(started.wait());
                    return two_frames({"vmaf"});
                }
                progress(5, 10);
                started.send();
                EXPECT_TRUE(cancelled.wait());
                EXPECT_TRUE(token.cancelled());
                throw Cancelled();
            },
            cancel);

        ASSERT_EQ(reported.finished.size(), 1u);
        const auto& result = reported.finished.at(0);
        EXPECT_TRUE(result.has_metric("vmaf"));
        EXPECT_FALSE(result.has_metric("psnr"));
        EXPECT_TRUE(reported.failed.empty());
        EXPECT_TRUE(reported.partial.empty());
        EXPECT_EQ(reported.cancelled, 1);
        if (cached) {
            EXPECT_EQ(result.frames_short, job.cached_result->frames_short);
            continue;
        }
        ASSERT_EQ(facts.size(), 1u);
        EXPECT_EQ(facts[0].metrics, (std::vector<std::pair<std::string, MetricOutcome>>{
                                       {"psnr", {metric_cancelled, ""}},
                                       {"xpsnr", {metric_cancelled, ""}},
                                       {"vmaf", {metric_calculated, ""}}}));
        EXPECT_EQ(last.end, VideoEnd::canceled);
        std::vector<std::pair<std::string, MetricPhase>> metrics;
        for (const auto& pass : last.passes) {
            for (const auto& metric : pass.metrics) {
                metrics.emplace_back(metric.key, metric.phase);
            }
        }
        EXPECT_EQ(metrics, (std::vector<std::pair<std::string, MetricPhase>>{{"psnr", MetricPhase::canceled},
                                                                             {"xpsnr", MetricPhase::canceled},
                                                                             {"vmaf", MetricPhase::done}}));
    }
}

// A cancelled second pass leaves the first one's scores unless the decoder withdrew them for a retry.
TEST(JobRunner, CancellationKeepsOnlyValidCompletedPasses) {
    const auto check = [](TaskKind kind, bool retry) {
        SCOPED_TRACE(testing::Message() << std::string(task_kind_text(kind)) << " retry=" << retry);
        const auto job = with_direct(job_of({}), kind, {"ssimulacra2", "butteraugli"});
        CancelToken cancel;
        Reported reported;
        run_jobs(
            {job}, reported.events(), no_ffmpeg,
            [&](const VmafJob&, const Keys& keys, bool, const DirectTaskHooks& hooks,
                const CancelToken&) -> DirectTaskOutput {
                if (!retry) hooks.on_cpu(keys);
                hooks.on_pass(1, 2, {"ssimulacra2"});
                hooks.on_pass_done(output_with({{"ssimulacra2", {0, 1}}}, 2));
                hooks.on_pass(2, 2, {"butteraugli"});
                if (retry) hooks.on_scores_dropped();
                cancel.cancel();
                throw Cancelled();
            },
            retry, gpu_pass_capacity, cancel);
        EXPECT_EQ(reported.cancelled, 1);
        if (retry) {
            EXPECT_EQ(reported.withdrawn, Keys{"ssimulacra2"});
            EXPECT_TRUE(reported.finished.empty());
        } else {
            EXPECT_EQ(reported.updates, 1);
            ASSERT_EQ(reported.finished.size(), 1u);
            EXPECT_EQ(reported.finished.at(0).metric_results.keys(), Keys{"ssimulacra2"});
        }
    };
    check(TaskKind::direct_builtin, false);
    check(TaskKind::direct_builtin, true);
    check(TaskKind::vship_gpu, true);
}

// VMAF of a video FFmpeg decoded on the GPU, or with black bars that are not those found since, has ended when the
// GPU's decoding is found wrong in the video's SSIMULACRA2: VMAF is withdrawn and calculated again, once, or
// cancelled with the run. VMAF of pictures the app's decoder checked stays.
TEST(JobRunner, AFinishedTaskOfPicturesFoundWrongIsMadeAgain) {
    enum class Case { by_ffmpeg, saved_before, other_bars, checked, cancelled, cancel_saved };
    for (const Case which : {Case::by_ffmpeg, Case::saved_before, Case::other_bars, Case::checked,
                             Case::cancelled, Case::cancel_saved}) {
        SCOPED_TRACE(static_cast<int>(which));
        const bool cancelled = which == Case::cancelled || which == Case::cancel_saved;
        const test::DecodingTrusted trusted;
        VmafJob job = with_direct(job_of({{TaskKind::gpu_vmaf, {"vmaf"}}}), TaskKind::direct_builtin, {"ssimulacra2"});
        job.options.crop_mode = CropMode::automatic;
        if (which == Case::saved_before || which == Case::cancel_saved) {
            job.cached_result = result_with({{"vmaf", {5, 6}}});
            job.cached_result->source_crop = output_with({}).source_crop;
            job.cached_metrics = job.cached_result->metric_results;
        }
        CancelToken cancel;
        Reported reported;
        RunEvents events = reported.events();
        Keys withdrawn;
        events.scores_withdrawn = [&withdrawn](std::size_t, const MetricResultSet& scores) {
            append(withdrawn, scores.keys());
            const auto* vmaf = scores.frame("vmaf");
            ASSERT_NE(vmaf, nullptr);
            EXPECT_EQ(vmaf->frame, (std::vector<int>{0, 1}));
        };
        std::atomic<bool> restored = false;
        Signal vmaf_shown;
        events.result_updated = [&](std::size_t, const ComparisonResult& result) {
            if (cancelled) {
                EXPECT_TRUE(withdrawn.empty());
            }
            const auto* score = result.metric_results.frame("vmaf");
            if (score && score->frame == std::vector<int>{5, 6}) restored = true;
            vmaf_shown.send();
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
            [&](const VmafJob&, const Keys&, bool, const DirectTaskHooks&,
                const CancelToken&) -> DirectTaskOutput {
                EXPECT_TRUE(vmaf_shown.wait());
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
        EXPECT_EQ(withdrawn, which == Case::checked ? Keys{} : Keys{"vmaf"});
        EXPECT_EQ(reported.cancelled, cancelled ? 1 : 0);
        EXPECT_EQ(reported.finished.size(), cancelled ? 0u : 1u);
        if (!cancelled) {
            EXPECT_EQ(reported.finished.at(0).metric_results.keys(), (Keys{"vmaf", "ssimulacra2"}));
        }
    }
}

// A decoding error invalidates SSIMULACRA2's scores and its failure. With split passes the separately
// scored CVVDP stays valid. With a combined pass the whole task runs again.
TEST(JobRunner, OnlyFailedTasksUsingDistrustedPicturesAreRetried) {
    for (const bool together : {true, false}) {
        SCOPED_TRACE(together ? "combined Vship" : "separate Vship tasks");
        const test::DecodingTrusted trusted;
        const auto job = with_direct(job_of({{TaskKind::ffmpeg, {"psnr"}}}), TaskKind::vship_gpu,
                                     {"ssimulacra2", "cvvdp"});
        Signal retry_ready;
        Reported reported;
        RunEvents events = reported.events([&](std::size_t, const VideoState& state) {
            if (!together) return;  // Wait for CVVDP to start after the failed task in the split case.
            for (const auto& pass : state.passes) {
                if (std::ranges::find(pass.metrics, MetricPhase::failed, &MetricState::phase) != pass.metrics.end()) {
                    retry_ready.send();
                }
            }
        });
        std::atomic<int> ssimulacra2_runs = 0;
        std::atomic<int> cvvdp_runs = 0;
        run_jobs(
            {job}, events,
            [&](const VmafJob&, const VmafOptions&, const ProgressCallback&, const StatusCallback&,
                const CancelToken&) {
                EXPECT_TRUE(retry_ready.wait());
                distrust_gpu_decoding("a wrong picture");
                auto result = two_frames({"psnr"});
                if (!together) result.source_crop = output_with({}).source_crop;
                return result;
            },
            [&](const VmafJob&, const Keys& keys, bool, const DirectTaskHooks& hooks,
                const CancelToken&) -> DirectTaskOutput {
                if (!together && keys == Keys{"cvvdp"}) {
                    ++cvvdp_runs;
                    retry_ready.send();
                    return output_with({{"cvvdp", {0, 1}}}, 2);
                }
                EXPECT_EQ(keys, together ? (Keys{"ssimulacra2", "cvvdp"}) : Keys{"ssimulacra2"});
                if (++ssimulacra2_runs == 1) {
                    note_ffmpeg_gpu_decoding({"cuda", std::nullopt}, hooks.on_status);
                    hooks.on_pass_done(together ? output_with({{"ssimulacra2", {0, 1}}}, 2)
                                                : output_with({{"ssimulacra2", {0}}}, 1));
                    throw std::runtime_error("the device was lost");
                }
                return together ? output_with({{"ssimulacra2", {0, 1}}, {"cvvdp", {0, 1}}}, 2)
                                : output_with({{"ssimulacra2", {0, 1}}}, 2);
            },
            together, gpu_pass_capacity, CancelToken());
        EXPECT_EQ(ssimulacra2_runs, 2);
        EXPECT_EQ(cvvdp_runs, together ? 0 : 1);
        EXPECT_EQ(reported.withdrawn, Keys{"ssimulacra2"});
        ASSERT_EQ(reported.finished.size(), 1u);
        EXPECT_EQ(reported.finished.at(0).metric_results.keys(), (Keys{"psnr", "ssimulacra2", "cvvdp"}));
    }
}

// A video found to end early by one of Vship's metrics fails the others waiting too, without decoding it again.
TEST(JobRunner, AVideoCutShortIsFoundOnce) {
    const auto job = with_direct(job_of({}), TaskKind::vship_gpu, {"ssimulacra2", "cvvdp"});
    Reported reported;
    int runs = 0;
    run_jobs(
        {job}, reported.events(), no_ffmpeg,
        [&runs](const VmafJob&, const Keys&, bool, const DirectTaskHooks&,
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
    const auto first = with_direct(job_of({{TaskKind::gpu_vmaf, {"vmaf"}}}), TaskKind::direct_builtin, {"ssimulacra2"});
    const auto after = with_direct(job_of({}), TaskKind::direct_builtin, {"ssimulacra2"});
    Signal shown, restarted;
    std::atomic<int> vmaf_runs = 0;
    std::atomic<int> ssimulacra2_runs = 0;
    Reported reported;
    RunEvents events = reported.events();
    events.result_updated = [&](std::size_t, const ComparisonResult& result) {
        if (result.has_metric("vmaf") && vmaf_runs == 1) {
            shown.send();
        }
    };
    run_jobs(
        {first, after}, events,
        [&](const VmafJob&, const VmafOptions&, const ProgressCallback&, const StatusCallback& on_status,
            const CancelToken&) {
            if (++vmaf_runs == 1) {
                note_ffmpeg_gpu_decoding({"cuda", std::nullopt}, on_status);
            } else {
                restarted.send();
            }
            return result_with({{"vmaf", {0, 1}}});
        },
        [&](const VmafJob&, const Keys&, bool, const DirectTaskHooks&, const CancelToken&) {
            if (++ssimulacra2_runs == 1) {
                EXPECT_TRUE(shown.wait());
                distrust_gpu_decoding("a wrong picture");
            } else {
                EXPECT_TRUE(restarted.wait());  // while this video's task runs
            }
            return output_with({{"ssimulacra2", {0, 1}}}, 2);
        },
        false, gpu_pass_capacity, CancelToken());
    EXPECT_EQ(vmaf_runs, 2u);
    EXPECT_EQ(reported.finished.size(), 2u);
}

// All test clock advances are integral seconds.
class FakeClock {
public:
    double now() const { return now_.load(); }
    void advance(int seconds) { now_ += seconds; }

private:
    std::atomic<int> now_{100};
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
    const std::string why = "its picture size changes partway through";
    const HardwareDecoding decode{"cuda", std::nullopt};
    run_jobs(
        {job}, events,
        [&](const VmafJob&, const VmafOptions& options, const ProgressCallback& progress, const StatusCallback& status,
            const CancelToken&) {
            if (options.switches.on("vmaf")) {
                throw VmafRunError("Vulkan ran out of memory.");
            }
            RunStatus planned{"", StatusKind::decoding_why};
            planned.decoding_why = {"", why};
            status(planned);
            status({"Calculating", StatusKind::step, Activity::none, Restart::none, decode});
            clock.advance(1);
            progress(24, 48);
            cancel.pause();
            clock.advance(2);
            cancel.resume();
            clock.advance(1);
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
    EXPECT_EQ(video.settings.metrics, (Keys{"psnr", "xpsnr", "vmaf", "ssim"}));
    EXPECT_EQ(video.metrics, (std::vector<std::pair<std::string, MetricOutcome>>{
                                 {"psnr", {metric_calculated, ""}},
                                 {"xpsnr", {metric_calculated, ""}},
                                 {"vmaf", {metric_failed, "Vulkan ran out of memory."}},
                                 {"ssim", {metric_saved, ""}}}));
    ASSERT_EQ(video.passes.size(), 2u);
    const auto cpu = std::ranges::find(video.passes, TaskKind::ffmpeg, &PassTiming::task);
    ASSERT_NE(cpu, video.passes.end());
    // Two seconds active, first 24 frames before the first report. Explain software decode using the
    // known size change, even though pixel format alone could also rule out hardware.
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
    const auto gpu = std::ranges::find(video.passes, TaskKind::gpu_vmaf, &PassTiming::task);
    ASSERT_NE(gpu, video.passes.end());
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

// Report actual scored indices across all metrics, falling back to the result's leads for sequence-only scores.
TEST(JobRunner, ComparedFramesAccountForLeadsAndSampling) {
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
    const auto every = frame_indices(24, 72);
    const auto fifth = frame_indices(25, 72, 5);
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

    // A span of 140 frames from frame 100 scores 105 through 238. The CLI reports the same count.
    const auto seventh = frame_indices(105, 240, 7);
    auto sampled = result_with({{"vmaf", seventh}, {"psnr", seventh}});
    sampled.compared_frame_count = 140;
    VmafOptions options7;
    options7.n_subsample = 7;
    options7.set_compared_range({100, 0, RangeUnit::frames});
    EXPECT_EQ(compared(options7, sampled), (nlohmann::ordered_json{{"first", 105}, {"last", 238}, {"count", 20}}));
    EXPECT_EQ(scored_frame_count(sampled), 20);
    ComparisonResult no_frames;  // CVVDP alone: its span
    no_frames.compared_frame_count = 140;
    EXPECT_EQ(scored_frame_count(no_frames), 140);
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
    EXPECT_EQ(scores.keys(), (Keys{"cvvdp", "xpsnr", "vmaf"}));
    EXPECT_EQ(scores.sequence("cvvdp")->score, 9);
    EXPECT_EQ(scores.frame_axis().size(), 2U);
}

// An FFmpeg pass whose metrics the GPU calculated all (MS-SSIM without VMAF)
// is a GPU pass; one with a metric on the CPU beside them stays a CPU pass.
TEST(JobRunner, AnFfmpegPassIsOnTheGpuWhereTheGpuCalculatedAllItsMetrics) {
    for (const auto& [keys, on] : {std::pair{Keys{"ms_ssim"}, Device::gpu},
                                   std::pair{Keys{"psnr", "ms_ssim"}, Device::cpu}}) {
        SCOPED_TRACE(testing::PrintToString(keys));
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
                return two_frames(keys);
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
    std::vector<Keys> on_gpu;  // its metrics under way in each state sent
    PlaceView gpu_last;
    Reported reported;
    auto events = reported.events([&](std::size_t, const VideoState& state) {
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
    Signal gpu_done;
    events.result_updated = [&](std::size_t, const ComparisonResult&) { gpu_done.send(); };
    run_jobs(
        {job}, events,
        [&gpu_done](const VmafJob&, const VmafOptions& options, const ProgressCallback& progress,
                    const StatusCallback& status, const CancelToken&) {
            if (!options.switches.on("vmaf")) {
                EXPECT_TRUE(gpu_done.wait());
                return result_with({{"psnr", {0, 1}}});
            }
            status({metrics_on_gpu_text({"vmaf_yuv_u", "vmaf_yuv_v"}, {"vmaf_yuv_u", "vmaf_yuv_v"}),
                    StatusKind::metrics_on_gpu});
            progress(1, 2);
            return result_with({{"vmaf", {0, 1}}, {"vmaf_yuv_u", {0, 1}}, {"vmaf_yuv_v", {0, 1}}});
        },
        CancelToken());
    ASSERT_GE(on_gpu.size(), 2u);
    for (const Keys& names : on_gpu) {
        EXPECT_EQ(names, (Keys{"VMAF v0.6.1", "VMAF YUV"}));
    }
    EXPECT_TRUE(gpu_last.groups.empty());  // done
}

TEST(JobRunner, VideosTakeTheCpusLaneAndTheGpusOneAtATime) {
    const auto cpu = job_of({{TaskKind::ffmpeg, {"psnr"}}});
    const auto gpu = job_of({{TaskKind::gpu_vmaf, {"vmaf"}}});
    std::vector<VmafJob> jobs{cpu, cpu, cpu, gpu, gpu};
    jobs[2].options.n_threads = 5;
    Meeting first_two;
    std::mutex mutex;
    std::map<bool, int> running, started;
    std::vector<std::size_t> cpu_order;
    std::vector<int> threads(jobs.size());
    Reported reported;
    run_jobs(
        jobs, reported.events(),
        [&](const VmafJob& job, const VmafOptions& options, const ProgressCallback&, const StatusCallback&,
            const CancelToken&) {
            const bool on_gpu = options.switches.on("vmaf");
            bool first = false;
            {
                const std::lock_guard lock(mutex);
                EXPECT_EQ(++running[on_gpu], 1) << "GPU=" << on_gpu;
                first = started[on_gpu]++ == 0;
                threads[static_cast<std::size_t>(&job - jobs.data())] = options.n_threads;
                if (!on_gpu) {
                    cpu_order.push_back(static_cast<std::size_t>(&job - jobs.data()));
                }
            }
            // The first CPU task and the first GPU task run at once.
            if (first) {
                EXPECT_TRUE(first_two.arrive_and_wait());
            }
            const std::lock_guard lock(mutex);
            --running[on_gpu];
            return result_with({{on_gpu ? "vmaf" : "psnr", {0}}});
        },
        CancelToken());

    EXPECT_EQ(started[false], 3);
    EXPECT_EQ(started[true], 2);
    EXPECT_EQ(cpu_order, (std::vector<std::size_t>{0, 1, 2}));  // in list order
    // "Auto" threads stay Auto (every core): the CPU runs one task at a time.
    EXPECT_EQ(threads, (std::vector<int>{0, 0, 5, 0, 0}));
    EXPECT_EQ(reported.finished.size(), jobs.size());
}

VmafJob vmaf_and_vship(const Keys& keys = {"ssimulacra2", "butteraugli"}) {
    return with_direct(job_of({{TaskKind::gpu_vmaf, {"vmaf"}}}), TaskKind::vship_gpu, keys);
}

// In a combined task each pass reports its own scores, progress and failures as it finishes.
TEST(JobRunner, VshipsPassesAreKeptAsTheyFinish) {
    Reported reported;
    std::mutex mutex;
    std::vector<std::vector<Keys>> passes_shown;
    std::vector<double> ended_fps;  // of each state's passes that ended after a progress report
    FakeClock clock;
    auto events = reported.events([&](std::size_t, const VideoState& state) {
        std::vector<Keys> passes;
        const std::lock_guard lock(mutex);
        for (const auto& pass : state.passes) {
            passes.emplace_back();
            for (const auto& metric : pass.metrics) {
                passes.back().push_back(metric.key);
            }
            if (pass.phase == PassPhase::ended && pass.frames > 0) ended_fps.push_back(pass.fps);
        }
        passes_shown.push_back(std::move(passes));
    });
    int updates_seen_by_second_pass = -1;
    run_jobs(
        {vmaf_and_vship()}, events, score_vmaf,
        [&](const VmafJob&, const Keys& keys, bool together, const DirectTaskHooks& hooks,
            const CancelToken&) {
            EXPECT_EQ(keys, (Keys{"ssimulacra2", "butteraugli"}));
            EXPECT_TRUE(together);
            hooks.on_pass(1, 2, {"ssimulacra2"});
            hooks.on_progress(24, 96);
            clock.advance(2);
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

    // Every later state keeps the rate for the 24 frames scored in the two seconds after the first report.
    EXPECT_FALSE(ended_fps.empty());
    EXPECT_TRUE(std::all_of(ended_fps.begin(), ended_fps.end(), [](double fps) { return fps == 12.0; }));
    EXPECT_GE(updates_seen_by_second_pass, 1);  // the first pass's scores, kept before the second started
    // The planned pass from the start, while the task waits for VMAF, then the passes as they start.
    const std::vector<Keys> one_each{{"vmaf"}, {"ssimulacra2"}, {"butteraugli"}};
    ASSERT_FALSE(passes_shown.empty());
    EXPECT_EQ(passes_shown.front(), (std::vector<Keys>{{"vmaf"}, {"ssimulacra2", "butteraugli"}}));
    EXPECT_EQ(passes_shown.back(), one_each);
    ASSERT_EQ(reported.partial.size(), 1u);
    const Reported::Partial& partial = reported.partial.at(0);
    EXPECT_TRUE(partial.result.has_metric("vmaf"));
    EXPECT_TRUE(partial.result.has_metric("ssimulacra2"));
    EXPECT_FALSE(partial.result.has_metric("butteraugli"));
    EXPECT_EQ(partial.message, "Butteraugli failed: out of GPU memory");
    EXPECT_EQ(partial.failures, (MetricFailures{{"butteraugli", "out of GPU memory"}}));
}

// A metric that failed in a pass of Vship's task, the task then failing too, is reported once with its pass's
// reason: in job_partially_failed's failures in its task's place, the task's other metrics with the task's reason.
TEST(JobRunner, AMetricFailedInAPassOfAFailedTaskKeepsThePassesReason) {
    Reported reported;
    RunEvents events = reported.events();
    std::vector<RunFacts> facts;  // sent from the last task's thread
    events.job_facts = [&facts](std::size_t, const RunFacts& sent) { facts.push_back(sent); };
    run_jobs(
        {vmaf_and_vship()}, events, score_vmaf,
        [](const VmafJob&, const Keys&, bool, const DirectTaskHooks& hooks,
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
    EXPECT_EQ(facts[0].metrics, (std::vector<std::pair<std::string, MetricOutcome>>{
                                    {"vmaf", {metric_calculated, ""}},
                                    {"ssimulacra2", {metric_failed, "Vship stopped."}},
                                    {"butteraugli", {metric_failed, "out of GPU memory"}}}));
}

// Otherwise each of Vship's metrics is a task of its own (arrange_gpu_tasks),
// and the video's scores so far add up every task's: those finished, and the
// passes of one still running.
TEST(JobRunner, VshipsMetricsAreTasksWhoseScoresAddUp) {
    Reported reported;
    RunEvents events = reported.events();
    std::vector<ComparisonResult> so_far;
    events.result_updated = [&](std::size_t, const ComparisonResult& result) {
        const std::lock_guard lock(reported.mutex);
        so_far.push_back(result);
    };
    std::vector<Keys> asked;
    bool both_with_the_first_pass = false;
    run_jobs(
        {vmaf_and_vship()}, events, score_vmaf,
        [&](const VmafJob&, const Keys& keys, bool together, const DirectTaskHooks& hooks,
            const CancelToken&) {
            EXPECT_FALSE(together);
            asked.push_back(keys);
            if (keys == Keys{"ssimulacra2"}) {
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

    EXPECT_EQ(asked, (std::vector<Keys>{{"ssimulacra2"}, {"butteraugli"}}));
    EXPECT_TRUE(both_with_the_first_pass);
    ASSERT_EQ(reported.finished.size(), 1u);
    const ComparisonResult& result = reported.finished.at(0);
    EXPECT_TRUE(result.has_metric("vmaf"));
    EXPECT_TRUE(result.has_metric("ssimulacra2"));
    EXPECT_TRUE(result.has_metric("butteraugli"));
}

// A video whose VMAF's pass may score SSIMULACRA2 beside VMAF.
VmafJob job_with_vship_beside() {
    VmafJob job = vmaf_and_vship({"ssimulacra2"});
    job.tasks[0].hosts_side_scorers = true;
    job.gpu_answers.vship_beside = true;
    return job;
}

// An isolated run skips physical Vulkan device enumeration until a worker
// has proved the device. These fake scorers only need the fixed budget.
struct IsolatedScorers {
    IsolatedScorers() { set_isolation_program(platform::executable_path()); }
    ~IsolatedScorers() { set_isolation_program(std::nullopt); }
};

// Vship handles scores left over from VMAF's pass. Each metric ends with its scores or its reason.
TEST(JobRunner, VshipRetriesOnlyScoresLeftUnfinishedByVmaf) {
    enum class Trial { shared, retry, cpu, no_gpu, no_model, cancelled, low_memory };
    using enum Trial;
    const auto check = [](Trial trial, const Keys& ends, const MetricFailures& failures = {}) {
        SCOPED_TRACE(testing::Message() << "trial=" << static_cast<int>(trial)
                                        << " ends=" << testing::PrintToString(ends));
        auto job = job_with_vship_beside();
        job.cvvdp.resize_to_display = true;
        CancelToken cancel;
        Reported reported;
        std::string said;
        auto events = reported.events([&](std::size_t, const VideoState& state) { said = test::said_of(state); });
        bool vmaf_in = false;
        events.result_updated = [&](std::size_t, const ComparisonResult& result) {
            vmaf_in = result.has_metric("vmaf");
        };
        std::vector<PassTiming> passes;
        events.job_facts = [&](std::size_t, const RunFacts& facts) { passes = facts.passes; };
        int own_passes = 0;
        run_jobs(
            {job}, events,
            [&](const VmafJob&, const VmafOptions& options, const ProgressCallback& progress,
                const StatusCallback& status, const CancelToken&) {
                progress(10, 100);
                EXPECT_TRUE(options.cvvdp_beside.same_as(job.cvvdp));
                if (trial == low_memory) {
                    EXPECT_TRUE(options.vship_beside.empty());
                    EXPECT_EQ(said, "runs | GPU metrics 1 of 2: VMAF v0.6.1   10.0%");
                    return two_frames({"vmaf"});
                }
                EXPECT_EQ(options.vship_beside, Keys{"ssimulacra2"});
                if (trial == shared) {
                    EXPECT_EQ(said, "runs | GPU metrics: VMAF v0.6.1, SSIMULACRA2   10.0%");
                    return two_frames({"vmaf", "ssimulacra2"});
                }
                if (trial == no_model) throw VmafRunError("no model");
                if (trial == cpu) {
                    status({.text = "VMAF on the CPU",
                            .kind = StatusKind::gpu_vmaf_failed,
                            .restart = Restart::gpu_error,
                            .restarting = {"vmaf"},
                            .to_cpu = {"vmaf"}});
                }
                auto result = two_frames({"vmaf"});
                result.metric_failures["ssimulacra2"] = "FFmpeg decodes the videos";
                return result;
            },
            [&](const VmafJob&, const Keys& keys, bool, const DirectTaskHooks& hooks, const CancelToken&) {
                ++own_passes;
                EXPECT_EQ(keys, Keys{"ssimulacra2"});
                if (trial == low_memory || trial == retry) {
                    EXPECT_TRUE(vmaf_in);
                    EXPECT_EQ(said, trial == retry ? "Starting over after an error | GPU metrics 2 of 2: SSIMULACRA2"
                                                   : "Starting | GPU metrics 2 of 2: SSIMULACRA2");
                } else if (trial == cpu) {
                    EXPECT_EQ(said, "Starting over after an error | CPU metrics done | GPU metrics: SSIMULACRA2");
                }
                hooks.on_pass(1, 1, keys);
                if (trial == no_gpu) throw DirectRunError("no GPU");
                if (trial == cancelled) {
                    cancel.cancel();
                    throw Cancelled();
                }
                auto output = output_with({{"ssimulacra2", {0, 1}}}, 2);
                hooks.on_pass_done(output);
                return output;
            },
            false, gpu_pass_capacity, cancel);

        EXPECT_EQ(own_passes, trial == shared ? 0 : 1);
        ASSERT_EQ(passes.size(), ends.size());
        for (std::size_t i = 0; i < ends.size(); ++i) {
            EXPECT_EQ(passes[i].end, ends[i]) << i;
        }
        if (trial == retry) {
            EXPECT_EQ(passes[0].task, TaskKind::gpu_vmaf);
            EXPECT_EQ(passes[0].metric_keys, Keys{"vmaf"});
            EXPECT_EQ(passes[0].on, Device::gpu);
            EXPECT_EQ(passes[1].task, TaskKind::vship_gpu);
            EXPECT_EQ(passes[1].metric_keys, Keys{"ssimulacra2"});
            EXPECT_EQ(passes[1].on, Device::gpu);
        }
        if (!failures.empty()) {
            ASSERT_EQ(reported.partial.size(), 1u);
            EXPECT_EQ(reported.partial.at(0).failures, failures);
            if (trial == no_model) {
                EXPECT_EQ(reported.partial.at(0).message, "VMAF v0.6.1 failed: no model");
            }
        } else {
            ASSERT_EQ(reported.finished.size(), 1u);
        }
        const auto& result = failures.empty() ? reported.finished.at(0) : reported.partial.at(0).result;
        EXPECT_EQ(result.has_metric("vmaf"), trial != no_model);
        EXPECT_EQ(result.has_metric("ssimulacra2"), trial != no_gpu && trial != cancelled);
    };

    const IsolatedScorers apart;
    check(shared, {"done"});
    check(retry, {"done", "done"});
    check(cpu, {"failed", "done", "done"});
    check(no_gpu, {"done", "failed"}, {{"ssimulacra2", "no GPU"}});
    check(no_model, {"failed", "done"}, {{"vmaf", "no model"}});
    check(cancelled, {"done", "cancelled"});
    const test::ScopedVariable little_memory("VML_GPU_MEMORY_BUDGET_MB", "1024");
    check(low_memory, {"done", "done"});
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
    const IsolatedScorers apart;
    // Just too little for all
    const test::ScopedVariable memory("VML_GPU_MEMORY_BUDGET_MB",
                                      std::to_string(tasks[0].gpu_cost.memory_mb + gpu_memory_reserve_mb - 50));
    Keys beside;
    std::vector<Keys> own_passes;
    Reported reported;
    run_jobs(
        {job}, reported.events(),
        [&beside](const VmafJob&, const VmafOptions& options, const ProgressCallback&, const StatusCallback&,
                  const CancelToken&) {
            beside = options.vship_beside;
            return result_with({{"vmaf", {0, 1}}, {"ssimulacra2", {0, 1}}});
        },
        [&own_passes](const VmafJob&, const Keys& keys, bool, const DirectTaskHooks&,
                      const CancelToken&) {
            own_passes.push_back(keys);
            return output_with({{"butteraugli", {0, 1}}}, 2);
        },
        false, gpu_pass_capacity, CancelToken());
    EXPECT_EQ(beside, Keys{"ssimulacra2"});
    EXPECT_EQ(own_passes, (std::vector<Keys>{{"butteraugli"}}));
    ASSERT_EQ(reported.finished.size(), 1u);
    EXPECT_EQ(reported.finished.at(0).metric_results.keys(),
              (Keys{"vmaf", "ssimulacra2", "butteraugli"}));
}

// After the hand-over the two are tasks of their own: where VMAF's pictures are found wrong as Vship's pass ends, VMAF
// alone is withdrawn and made again, and SSIMULACRA2 neither withdrawn nor asked for again.
TEST(JobRunner, AWithdrawalAfterTheHandOverLeavesVshipsScores) {
    const IsolatedScorers apart;
    const test::DecodingTrusted trusted;
    Reported reported;
    int vmaf_runs = 0;
    int vship_runs = 0;
    run_jobs(
        {job_with_vship_beside()}, reported.events(),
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
        [&vship_runs](const VmafJob&, const Keys&, bool, const DirectTaskHooks&,
                      const CancelToken&) {
            ++vship_runs;
            distrust_gpu_decoding("a wrong picture");
            return output_with({{"ssimulacra2", {0, 1}}}, 2);
        },
        false, gpu_pass_capacity, CancelToken());
    EXPECT_EQ(vmaf_runs, 2);
    EXPECT_EQ(vship_runs, 1);
    EXPECT_EQ(reported.withdrawn, Keys{"vmaf"});
    ASSERT_EQ(reported.finished.size(), 1u);  // not partly failed
    EXPECT_EQ(reported.finished.at(0).metric_results.keys(), (Keys{"vmaf", "ssimulacra2"}));
}

// Two 10-second videos at 24 fps. Count actual frames only when the scored span looks short.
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
    const auto short_frames = frame_indices(0, 235);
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
    EXPECT_EQ(finished(job_scoring(frame_indices(0, 240, 2)), counts(235, 240)), std::nullopt);
    EXPECT_EQ(counted, 6);  // neither counted
    // A refusal saved with the same pairs is the run's too: not read again.
    auto saved_refusal = job_scoring(short_frames);
    saved_refusal.first.cached_result = result_with({{"psnr", short_frames}});
    saved_refusal.first.cached_result->frames_short = refused;
    EXPECT_EQ(finished(saved_refusal, counts(470, 240)), refused);
    EXPECT_EQ(counted, 6);

    // The reference has gaps before frame 200 and a lead of 20 frames.
    auto led = job_scoring(frame_indices(20, 200));
    led.first.options.leads.source = 20;
    const std::optional<FramesShort> led_short = finished(led, counts(200, 219));
    ASSERT_TRUE(led_short);
    EXPECT_EQ(*led_short, (FramesShort{180, 220, 180, 219, 220, 240}));
    EXPECT_FALSE(led_short->in_step());
    // The first multiple of five after a lead of 22 is 25. Rounding does not imply missing frames.
    auto stepped = job_scoring(frame_indices(25, 240, 5));
    stepped.first.options.leads.source = 22;
    stepped.first.options.n_subsample = 5;
    EXPECT_EQ(finished(stepped, counts(240, 240)), std::nullopt);
}

TEST(JobRunner, DirectScoresUseTheJobsNamesAndGeometry) {
    auto first = with_direct(job_of({}), TaskKind::vship_gpu, {"ssimulacra2"});
    first.source_info.path = "reference.mkv";
    first.source_info.fps = 25.0;
    first.distorted_info.path = "encode.mkv";
    first.result_distorted_path = "named encode.mkv";

    // A resolution test on another display has its own result row.
    auto display = with_direct(job_of({}), TaskKind::vship_gpu, {"cvvdp"});
    display.source_info.path = display.distorted_info.path = "reference.mkv";
    display.options.resample_test = resample_target_of_width(1280);
    display.result_distorted_path = "reference [downscale-720p-upscale] [CVVDP on TV].mkv";

    Reported reported;
    run_jobs(
        {first, display}, reported.events(), no_ffmpeg,
        [](const VmafJob&, const Keys& keys, bool, const DirectTaskHooks&, const CancelToken&) {
            return keys == Keys{"cvvdp"} ? output_with({{"cvvdp", {0, 1}}}, 2)
                                         : output_with({{"ssimulacra2", {0, 3, 6}}}, 9);
        },
        false, gpu_pass_capacity, CancelToken());

    ASSERT_EQ(reported.finished.size(), 2u);
    const ComparisonResult& result = reported.finished.at(0);
    EXPECT_EQ(result.source, std::filesystem::path("reference.mkv"));
    EXPECT_EQ(result.distorted, std::filesystem::path("named encode.mkv"));
    EXPECT_EQ(result.fps, 25.0);  // the source's
    EXPECT_EQ(result.compared_frame_count, 9);
    EXPECT_EQ(result.source_crop, (CropBox{3840, 1608, 0, 276}));
    ASSERT_NE(result.metric_results.frame("ssimulacra2"), nullptr);
    EXPECT_EQ(result.metric_results.frame("ssimulacra2")->frame, (std::vector<int>{0, 3, 6}));
    EXPECT_EQ(reported.finished.at(1).distorted, *display.result_distorted_path);
    EXPECT_TRUE(reported.finished.at(1).resample_target);
}

TEST(JobRunner, SavedVmafRequiresMatchingCropsAndUsesCurrentGrainMetadata) {
    auto stale = with_direct(job_of({}), TaskKind::vship_gpu, {"ssimulacra2"});
    stale.metric_keys = {"vmaf", "ssimulacra2"};
    stale.cached_result = result_with({{"vmaf", {0, 3, 6}}}, "version=vmaf_v0.6.1");
    stale.cached_result->source_crop = CropBox{3840, 1600, 0, 280};
    stale.cached_metrics = stale.cached_result->metric_results;

    // The score predates grain detection. Reusing it must preserve the new run's cache identity.
    auto matching = stale;
    const CropBox current{3840, 1608, 0, 276};
    matching.cached_result->source_crop = current;
    matching.source_info.film_grain = 0u;
    matching.distorted_info.film_grain = film_grain_h274;
    matching.distorted_info.with_film_grain = false;
    Reported reported;
    run_jobs(
        {matching, stale}, reported.events(), no_ffmpeg,
        [](const VmafJob&, const Keys&, bool, const DirectTaskHooks&, const CancelToken&) {
            return output_with({{"ssimulacra2", {0, 3, 6}}}, 9);
        },
        false, gpu_pass_capacity, CancelToken());

    ASSERT_EQ(reported.finished.size(), 1u);
    const auto& fresh = reported.finished.at(0);
    EXPECT_TRUE(fresh.has_metric("vmaf"));
    EXPECT_TRUE(fresh.has_metric("ssimulacra2"));
    EXPECT_EQ(fresh.source_info.film_grain, 0u);
    EXPECT_EQ(fresh.distorted_info.film_grain, film_grain_h274);
    EXPECT_EQ(fresh.distorted_info.with_film_grain, false);

    ASSERT_EQ(reported.partial.size(), 1u);
    const auto& partial = reported.partial.at(1);
    ASSERT_EQ(partial.failures.size(), 1u);
    EXPECT_EQ(partial.failures.front().first, "vmaf");
    EXPECT_FALSE(partial.result.has_metric("vmaf"));
    EXPECT_TRUE(partial.result.has_metric("ssimulacra2"));
    EXPECT_EQ(partial.result.source_crop, current);
}

// Describe only the visible scheduling choices. Compare each field separately so failures identify the task.
enum class Work { regular, heavy, engine };
struct ExpectedTask {
    TaskKind kind;
    Keys keys;
    Work work = Work::regular;
    Keys beside{};
    Keys planned_gpu{};
};

struct Planner {
    VideoInfo source = full_hd("reference.mkv");
    VideoInfo test = full_hd("encode.mkv");
    VmafOptions options;
    MetricBackends backends;
    GpuAnswers gpu;
    bool share_decode = false;
    bool share_side_scorers = false;

    Tasks tasks(const Keys& asked, const MetricResultSet& saved = {}) const {
        return plan_tasks({source, test, options, asked, backends, saved, share_decode, gpu, share_side_scorers});
    }

    void expect(const Keys& asked, const std::vector<ExpectedTask>& expected, const MetricResultSet& saved = {}) const {
        SCOPED_TRACE(testing::Message() << testing::PrintToString(asked)
                                        << " saved=" << testing::PrintToString(saved.keys())
                                        << " width=" << source.width << " test=" << test.pix_fmt);
        const auto plan = tasks(asked, saved);
        ASSERT_EQ(plan.size(), expected.size());
        for (std::size_t i = 0; i < plan.size(); ++i) {
            SCOPED_TRACE(i);
            const auto& actual = plan[i];
            const auto& [kind, keys, work, beside, planned] = expected[i];
            EXPECT_EQ(actual.kind, kind);
            EXPECT_EQ(actual.metric_keys, keys);
            EXPECT_EQ(actual.heavy_cpu, work == Work::heavy);
            EXPECT_EQ(actual.engine_lane, work == Work::engine);
            EXPECT_EQ(actual.beside_vmaf, beside);
            EXPECT_EQ(actual.gpu_planned, work == Work::engine ? keys : planned);
        }
    }
};

TEST(JobRunner, SavedScoresAreNotCalculatedAgain) {
    using enum TaskKind;
    Planner p;
    on_cpu(p.options, {"vmaf", "psnr", "ssim", "xpsnr"});
    const Keys asked{"vmaf", "psnr", "ssimulacra2", "butteraugli"};
    p.expect(asked, {{ffmpeg, {"psnr"}}, {vship_gpu, {"butteraugli"}}}, saved_scores({"vmaf", "ssimulacra2"}));
    p.expect(asked, {{vship_gpu, {"ssimulacra2"}}}, saved_scores({"vmaf", "psnr", "butteraugli"}));
    p.expect({"vmaf", "vmaf_neg", "vmaf_v1", "psnr", "ssim", "xpsnr"}, {{ffmpeg, {"vmaf_neg", "xpsnr"}, Work::heavy}},
             saved_scores({"vmaf", "vmaf_v1", "psnr", "ssim"}));

    // An explicit model file keeps NEG on the CPU, even with VMAF already saved and GPU requested.
    test::put(p.options.devices, "vmaf", MetricDevice::gpu);
    p.options.model = "model_path=C\\:/models/own.json";
    const auto cached = saved_scores({"vmaf"});
    ASSERT_NE(cached.frame("vmaf"), nullptr);
    auto vmaf = *cached.frame("vmaf");
    vmaf.provenance.compute_backend = "cpu";
    MetricResultSet saved;
    saved.add(vmaf);
    p.expect({"vmaf", "vmaf_neg"}, {{ffmpeg, {"vmaf_neg"}, Work::heavy}}, saved);
}

TEST(JobRunner, SideScorersShareOnlyCompatiblePicturesAndSampling) {
    Planner p;
    p.share_decode = p.share_side_scorers = true;
    p.gpu.engine = EnginePlace{true, 0};
    const auto hosts = [&](const Keys& metrics) {
        return std::ranges::any_of(p.tasks(metrics), &MetricTask::hosts_side_scorers);
    };

    // PSNR converts both sides to one depth. 3-SSIM needs the original luma from each.
    const Keys keys{"psnr", "3ssim"};
    EXPECT_TRUE(hosts(keys));
    p.test = full_hd("encode10.mkv", "yuv420p10le");
    EXPECT_FALSE(hosts(keys));
    p.test = full_hd("encode.mkv");
    VmafOptions skipping;
    skipping.n_subsample = 3;
    EXPECT_TRUE(structural_can_share(keys, p.source, p.test, skipping));
    skipping.set_compared_range({60, 120, RangeUnit::frames});
    EXPECT_FALSE(structural_can_share(keys, p.source, p.test, skipping));
    VmafOptions smaller;
    smaller.resample_test = resample_target_of_width(1280);
    EXPECT_FALSE(structural_can_share(keys, p.source, p.test, smaller));

    // XPSNR needs every frame. GPU VMAF can sample each metric independently.
    p.gpu.vmaf = GpuVmafBackend{GpuApi::vulkan, 0, "Vulkan"};
    p.gpu.vship_beside = true;
    p.options.n_subsample = 3;
    EXPECT_TRUE(hosts({"vmaf", "xpsnr", "ssimulacra2", "3ssim"}));
    EXPECT_FALSE(hosts({"xpsnr", "ssimulacra2", "3ssim"}));
    EXPECT_TRUE(hosts({"psnr", "ssimulacra2", "3ssim"}));
    p.options.n_subsample = 1;
    EXPECT_TRUE(hosts({"xpsnr", "ssimulacra2", "3ssim"}));
}

TEST(JobRunner, GpuVmafsPassTakesPsnrAlongForVideoVshipCannotRead) {
    Planner p;
    p.test = full_hd("encode.mkv", "yuv420p10le");
    p.share_decode = true;
    p.gpu.engine = EnginePlace{true, 0};
    p.gpu.vmaf = GpuVmafBackend{GpuApi::vulkan, 0, "Vulkan"};
    p.gpu.vmaf->verified_12_bit = true;
    p.options.vvc_on_gpu = true;
    const auto takes_psnr = [&] {
        return std::ranges::any_of(p.tasks({"vmaf", "psnr"}), &MetricTask::hosts_engine_lane);
    };
    p.source = full_hd("reference.mov", "yuv422p12le");
    EXPECT_TRUE(takes_psnr());
    p.source = full_hd("reference.vvc", "yuv420p10le");
    p.source.codec_name = "vvc";
    EXPECT_FALSE(takes_psnr());
}

// Both chroma planes are saved. Either plane failing also fails the derived 6:1:1 score.
TEST(JobRunner, VmafYuvIsMadeFromVmafAndItsChromaPlanes) {
    Planner p;
    on_cpu(p.options, {"vmaf", "psnr"});
    VmafJob job;
    job.metric_keys = {"vmaf", "psnr", "vmaf_yuv", "vmaf_yuv_y"};
    for (const auto& key : job.metric_keys) p.options.set_metric_enabled(key, true);
    p.expect(job.metric_keys, {{TaskKind::ffmpeg, {"vmaf", "psnr"}, Work::heavy}}, saved_scores({"vmaf_yuv"}));
    job.tasks = p.tasks(job.metric_keys);
    job.options = p.options;
    job.source_info = p.source;
    job.distorted_info = p.test;
    ASSERT_EQ(job.tasks.size(), 2u);
    EXPECT_EQ(job.tasks[0].metric_keys, (Keys{"vmaf", "psnr"}));
    EXPECT_EQ(job.tasks[1].metric_keys, (Keys{"vmaf_yuv_u", "vmaf_yuv_v"}));

    const auto scores = [](const std::string& key, std::vector<float> values) {
        return FrameMetricResult{key, {0, 1}, {0.0, 1 / 24.0}, std::move(values), {}};
    };
    const std::map<std::string, std::vector<float>> scored{
        {"vmaf", {80, 90}}, {"psnr", {40, 41}}, {"vmaf_yuv_u", {60, 70}}, {"vmaf_yuv_v", {40, 50}}};
    VmafJob second = job;
    second.label = "second";
    std::mutex mutex;
    std::set<Keys> asked;
    Reported reported;
    run_jobs(
        {job, second}, reported.events(),
        [&](const VmafJob& video, const VmafOptions& options, const ProgressCallback&, const StatusCallback&,
            const CancelToken&) {
            const Keys keys = options.requested_metrics();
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

    EXPECT_EQ(asked, (std::set<Keys>{{"vmaf", "psnr"}, {"vmaf_yuv_u", "vmaf_yuv_v"}}));
    ASSERT_EQ(reported.finished.size(), 1u);
    const MetricResultSet& made = reported.finished.at(0).metric_results;
    ASSERT_NE(made.frame("vmaf_yuv"), nullptr);
    EXPECT_EQ(made.frame("vmaf_yuv")->values, (std::vector<float>{72.5F, 82.5F}));
    ASSERT_NE(made.frame("vmaf"), nullptr);
    ASSERT_NE(made.frame("vmaf_yuv_y"), nullptr);
    EXPECT_EQ(made.frame("vmaf_yuv_y")->values, made.frame("vmaf")->values);
    EXPECT_EQ(made.keys(),
              (Keys{"vmaf", "psnr", "vmaf_yuv_u", "vmaf_yuv_v", "vmaf_yuv", "vmaf_yuv_y"}));
    ASSERT_EQ(reported.partial.size(), 1u);
    const Reported::Partial& failed = reported.partial.begin()->second;
    EXPECT_FALSE(failed.result.has_metric("vmaf_yuv"));
    EXPECT_TRUE(failed.result.has_metric("vmaf_yuv_u"));  // scored, so saved
    EXPECT_EQ(failed.failures, (MetricFailures{{"vmaf_yuv", "its chroma is too small"}}));
    EXPECT_EQ(failed.message, "VMAF YUV (6:1:1) failed: its chroma is too small");
}

// A saved PSNR has exact luma. SSIM saved before exact scores were recorded must be calculated again.
TEST(JobRunner, PsnrYuvTakesASavedPsnrAndCalculatesOnlyItsChroma) {
    Planner p;
    p.options.switches.set("vmaf", false);
    const Keys keys{"psnr", "ssim", "psnr_yuv", "ssim_yuv"};
    for (const auto& key : keys) p.options.set_metric_enabled(key, true);
    VmafJob job;
    job.source_info = p.source;
    job.distorted_info = p.test;
    job.options = p.options;
    job.metric_keys = keys;
    job.cached_result = result_with({{"ssim", {0, 1}}});
    FrameMetricResult psnr{"psnr", {0, 1}, {0.0, 1 / 24.0}, {40.123457F, 41.5F}, {}};
    psnr.exact = {40.1234567891, 41.5};
    job.cached_result->metric_results.add(psnr);
    job.cached_metrics = job.cached_result->metric_results;
    job.tasks = p.tasks(keys, job.cached_metrics);
    ASSERT_EQ(job.tasks.size(), 1u);
    EXPECT_EQ(job.tasks[0].metric_keys,
              (Keys{"psnr_yuv_u", "psnr_yuv_v", "ssim_yuv", "ssim_yuv_y", "ssim_yuv_u", "ssim_yuv_v"}));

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
    ASSERT_NE(made.frame("ssim_yuv"), nullptr);
    EXPECT_EQ(made.frame("ssim_yuv")->values, (std::vector<float>{0.9F, 0.95F}));

    // Even without PSNR requested, keep its exact luma. Legacy rounded SSIM must be rescored.
    MetricResultSet kept;
    const Keys yuv{"psnr_yuv", "ssim_yuv"};
    keep_exact_lumas(kept, job.cached_metrics, yuv);
    ASSERT_EQ(kept.keys(), Keys{"psnr_yuv_y"});
    ASSERT_NE(kept.frame("psnr_yuv_y"), nullptr);
    EXPECT_EQ(kept.frame("psnr_yuv_y")->exact, psnr.exact);

    Planner uncached;
    Keys planes;
    for (const auto& task : uncached.tasks(yuv)) append(planes, task.metric_keys);
    for (const char* plane : {"psnr_yuv_y", "psnr_yuv_u", "psnr_yuv_v", "ssim_yuv_y", "ssim_yuv_u", "ssim_yuv_v"}) {
        EXPECT_NE(std::ranges::find(planes, plane), planes.end()) << plane;
    }
    const auto planned = uncached.tasks(yuv, saved_scores({"psnr_yuv"}));
    ASSERT_EQ(planned.size(), 1u);
    EXPECT_EQ(planned[0].metric_keys, (Keys{"ssim_yuv", "ssim_yuv_y", "ssim_yuv_u", "ssim_yuv_v"}));
}

// One heavy CPU unit per task. VMAF YUV U and V count together, as do the direct CPU scorers.
TEST(JobRunner, CpuTasksSplitHeavyMetricsAndKeepEachGpuBackendTogether) {
    using enum TaskKind;
    using enum Work;
    Planner p;
    on_cpu(p.options, {"vmaf", "cambi", "ciede2000", "psnr", "ssim"});
    p.backends = {{"ssimulacra2", Device::cpu}, {"butteraugli", Device::cpu}};
    const Keys uv{"vmaf_yuv_u", "vmaf_yuv_v"};
    const Keys perceptual{"ssimulacra2", "butteraugli"};
    p.expect({"vmaf", "psnr", "ssim", "cambi", "ciede2000", "vmaf_yuv", "ssimulacra2", "butteraugli"},
             {{ffmpeg, {"vmaf", "psnr", "ssim"}, heavy}, {ffmpeg, {"cambi"}, heavy}, {ffmpeg, {"ciede2000"}, heavy},
              {ffmpeg, uv, heavy}, {direct_builtin, perceptual, heavy}});

    p.backends.clear();
    test::put(p.options.devices, "cambi", MetricDevice::gpu);
    test::put(p.options.devices, "ciede2000", MetricDevice::gpu);
    p.expect({"vmaf", "psnr", "cambi", "ciede2000", "vmaf_yuv"},
             {{ffmpeg, {"vmaf", "psnr"}, heavy}, {ffmpeg, uv, heavy}, {ffmpeg, {"cambi", "ciede2000"}, engine}});

    test::put(p.options.devices, "vmaf", MetricDevice::gpu);
    on_cpu(p.options, {"cambi", "ms_ssim"});
    p.gpu.vmaf = GpuVmafBackend{GpuApi::vulkan, 0, "Vulkan (test)", false};
    p.expect({"vmaf", "psnr", "ms_ssim", "cambi", "ciede2000"},
             {{ffmpeg, {"psnr", "ms_ssim", "cambi"}, heavy}, {gpu_vmaf, {"vmaf"}}, {ffmpeg, {"ciede2000"}, engine}});

    // A missing GPU makes both Vship and the engine's metrics heavy.
    test::put(p.options.devices, "cambi", MetricDevice::gpu);
    test::put(p.options.devices, "ms_ssim", MetricDevice::gpu);
    const Keys asked{"psnr", "cambi", "ciede2000", "vmaf_yuv", "ssimulacra2", "butteraugli"};
    p.gpu = GpuAnswers{EnginePlace{}, {VshipBuild::fast}, std::nullopt};
    p.expect(asked, {{ffmpeg, {"psnr", "cambi"}, heavy}, {ffmpeg, {"ciede2000"}, heavy},
                     {ffmpeg, uv, heavy}, {vship_gpu, perceptual, heavy}});
    p.gpu = {};
    p.expect(asked, {{ffmpeg, {"psnr", "vmaf_yuv_u", "vmaf_yuv_v"}, regular, {}, uv}, {vship_gpu, perceptual},
                     {ffmpeg, {"cambi", "ciede2000"}, engine}});

    // A model file sends VMAF to the CPU independently of CAMBI's setting.
    p.options.model = "model_path=C\\:/models/own.json";
    for (const auto device : {MetricDevice::gpu, MetricDevice::cpu}) {
        SCOPED_TRACE(device == MetricDevice::gpu ? "GPU CAMBI" : "CPU CAMBI");
        test::put(p.options.devices, "cambi", device);
        p.expect({"vmaf", "psnr", "cambi"},
                 {{ffmpeg, {"vmaf", "psnr"}, heavy},
                  {ffmpeg, {"cambi"}, device == MetricDevice::gpu ? engine : heavy}});
    }

    // A separate CPU choice for SSIMULACRA2 leaves CVVDP and Butteraugli together on the GPU.
    Planner mixed;
    mixed.source = test::video(3840, 2160, "reference.mkv");
    mixed.source.fps = 25.0;
    mixed.source.codec_name = "hevc";
    mixed.source.pix_fmt = "yuv420p10le";
    mixed.test = mixed.source;
    mixed.test.path = "encode.mkv";
    mixed.test.fps = 24.0;
    mixed.options.switches.set("vmaf", false);
    mixed.backends = {{"ssimulacra2", Device::cpu}, {"butteraugli", Device::gpu}};
    mixed.expect({"ssimulacra2", "butteraugli", "cvvdp"},
                 {{vship_gpu, {"butteraugli", "cvvdp"}}, {direct_builtin, {"ssimulacra2"}, heavy}});
}

TEST(JobRunner, EngineLaneUsesEligibleMetricsAtEvenAndOddWidths) {
    using enum TaskKind;
    using enum Work;
    Planner p;
    test::put(p.options.devices, "vmaf", MetricDevice::gpu);
    on_cpu(p.options, {"psnr"});
    p.options.crop_mode = CropMode::none;
    const Keys asked{"psnr", "ms_ssim", "cambi", "ciede2000"};
    for (const int width : {1919, 1920}) {
        p.source.width = p.test.width = width;
        const Keys ordered = in_metric_order({"ms_ssim", "cambi", "ciede2000"});
        p.expect(asked, {{ffmpeg, {"psnr"}}, {ffmpeg, ordered, engine}});
    }
    p.expect({"ms_ssim"}, {{ffmpeg, {"ms_ssim"}, engine}});
    p.gpu.engine = EnginePlace{};
    p.expect(asked, {{ffmpeg, {"psnr", "ms_ssim", "cambi"}, heavy}, {ffmpeg, {"ciede2000"}, heavy}});

    // CAMBI rejects an 8-bit encode of a 10-bit reference. CIEDE2000 stays on the GPU.
    Planner deep;
    on_cpu(deep.options, {"psnr"});
    deep.options.crop_mode = CropMode::none;
    deep.source.pix_fmt = deep.test.pix_fmt = "yuv420p10le";
    const Keys chroma_metrics{"psnr", "cambi", "ciede2000"};
    deep.expect(chroma_metrics, {{ffmpeg, {"psnr"}}, {ffmpeg, {"cambi", "ciede2000"}, engine}});
    deep.test.pix_fmt = "yuv420p";
    deep.expect(chroma_metrics, {{ffmpeg, {"psnr", "cambi"}, heavy}, {ffmpeg, {"ciede2000"}, engine}});
}

TEST(JobRunner, GpuChromaAndHdrFeaturesReserveMemoryEvenWithoutVmaf) {
    Planner p;
    test::put(p.options.devices, "vmaf", MetricDevice::gpu);
    on_cpu(p.options, {"psnr"});
    p.options.crop_mode = CropMode::none;
    const auto chroma = p.tasks({"psnr", "vmaf_yuv_u", "vmaf_yuv_v"});
    ASSERT_EQ(chroma.size(), 1u);
    EXPECT_EQ(chroma[0].gpu_planned, (Keys{"vmaf_yuv_u", "vmaf_yuv_v"}));
    EXPECT_TRUE(chroma[0].reserves_gpu());
    EXPECT_EQ(arrange_gpu_tasks(chroma, false, 3840, 2160).front().gpu_cost.weight, 5);
    const auto hdr = p.tasks({"vmaf_hdr", "psnr"});
    ASSERT_EQ(hdr.size(), 1u);
    EXPECT_TRUE(hdr.front().reserves_gpu());
    const auto planned = arrange_gpu_tasks(hdr, false, 3840, 2160, 24, true);
    EXPECT_EQ(planned.front().gpu_cost.memory_mb,
              gpu_task_cost(false, {"vmaf_hdr"}, 3840, 2160, false, 24, true).memory_mb);
    on_cpu(p.options, {"vmaf"});
    const auto cpu = p.tasks({"vmaf_hdr"});
    ASSERT_EQ(cpu.size(), 1u);
    EXPECT_FALSE(cpu.front().reserves_gpu());
}

TEST(JobRunner, OnlyFastCpuMetricsJoinGpuVmaf) {
    using enum TaskKind;
    using enum Work;
    Planner p;
    p.source.pix_fmt = p.test.pix_fmt = "yuv420p10le";
    p.options.crop_mode = CropMode::none;
    test::put(p.options.devices, "vmaf", MetricDevice::gpu);
    p.gpu.vmaf = GpuVmafBackend{GpuApi::vulkan, 0, "Vulkan (test)", false};
    p.share_decode = true;
    on_cpu(p.options, {"ms_ssim", "cambi", "ciede2000", "psnr", "ssim", "xpsnr"});
    const ExpectedTask shared{gpu_vmaf, {"vmaf", "psnr"}, regular, {"psnr"}};
    p.expect({"vmaf", "psnr", "ms_ssim", "cambi", "ciede2000"},
             {{ffmpeg, {"ms_ssim", "cambi"}, heavy}, {ffmpeg, {"ciede2000"}, heavy}, shared});
    p.expect({"vmaf", "ms_ssim"}, {{ffmpeg, {"ms_ssim"}}, {gpu_vmaf, {"vmaf"}}});

    // XPSNR needs intervening frames even when CIEDE2000 and VMAF use a sample.
    p.options.n_subsample = 2;
    p.expect({"vmaf", "xpsnr", "ciede2000"},
             {{ffmpeg, {"ciede2000"}, heavy}, {ffmpeg, {"xpsnr"}}, {gpu_vmaf, {"vmaf"}}});
    p.expect({"psnr", "xpsnr"}, {{ffmpeg, {"psnr", "xpsnr"}}});
    p.expect({"vmaf", "xpsnr"}, {{gpu_vmaf, {"vmaf", "xpsnr"}, regular, {"xpsnr"}}});
    const Keys all{"vmaf", "psnr", "ssim", "xpsnr"};
    p.expect(all, {{gpu_vmaf, all, regular, {"psnr", "ssim", "xpsnr"}}});

    p.options.n_subsample = 1;
    for (const auto* key : {"ms_ssim", "cambi", "ciede2000"}) test::put(p.options.devices, key, MetricDevice::gpu);
    p.expect({"vmaf", "psnr", "cambi"}, {shared, {ffmpeg, {"cambi"}, engine}});
    p.test.pix_fmt = "yuv420p";
    p.expect({"vmaf", "psnr", "cambi"}, {{ffmpeg, {"cambi"}, heavy}, shared});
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
    EXPECT_EQ(reported.finished.at(0).metric_results.keys(), (Keys{"psnr", "vmaf", "ms_ssim"}));
}

// Heavy tasks cannot overlap across queues. The light PSNR task can run while CPU-bound VMAF is active.
TEST(JobRunner, AVideosHeavyTasksRunOneAtATime) {
    std::vector<MetricTask> tasks{
        {TaskKind::gpu_vmaf, {"vmaf"}}, {TaskKind::ffmpeg, {"cambi"}}, {TaskKind::ffmpeg, {"psnr"}}};
    tasks[0].heavy_cpu = true;
    tasks[1].heavy_cpu = true;
    Meeting heavy_and_light;
    std::atomic<int> heavy_running = 0;
    std::atomic<int> runs = 0;
    Reported reported;
    run_jobs(
        {job_of(tasks)}, reported.events(),
        [&](const VmafJob&, const VmafOptions& options, const ProgressCallback&, const StatusCallback&,
            const CancelToken&) {
            const auto key = options.requested_metrics().front();
            EXPECT_EQ(options.n_threads, 0);
            ++runs;
            if (key != "psnr") {
                EXPECT_EQ(++heavy_running, 1);
            }
            if (key == "psnr" || key == "vmaf") {
                EXPECT_TRUE(heavy_and_light.arrive_and_wait());
            }
            if (key != "psnr") --heavy_running;
            return result_with({{key, {0}}});
        },
        CancelToken());
    EXPECT_EQ(runs, 3);
    ASSERT_EQ(reported.finished.size(), 1u);
    EXPECT_EQ(reported.finished.at(0).metric_results.keys(), (Keys{"vmaf", "cambi", "psnr"}));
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

// A fresh metric supersedes its saved scores and model. Keep all other requested models and frame axes.
TEST(JobRunner, PartialRunsBackfillOnlyTheRequestedMissingScoresAndModels) {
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

    auto kept = job_of({{TaskKind::ffmpeg, {"psnr"}}});
    auto replaced = job_of({{TaskKind::ffmpeg, {"vmaf", "psnr"}}});
    for (auto* job : {&kept, &replaced}) {
        job->metric_keys = {"vmaf", "psnr", "ssimulacra2"};
        job->cached_result = result_with({{"vmaf", {0, 1}}, {"ssimulacra2", {0, 1}}}, "version=vmaf_4k_v0.6.1");
        job->cached_metrics = job->cached_result->metric_results;
    }
    Reported reported;
    run_jobs(
        {neg, xpsnr, kept, replaced}, reported.events(),
        [](const VmafJob&, const VmafOptions& options, const ProgressCallback&, const StatusCallback&,
           const CancelToken&) {
            if (options.switches.on("vmaf_neg")) return two_frames({"vmaf_neg"});
            if (options.switches.on("xpsnr")) return result_with({{"xpsnr", {0, 1, 2, 3, 4}}});
            if (!options.switches.on("vmaf")) return two_frames({"psnr"});
            ComparisonResult result = result_with({{"psnr", {0, 1}}}, "version=vmaf_v0.6.1");
            result.metric_results.add(FrameMetricResult{"vmaf", {0, 1}, {0.0, 1 / 24.0}, {80.0F, 90.0F}, {}});
            return result;
        },
        CancelToken());

    ASSERT_EQ(reported.finished.size(), 4u);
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
    ASSERT_NE(with_xpsnr.metric_results.frame("psnr"), nullptr);
    EXPECT_EQ(with_xpsnr.metric_results.frame("psnr")->frame, (std::vector<int>{0, 2, 4}));

    for (const std::size_t index : {2u, 3u}) {
        SCOPED_TRACE(index);
        const auto& result = reported.finished.at(index);
        for (const auto& key : kept.metric_keys) {
            EXPECT_TRUE(result.has_metric(key)) << key;
        }
        EXPECT_EQ(result.model, index == 2 ? "version=vmaf_4k_v0.6.1" : "version=vmaf_v0.6.1");
        ASSERT_NE(result.metric_results.frame("vmaf"), nullptr);
        const std::vector<float> expected = index == 2 ? std::vector<float>{0, 1} : std::vector<float>{80, 90};
        EXPECT_EQ(result.metric_results.frame("vmaf")->values, expected);
    }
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
    const Keys keys{"psnr", "cambi", "ciede2000"};
    VmafOptions gpu;  // CAMBI/CIEDE2000/MS-SSIM on GPU; PSNR/SSIM kept on CPU here to test mixed CPU+GPU text
    on_cpu(gpu, {"psnr", "ssim"});
    VmafOptions cpu;
    on_cpu(cpu, {"psnr", "ssim", "cambi", "ciede2000", "ms_ssim"});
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
    const Keys chroma{"psnr", "vmaf_yuv_u", "vmaf_yuv_v"};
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
    std::vector<Keys> perceptual_asked;
    Reported reported;
    run_jobs(
        jobs, reported.events(),
        [](const VmafJob&, const VmafOptions&, const ProgressCallback&, const StatusCallback&, const CancelToken&) {
            // Return VMAF without 3ssim so JobRun wakes the standby CPU fallback task.
            return result_with({{"vmaf", {0, 1}}}, "version=vmaf_v0.6.1");
        },
        [&](const VmafJob&, const Keys& keys, bool, const DirectTaskHooks&,
            const CancelToken&) {
            perceptual_asked.push_back(keys);
            return output_with({{"3ssim", {0, 1}}});
        },
        true, gpu_pass_capacity, CancelToken());

    EXPECT_EQ(perceptual_asked, (std::vector<Keys>{{"3ssim"}}));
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
    EXPECT_EQ(plan[0].metric_keys, (Keys{"vmaf", "3ssim"}));
    EXPECT_TRUE(plan[0].vship_beside.empty());
    EXPECT_EQ(job_parts::next_standby_to_drop(plan, 0, 2000), std::nullopt);

    const std::vector<std::size_t> promoted = job_parts::promote_ready_standby(plan);
    EXPECT_EQ(promoted, (std::vector<std::size_t>{2}));
    EXPECT_FALSE(plan[2].stands_by());
    EXPECT_TRUE(plan[1].stands_by());
}

}  // namespace
}  // namespace vml
