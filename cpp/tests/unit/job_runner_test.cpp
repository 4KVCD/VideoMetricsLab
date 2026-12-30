// Scheduler contracts with in-memory videos, fake scorers and explicit synchronization between worker lanes.
#include "../device_groups.h"
#include "vml/job_runner.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <atomic>
#include <filesystem>
#include <initializer_list>
#include <map>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "job_standby.h"
#include "run_fixtures.h"
#include "test_data.h"
#include "test_scopes.h"
#include "vml/append.h"
#include "vml/decoder_choice.h"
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
#include "vml/pair_job.h"
#include "vml/platform/this_process.h"
#include "vml/run_errors.h"
#include "vml/run_record.h"
#include "vml/run_status.h"

namespace vml {

using test::job_of;
using test::output_with;
using test::result_with;
using test::Reported;
using test::Signal;
using test::two_frames;
using test::with_direct;
using test::no_ffmpeg;

namespace {

using Keys = std::vector<std::string>;
using Tasks = std::vector<MetricTask>;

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

MetricResultSet saved_scores(const Keys& keys) { return two_frames(keys).metric_results; }

void expect_values(const ComparisonResult& result, const std::string& key, const std::vector<float>& expected) {
    const auto* scores = result.metric_results.frame(key);
    ASSERT_NE(scores, nullptr) << key;
    EXPECT_EQ(scores->values, expected) << key;
}

void expect_frames(const ComparisonResult& result, const std::string& key, const std::vector<int>& expected) {
    const auto* scores = result.metric_results.frame(key);
    ASSERT_NE(scores, nullptr) << key;
    EXPECT_EQ(scores->frame, expected) << key;
}

void cache(VmafJob& job, ComparisonResult result) {
    job.cached_metrics = result.metric_results;
    job.cached_result = std::move(result);
}

void on_cpu(VmafOptions& options, const Keys& keys) {
    for (const auto& key : keys) test::put(options.devices, key, MetricDevice::cpu);
}

const TaskRunner score_vmaf = [](const auto&...) { return two_frames({"vmaf"}); };

// A video's PSNR and XPSNR on the CPU, and its VMAF on the GPU.
VmafJob cpu_and_gpu(int subsample = 1) {
    return job_of({{TaskKind::ffmpeg, {"psnr", "xpsnr"}}, {TaskKind::gpu_vmaf, {"vmaf"}}}, subsample);
}

// A fresh rendezvous for each pair of calls, with a guard against scheduler deadlock.
struct Meeting {
    void meet() {
        if (++arrived == 2) both.send();
        EXPECT_TRUE(both.wait());
    }
    std::atomic<int> arrived{0};
    Signal both;
};

TEST(JobRunner, RunRecordsKeepTheirTaskAndDeviceNames) {
    EXPECT_EQ(task_kind_text(TaskKind::ffmpeg), "ffmpeg");
    EXPECT_EQ(task_kind_text(TaskKind::gpu_vmaf), "vmaf_gpu");
    EXPECT_EQ(task_kind_text(TaskKind::vship_gpu), "perceptual");
    EXPECT_EQ(task_kind_text(TaskKind::direct_builtin), "perceptual_cpu");
    const MetricBackends backends{{"butteraugli", Device::gpu}, {"ssimulacra2", Device::cpu}};
    const auto json = nlohmann::json(backends);
    EXPECT_EQ(json.dump(), R"({"butteraugli":"gpu","ssimulacra2":"cpu"})");
    EXPECT_EQ(json.get<MetricBackends>(), backends);
    EXPECT_EQ(device_named("GPU"), std::nullopt);
    EXPECT_THROW(nlohmann::json("unknown").get<Device>(), std::invalid_argument);
}

// Fail before opening a picture. Drop the side scorer, then split HDR from PSNR.
// Without an in-app decoder PSNR starts separately and falls back to FFmpeg instead.
TEST(JobRunner, SharedHdrPassSeparatesScorersBeforeRetryingItsMetrics) {
    const test::ScopedVariable feed("VML_FEED", "");
    const test::ScopedVariable cpu("VML_CPU_METRICS", "");
    if (!cpu_metrics_in_app()) {
        GTEST_SKIP() << "requires the bundled libvmaf file";
    }
    const test::DecodingTrusted trusted;
    auto input = full_hd("input.hevc", "yuv420p10le");
    input.codec_name = "hevc";
    input.color_transfer = "smpte2084";
    input.fps = 24;
    input.duration = 10;
    input.timed_raw = true;
    auto options = options_for_metrics({}, {"vmaf_hdr", "psnr"});
    options.devices.set_all(MetricDevice::cpu);
    options.gpu_decode = false;
    options.crop_mode = CropMode::none;
    options.structural_beside = {"3ssim"};
    std::vector<Restart> retries;
    int attempts = 0;
    const bool shared = software_decoder_bundled();
    const auto interrupt = [&](const RunStatus& status) {
        if (status.restart != Restart::none) retries.push_back(status.restart);
        if (!status.decoding) return;
        if (++attempts <= 2) {
            EXPECT_NE(status.text.find(shared ? "HDR VMAF" : "PSNR"), std::string::npos) << status.text;
            throw VmafRunError("shared scorer failed");
        }
        EXPECT_NE(status.text.find(shared ? "PSNR" : "Running FFmpeg"), std::string::npos) << status.text;
        throw Cancelled();
    };
    EXPECT_THROW(run_vmaf({}, input, input, options, {}, interrupt, CancelToken{}), Cancelled);
    EXPECT_EQ(attempts, 3);
    EXPECT_EQ(retries, (std::vector{Restart::gpu_error, Restart::error}));
}

TEST(JobRunner, SharedAndSeparateDecodesKeepFullRateXpsnr) {
    const Keys requested{"vmaf", "psnr", "xpsnr"};
    const std::vector<int> every{0, 1, 2, 3, 4, 5}, sampled{0, 2, 4};
    for (const bool shared : {false, true}) {
        SCOPED_TRACE(shared ? "shared" : "separate");
        MetricTask gpu{TaskKind::gpu_vmaf, requested};
        gpu.beside_vmaf = {"psnr", "xpsnr"};
        const auto job = shared ? job_of({gpu}, 2) : cpu_and_gpu(2);
        std::mutex mutex;
        std::vector<Keys> asked;
        Reported reported;
        reported.run({job}, [&](const auto&, const VmafOptions& options, const auto& progress, const auto&...) {
            const bool vmaf = options.switches.on("vmaf");
            EXPECT_EQ(options.n_subsample, vmaf ? 2 : 1);
            EXPECT_TRUE(options.devices.on_gpu("vmaf"));
            if (shared) {
                progress(3, 6);
                EXPECT_EQ(test::said_of(reported.latest()),
                          "runs | CPU metrics: PSNR, XPSNR   50.0% | GPU metrics: VMAF v0.6.1   50.0%");
            }
            {
                const std::lock_guard lock(mutex);
                asked.push_back(options.requested_metrics());
            }
            if (shared) {
                return result_with({{"vmaf", sampled}, {"psnr", sampled}, {"xpsnr", every}}, "version=vmaf_v0.6.1");
            }
            if (vmaf) return result_with({{"vmaf", sampled}}, "version=vmaf_v0.6.1");
            return result_with({{"psnr", every}, {"xpsnr", every}});
        });

        std::sort(asked.begin(), asked.end());
        const std::vector<Keys> expected = shared ? std::vector<Keys>{requested}
                                                 : std::vector<Keys>{{"psnr", "xpsnr"}, {"vmaf"}};
        EXPECT_EQ(asked, expected);
        EXPECT_EQ(reported.starts.load(), 1);
        EXPECT_EQ(reported.updates.load(), shared ? 0 : 1);
        const auto& result = reported.finished.at(0);
        EXPECT_EQ(result.model, "version=vmaf_v0.6.1");
        for (const auto& key : requested) expect_frames(result, key, key == "xpsnr" ? every : sampled);
    }
}

TEST(JobRunner, TwoVvcInputsReportTheirOwnSuccessfulOpens) {
    auto job = job_of({{TaskKind::ffmpeg, {"psnr"}}});
    job.source_info.codec_name = job.distorted_info.codec_name = "vvc";
    const HardwareDecoding source_only{"vvdec", std::nullopt};
    const HardwareDecoding test_only{std::nullopt, "vvdec"};
    const HardwareDecoding both{"vvdec", "vvdec"};
    for (const auto& expected : {source_only, test_only, both, HardwareDecoding{}}) {
        Reported reported;
        reported.run({job}, [&](const auto&, const VmafOptions&, const auto& progress,
                                const StatusCallback& on_status, const auto&) {
            const auto send = [&](const RunStatus& status) { on_status(status_from_json(status_json(status))); };
            send(decoding_status("First pass", {opened_decoder(vvdec_decoder), opened_decoder(vvdec_decoder)}));
            EXPECT_EQ(test::pass_with(reported.latest(), "psnr").decoding, both);
            send(decoding_status("Retry", {}, Restart::other_decoder));
            send(vvdec_opening_status());
            EXPECT_EQ(test::pass_with(reported.latest(), "psnr").decoding, HardwareDecoding{});
            if (expected.distorted) {
                send({.text = "Test opened", .kind = StatusKind::vvdec_feed_opened, .decoding = test_only});
            }
            if (expected.source) {
                send({.text = "Source opened", .kind = StatusKind::vvdec_feed_opened, .decoding = source_only});
            } else {
                send({"Source refused", StatusKind::vvdec_off});
            }
            EXPECT_EQ(test::pass_with(reported.latest(), "psnr").decoding, expected);
            progress(2, 2);
            return two_frames({"psnr"});
        });
        ASSERT_TRUE(reported.finished.contains(0));
        const auto& passes = reported.facts.at(0).passes;
        ASSERT_FALSE(passes.empty());
        EXPECT_EQ(passes.back().decode, expected);
    }
}

TEST(JobRunner, PassStateTracksDecoderChangesAndProgressPastTheEstimate) {
    auto job = job_of({{TaskKind::ffmpeg, {"psnr"}}});
    job.source_info.codec_name = "vvc";
    job.distorted_info.codec_name = "h264";
    Reported reported;
    reported.run({job},
        [&](const auto&, const VmafOptions&, const auto& progress, const StatusCallback& on_status, const auto&) {
            const auto pass = [&] { return test::pass_with(reported.latest(), "psnr"); };
            RunStatus planned{"Running", StatusKind::step};
            planned.decoding = HardwareDecoding{};
            on_status(planned);
            EXPECT_EQ(pass().decoding, HardwareDecoding{});
            on_status(vvdec_opening_status());
            EXPECT_EQ(pass().decoding, HardwareDecoding{});  // An attempt is not evidence of an open.
            on_status({"it refused", StatusKind::vvdec_off});
            EXPECT_EQ(pass().decoding, HardwareDecoding{});
            progress(9, 10);
            progress(12, 10);
            const auto running = pass();
            EXPECT_EQ(running.phase, PassPhase::playing);
            EXPECT_EQ(running.frames, 12);
            EXPECT_EQ(running.length, 10);
            EXPECT_TRUE(running.past_length);
            return two_frames({"psnr"});
        });
    EXPECT_TRUE(reported.finished.contains(0));
}

TEST(JobRunner, TaskFailuresPreserveOtherScoresAndReportTheRightVideoCause) {
    const std::vector<VmafJob> jobs(8, cpu_and_gpu());
    const std::string short_video = "Only 120 of the 1440 frames expected could be compared";
    Reported reported;
    reported.run(jobs, [&](const auto& job, const VmafOptions& options, const auto&...) -> ComparisonResult {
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
    });

    ASSERT_EQ(reported.partial.size(), 1u);
    const Reported::Partial& first = reported.partial.at(0);
    EXPECT_EQ(first.result.metric_results.keys(), (Keys{"psnr", "xpsnr"}));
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
            cache(job, two_frames({"ssim"}));
            job.cached_result->frames_short = FramesShort{235, 240, 235, 240, 240, 240};
        }
        CancelToken cancel;
        Signal started, cancelled;
        Reported reported;
        reported.events.result_updated = [&](std::size_t, const ComparisonResult& result) {
            EXPECT_TRUE(result.has_metric("vmaf"));
            cancel.cancel();
            cancelled.send();
        };
        const auto& facts = reported.facts;
        reported.run({job},
            [&](const auto&, const VmafOptions& options, const auto& progress, const auto&, const CancelToken& token) {
                if (options.switches.on("vmaf")) {
                    EXPECT_TRUE(started.wait());
                    return two_frames({"vmaf"});
                }
                progress(5, 10);
                started.send();
                EXPECT_TRUE(cancelled.wait());
                EXPECT_TRUE(token.cancelled());
                throw Cancelled();
            }, cancel);

        EXPECT_EQ(reported.cancelled, 1);
        EXPECT_TRUE(reported.failed.empty());
        EXPECT_TRUE(reported.partial.empty());
        const auto& result = reported.finished.at(0);
        EXPECT_TRUE(result.has_metric("vmaf"));
        EXPECT_FALSE(result.has_metric("psnr"));
        EXPECT_EQ(result.frames_short, cached ? job.cached_result->frames_short : std::nullopt);
        const auto& last = reported.states.at(0);
        EXPECT_EQ(last.end, VideoEnd::canceled);
        EXPECT_EQ(result.has_metric("ssim"), cached);
        if (cached) continue;
        EXPECT_EQ(facts.at(0).metrics, (std::vector<std::pair<std::string, MetricOutcome>>{
                                       {"psnr", {metric_cancelled, ""}},
                                       {"xpsnr", {metric_cancelled, ""}},
                                       {"vmaf", {metric_calculated, ""}}}));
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
        reported.run({job}, no_ffmpeg,
            [&](const auto&, const Keys& keys, bool, const DirectTaskHooks& hooks, const auto&) -> DirectTaskOutput {
                if (!retry) hooks.on_cpu(keys);
                hooks.on_pass(1, 2, {"ssimulacra2"});
                hooks.on_pass_done(output_with({{"ssimulacra2", {0, 1}}}, 2));
                hooks.on_pass(2, 2, {"butteraugli"});
                if (retry) hooks.on_scores_dropped();
                cancel.cancel();
                throw Cancelled();
            }, retry, cancel);
        EXPECT_EQ(reported.cancelled, 1);
        if (retry) {
            EXPECT_EQ(reported.withdrawn, Keys{"ssimulacra2"});
            EXPECT_TRUE(reported.finished.empty());
        } else {
            EXPECT_EQ(reported.updates.load(), 1);
            ASSERT_EQ(reported.finished.size(), 1u);
            EXPECT_EQ(reported.finished.at(0).metric_results.keys(), Keys{"ssimulacra2"});
        }
    };
    check(TaskKind::direct_builtin, false);
    check(TaskKind::direct_builtin, true);
    check(TaskKind::vship_gpu, true);
}

void expect_pair(const ComparisonResult& result, const std::string& key, const std::vector<float>& values) {
    SCOPED_TRACE(key);
    const auto* series = result.metric_results.frame(key);
    ASSERT_NE(series, nullptr);
    EXPECT_EQ(series->key, key);
    EXPECT_EQ(series->frame, (std::vector<int>{0, 1}));
    EXPECT_EQ(series->time, (std::vector<double>{0, 1 / 24.0}));
    EXPECT_EQ(series->values, values);
}

// The cases below share the provisional VMAF and its withdrawal. Each test
// controls its own worker ordering and the reason to try another decoder.
struct VmafRetry {
    const test::DecodingTrusted trusted;
    Reported reported;
    std::atomic<int> runs = 0;
    std::atomic<bool> withdrawn = false;

    VmafRetry() {
        reported.events.scores_withdrawn = [this, record = reported.events.scores_withdrawn](
                                               std::size_t video, const MetricResultSet& scores) {
            record(video, scores);
            EXPECT_EQ(video, 0u);
            EXPECT_EQ(runs.load(), 1);
            EXPECT_FALSE(withdrawn.exchange(true));
            const auto* vmaf = scores.frame("vmaf");
            ASSERT_NE(vmaf, nullptr);
            EXPECT_EQ(vmaf->frame, (std::vector<int>{0, 1}));
            EXPECT_EQ(vmaf->time, (std::vector<double>{0, 1 / 24.0}));
            EXPECT_EQ(vmaf->values, (std::vector<float>{60, 70}));
        };
    }

    ComparisonResult score(const StatusCallback& status, bool unchecked = true) {
        const int attempt = ++runs;
        if (attempt == 1 && unchecked) note_ffmpeg_gpu_decoding({"cuda", std::nullopt}, status);
        if (attempt > 1) {
            EXPECT_EQ(attempt, 2);
            EXPECT_TRUE(withdrawn.load());
        }
        ComparisonResult result;
        const auto values = attempt == 1 ? std::vector<float>{60, 70} : std::vector<float>{80, 90};
        result.metric_results.add(FrameMetricResult{"vmaf", {0, 1}, {0, 1 / 24.0}, values, {}});
        return result;
    }
};

VmafJob vmaf_and_cpu_ssimulacra2() {
    return with_direct(job_of({{TaskKind::gpu_vmaf, {"vmaf"}}}), TaskKind::direct_builtin, {"ssimulacra2"});
}

DirectTaskOutput ssimulacra2_scores(float first, float second) {
    auto output = output_with({}, 2);
    output.metrics.add(FrameMetricResult{"ssimulacra2", {0, 1}, {0, 1 / 24.0}, {first, second}, {}});
    return output;
}

// Withdraw unchecked GPU pictures and outdated crops. Checked pictures remain valid.
TEST(JobRunner, AFinishedTaskOfPicturesFoundWrongIsMadeAgain) {
    enum class Case { by_ffmpeg, saved_before, other_bars, checked, cancelled, cancel_saved };
    for (const Case which : {Case::by_ffmpeg, Case::saved_before, Case::other_bars, Case::checked,
                             Case::cancelled, Case::cancel_saved}) {
        SCOPED_TRACE(static_cast<int>(which));
        const bool cancelled = which == Case::cancelled || which == Case::cancel_saved;
        VmafRetry vmaf;
        auto& reported = vmaf.reported;
        auto job = vmaf_and_cpu_ssimulacra2();
        job.options.crop_mode = CropMode::automatic;
        if (which == Case::saved_before || which == Case::cancel_saved) {
            cache(job, result_with({{"vmaf", {5, 6}}}));
            job.cached_result->source_crop = output_with({}).source_crop;
        }
        CancelToken cancel;
        std::atomic<bool> restored = false;
        Signal vmaf_shown;
        reported.events.result_updated = [&](std::size_t, const ComparisonResult& result) {
            if (cancelled) {
                EXPECT_FALSE(vmaf.withdrawn.load());
            }
            const auto* score = result.metric_results.frame("vmaf");
            if (score && score->frame == std::vector<int>{5, 6}) restored = true;
            vmaf_shown.send();
        };
        const std::optional<CropBox> bars_found_since =
            which == Case::other_bars ? CropBox{3840, 1600, 0, 280} : output_with({}).source_crop;
        std::atomic<int> direct_runs = 0;
        reported.run({job},
            [&](const auto&, const VmafOptions&, const auto&, const StatusCallback& on_status, const auto&) {
                auto result = vmaf.score(on_status, which != Case::other_bars && which != Case::checked);
                result.source_crop = output_with({}).source_crop;
                if (vmaf.runs == 2) {
                    const auto retry = test::pass_with(reported.latest(), "vmaf");
                    EXPECT_EQ(retry.phase, PassPhase::starting);
                    EXPECT_EQ(retry.restart, Restart::other_decoder);
                    EXPECT_EQ(retry.attempt, 2);
                    result.source_crop = bars_found_since;
                }
                return result;
            },
            [&](const auto&...) -> DirectTaskOutput {
                EXPECT_EQ(++direct_runs, 1);
                EXPECT_TRUE(vmaf_shown.wait());
                distrust_gpu_decoding("a wrong picture");
                if (cancelled) {
                    cancel.cancel();
                    throw Cancelled();
                }
                auto output = ssimulacra2_scores(71, 72);
                output.source_crop = bars_found_since;
                return output;
            }, false, cancel);
        const bool again = which != Case::checked && !cancelled;
        EXPECT_EQ(vmaf.runs.load(), again ? 2 : 1);
        EXPECT_EQ(direct_runs.load(), 1);
        EXPECT_EQ(restored.load(), which == Case::saved_before);
        EXPECT_EQ(reported.withdrawn, which == Case::checked ? Keys{} : Keys{"vmaf"});
        EXPECT_EQ(reported.cancelled, cancelled ? 1 : 0);
        EXPECT_EQ(reported.finished.size(), cancelled ? 0u : 1u);
        if (cancelled) continue;
        const auto& result = reported.finished.at(0);
        EXPECT_EQ(result.metric_results.keys(), (Keys{"vmaf", "ssimulacra2"}));
        expect_pair(result, "vmaf", again ? std::vector<float>{80, 90} : std::vector<float>{60, 70});
        expect_pair(result, "ssimulacra2", {71, 72});
    }
}

// A decoder failure invalidates the combined task, but a separate CVVDP pass stays valid.
TEST(JobRunner, OnlyFailedTasksUsingDistrustedPicturesAreRetried) {
    for (const bool together : {true, false}) {
        SCOPED_TRACE(together ? "combined Vship" : "separate Vship tasks");
        const test::DecodingTrusted trusted;
        const auto job = with_direct(job_of({{TaskKind::ffmpeg, {"psnr"}}}), TaskKind::vship_gpu,
                                     {"ssimulacra2", "cvvdp"});
        Signal retry_ready;
        Reported reported([&](std::size_t, const VideoState& state) {
            if (!together) return;  // Wait for CVVDP to start after the failed task in the split case.
            for (const auto& pass : state.passes) {
                if (std::ranges::find(pass.metrics, MetricPhase::failed, &MetricState::phase) != pass.metrics.end()) {
                    retry_ready.send();
                }
            }
        });
        reported.events.scores_withdrawn = [&, record = reported.events.scores_withdrawn](
                                               std::size_t video, const MetricResultSet& scores) {
            record(video, scores);
            EXPECT_EQ(video, 0u);
            const auto* discarded = scores.frame("ssimulacra2");
            ASSERT_NE(discarded, nullptr);
            const auto expected = together ? std::vector<float>{57, 61} : std::vector<float>{57};
            EXPECT_EQ(discarded->values, expected);
        };
        std::atomic<int> ssimulacra2_runs = 0;
        std::atomic<int> cvvdp_runs = 0;
        reported.run({job}, [&](const auto&...) {
            EXPECT_TRUE(retry_ready.wait());
            distrust_gpu_decoding("a wrong picture");
            ComparisonResult result;
            result.metric_results.add(FrameMetricResult{"psnr", {0, 1}, {0, 1 / 24.0}, {34, 39}, {}});
            if (!together) result.source_crop = output_with({}).source_crop;
            return result;
        },
        [&](const auto&, const Keys& keys, bool, const DirectTaskHooks& hooks, const auto&) -> DirectTaskOutput {
            if (!together && keys == Keys{"cvvdp"}) {
                ++cvvdp_runs;
                retry_ready.send();
                auto output = output_with({}, 2);
                output.metrics.add(SequenceMetricResult{"cvvdp", 7.25, {}, {0, 1}, {0, 1 / 24.0}, {7, 8}});
                return output;
            }
            EXPECT_EQ(keys, together ? (Keys{"ssimulacra2", "cvvdp"}) : Keys{"ssimulacra2"});
            if (++ssimulacra2_runs == 1) {
                note_ffmpeg_gpu_decoding({"cuda", std::nullopt}, hooks.on_status);
                auto provisional = output_with({}, together ? 2 : 1);
                provisional.metrics.add(together ? FrameMetricResult{"ssimulacra2", {0, 1}, {0, 1 / 24.0}, {57, 61}, {}}
                                                 : FrameMetricResult{"ssimulacra2", {0}, {0}, {57}, {}});
                hooks.on_pass_done(provisional);
                throw std::runtime_error("the device was lost");
            }
            auto output = ssimulacra2_scores(82, 89);
            if (together) {
                output.metrics.add(SequenceMetricResult{"cvvdp", 8.75, {}, {0, 1}, {0, 1 / 24.0}, {8, 9}});
            }
            return output;
        }, together);
        EXPECT_EQ(ssimulacra2_runs, 2);
        EXPECT_EQ(cvvdp_runs, together ? 0 : 1);
        EXPECT_EQ(reported.withdrawn, Keys{"ssimulacra2"});
        ASSERT_EQ(reported.finished.size(), 1u);
        const auto& result = reported.finished.at(0);
        EXPECT_EQ(result.metric_results.keys(), (Keys{"psnr", "ssimulacra2", "cvvdp"}));
        expect_pair(result, "psnr", {34, 39});
        expect_pair(result, "ssimulacra2", {82, 89});
        const auto* sequence = result.metric_results.sequence("cvvdp");
        ASSERT_NE(sequence, nullptr);
        EXPECT_EQ(sequence->score, together ? 8.75 : 7.25);
        EXPECT_EQ(sequence->frame, (std::vector<int>{0, 1}));
        EXPECT_EQ(sequence->time, (std::vector<double>{0, 1 / 24.0}));
        const auto timeline = together ? std::vector<float>{8, 9} : std::vector<float>{7, 8};
        EXPECT_EQ(sequence->values, timeline);
    }
}

// A video found to end early by one of Vship's metrics fails the others waiting too, without decoding it again.
TEST(JobRunner, AVideoCutShortIsFoundOnce) {
    const auto job = with_direct(job_of({}), TaskKind::vship_gpu, {"ssimulacra2", "cvvdp"});
    Reported reported;
    int runs = 0;
    reported.run({job}, no_ffmpeg, [&runs](const auto&...) -> DirectTaskOutput {
        ++runs;
        throw ComparisonCutShortError("Only 120 of the 1440 frames expected could be compared");
    }, false, {}, gpu_pass_alone);
    EXPECT_EQ(runs, 1);
    EXPECT_EQ(reported.causes.at(0), FailureCause::cut_short);
}

// A task made again starts while the later videos' tasks of the other queue run, though its own queue had run out.
TEST(JobRunner, ATaskMadeAgainDoesNotWaitForTheVideosAfter) {
    VmafRetry vmaf;
    auto& reported = vmaf.reported;
    std::vector<VmafJob> jobs{vmaf_and_cpu_ssimulacra2(),
                              with_direct(job_of({}), TaskKind::direct_builtin, {"ssimulacra2"})};
    jobs[0].distorted_info.path = "first.mkv";
    jobs[1].distorted_info.path = "second.mkv";
    Signal shown, restarted;
    std::atomic<int> direct_runs = 0;
    reported.events.result_updated = [&](std::size_t video, const ComparisonResult& result) {
        if (video == 0 && result.has_metric("vmaf") && vmaf.runs == 1) shown.send();
    };
    reported.run(jobs,
        [&](const auto& job, const VmafOptions&, const auto&, const StatusCallback& on_status, const auto&) {
            EXPECT_EQ(job.distorted_info.path, "first.mkv");
            auto result = vmaf.score(on_status);
            if (vmaf.runs == 2) restarted.send();
            return result;
        },
        [&](const auto& job, const Keys& keys, const auto&...) {
            EXPECT_EQ(keys, Keys{"ssimulacra2"});
            const int pass = ++direct_runs;
            if (pass == 1) {
                EXPECT_EQ(job.distorted_info.path, "first.mkv");
                EXPECT_TRUE(shown.wait());
                distrust_gpu_decoding("a wrong picture");
                return ssimulacra2_scores(71, 72);
            }
            EXPECT_EQ(pass, 2);
            EXPECT_EQ(job.distorted_info.path, "second.mkv");
            EXPECT_TRUE(restarted.wait());  // The retry cannot depend on this video's completion.
            return ssimulacra2_scores(41, 42);
        });
    EXPECT_EQ(vmaf.runs.load(), 2);
    EXPECT_EQ(direct_runs.load(), 2);
    EXPECT_EQ(reported.withdrawn, Keys{"vmaf"});
    ASSERT_EQ(reported.finished.size(), 2u);
    const auto& first = reported.finished.at(0);
    const auto& second = reported.finished.at(1);
    EXPECT_EQ(first.metric_results.keys(), (Keys{"vmaf", "ssimulacra2"}));
    EXPECT_EQ(second.metric_results.keys(), Keys{"ssimulacra2"});
    expect_pair(first, "vmaf", {80, 90});
    expect_pair(first, "ssimulacra2", {71, 72});
    expect_pair(second, "ssimulacra2", {41, 42});
}

TEST(JobRunner, AVideosFactsSayHowItsMetricsCameOutAndHowLongItsPassesTook) {
    VmafJob job = cpu_and_gpu();
    job.metric_keys.emplace_back("ssim");
    cache(job, two_frames({"ssim"}));
    job.distorted_info = full_hd("encode.mkv", "yuv444p");
    job.distorted_info.codec_name = "hevc";
    std::atomic<int> now = 100;
    CancelToken cancel([&now] { return now.load(); });
    Reported reported;
    const std::string why = "its picture size changes partway through";
    const HardwareDecoding decode{"cuda", std::nullopt};
    reported.run({job},
        [&](const auto&, const VmafOptions& options, const auto& progress, const auto& status, const auto&) {
            if (options.switches.on("vmaf")) {
                throw VmafRunError("Vulkan ran out of memory.");
            }
            RunStatus planned{"", StatusKind::decoding_why};
            planned.decoding_why = {"", why};
            status(planned);
            status({"Calculating", StatusKind::step, Activity::none, Restart::none, decode});
            now += 1;
            progress(24, 48);
            cancel.pause();
            now += 2;
            cancel.resume();
            now += 1;
            progress(40, 48);  // the last report comes before the end
            auto result = two_frames({"psnr", "xpsnr"});
            result.compared_frame_count = 48;
            return result;
        }, cancel);

    const auto& video = reported.facts.at(0);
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
    // Two active seconds and 24 frames before the first progress report.
    // The paused fake has scoring progress but no native decoder timestamps.
    EXPECT_EQ(
        *cpu,
        (PassTiming{
            TaskKind::ffmpeg, {"psnr", "xpsnr"}, Device::cpu, 4.0, 2.0, 1.0, 48, 24.0, "done", decode, {"", why}, {}, std::nullopt}));
    const auto& shown = reported.states.at(0);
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

TEST(JobRunner, RunRecordUsesThePairedRangeAndActuallyScoredFrames) {
    using Json = nlohmann::ordered_json;
    RunFacts facts;
    auto& settings = facts.settings;
    settings.source.fps = settings.test.fps = 24;
    settings.source.nb_frames = 1440;
    settings.test.nb_frames = 720;
    settings.metrics = {"cvvdp"};
    auto& options = settings.options;
    const auto record = [&](const ComparisonResult* result = nullptr) {
        Json entry;
        add_video_record(entry, &facts, result, "");
        return entry.at("settings");
    };
    const auto seconds = [&](long long start) {
        options.set_compared_range({start, 1400, RangeUnit::frames});
        return record().at("range").at("cvvdp_seconds");
    };
    options.leads.source = 720;
    EXPECT_EQ(seconds(1000), (Json{{"start", 42}, {"end", 58}}));
    EXPECT_EQ(seconds(500), (Json{{"start", 30}, {"end", 58}}));
    options.resample_test = ResampleTarget{1280, "720p"};
    settings.test.nb_frames = 1440;
    EXPECT_EQ(seconds(500), (Json{{"start", 21}, {"end", 58}}));

    // A sequence's whole seconds may start earlier than the frame metrics.
    options = VmafOptions{};
    settings.metrics.clear();
    options.leads.source = 24;
    const auto compared = [&](const ComparisonResult& result) { return record(&result).at("compared_frames"); };
    const auto every = frame_indices(24, 72);
    auto mixed = result_with({{"psnr", frame_indices(25, 72, 5)}, {"ssimulacra2", every}});
    mixed.compared_frame_count = 48;
    mixed.leads.source = 24;
    options.n_subsample = 5;
    EXPECT_EQ(compared(mixed)["first"], 24);
    options.n_subsample = 1;
    auto led = result_with({{"psnr", every}});
    led.compared_frame_count = 48;
    led.leads.source = 24;
    led.metric_results.add(SequenceMetricResult{"cvvdp", 9, {}, {0, 24, 48}, {}, {9, 9, 9}});
    EXPECT_EQ(compared(led), (Json{{"first", 24}, {"last", 71}, {"count", 48}}));

    // Without frame scores the result's lead and the sampling cadence set the first index.
    options.set_compared_range({10, 72, RangeUnit::frames});
    ComparisonResult whole;
    whole.metric_results.add(SequenceMetricResult{"cvvdp", 9.5, {}, {}, {}, {}});
    whole.leads.source = 24;
    whole.compared_frame_count = 48;
    EXPECT_EQ(scored_frame_count(whole), 48);
    EXPECT_EQ(compared(whole)["first"], 24);
    options.n_subsample = 5;
    EXPECT_EQ(compared(whole)["first"], 25);
    whole.leads.source = 0;
    options.n_subsample = 1;
    EXPECT_EQ(compared(whole)["first"], 10);

    options.leads.source = 0;
    options.n_subsample = 7;
    options.set_compared_range({100, 0, RangeUnit::frames});
    const auto seventh = frame_indices(105, 240, 7);
    auto sampled = result_with({{"vmaf", seventh}, {"psnr", seventh}});
    sampled.compared_frame_count = 140;
    EXPECT_EQ(compared(sampled), (Json{{"first", 105}, {"last", 238}, {"count", 20}}));
    EXPECT_EQ(scored_frame_count(sampled), 20);
}

TEST(MetricResults, SnapshotsKeepTheirSeriesAndUseRegistryOrderForTheFrameAxis) {
    auto scores = result_with({{"xpsnr", {0, 1, 2, 3}}, {"vmaf", {0, 3}}}).metric_results;
    SequenceMetricResult video{"cvvdp", 9, {}, {}, {}, {}};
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

TEST(JobRunner, OnlyAnEntirelyOffloadedPassCountsAsGpu) {
    for (const auto& [keys, on] : {std::pair{Keys{"ms_ssim"}, Device::gpu},
                                   std::pair{Keys{"psnr", "ms_ssim"}, Device::cpu}}) {
        SCOPED_TRACE(testing::PrintToString(keys));
        Reported reported;
        reported.run({job_of({{TaskKind::ffmpeg, keys}})},
            [&keys](const auto&, const VmafOptions&, const auto&, const StatusCallback& status, const auto&) {
                status({metrics_on_gpu_text(keys, {"ms_ssim"}), StatusKind::metrics_on_gpu});
                return two_frames(keys);
            });
        const auto& passes = reported.facts.at(0).passes;
        ASSERT_EQ(passes.size(), 1u);
        EXPECT_EQ(passes.front().on, on);
    }
}

TEST(JobRunner, AYuvMetricsPlanesAreShownAsIt) {
    MetricTask gpu{TaskKind::gpu_vmaf, {"vmaf", "vmaf_yuv_u", "vmaf_yuv_v"}};
    gpu.beside_vmaf = {"vmaf_yuv_u", "vmaf_yuv_v"};
    gpu.gpu_planned = gpu.beside_vmaf;
    // PSNR on the CPU, finishing after VMAF's pass, so that the line shows that pass done.
    VmafJob job = job_of({gpu, {TaskKind::ffmpeg, {"psnr"}}});
    job.metric_keys = {"vmaf", "psnr", "vmaf_yuv"};
    int running_groups = 0;
    bool done = false;
    Reported reported([&](std::size_t, const VideoState& state) {
        for (const DeviceSummary& place : view_of(state).places) {
            EXPECT_EQ(place.metrics, place.place == Device::gpu ? 2 : 1);
            if (place.place == Device::gpu) {
                done = place.groups.empty();
                for (const auto& group : place.groups) {
                    EXPECT_EQ(group.names, (Keys{"VMAF v0.6.1", "VMAF YUV"}));
                    ++running_groups;
                }
            }
        }
    });
    Signal gpu_done;
    reported.events.result_updated = [&](std::size_t, const ComparisonResult&) { gpu_done.send(); };
    reported.run({job},
        [&](const auto&, const VmafOptions& options, const auto& progress, const auto& status, const auto&) {
            if (!options.switches.on("vmaf")) {
                EXPECT_TRUE(gpu_done.wait());
                return two_frames({"psnr"});
            }
            status({metrics_on_gpu_text(gpu.beside_vmaf, gpu.gpu_planned), StatusKind::metrics_on_gpu});
            progress(1, 2);
            return two_frames(gpu.metric_keys);
        });
    EXPECT_GE(running_groups, 2);
    EXPECT_TRUE(done);
}

TEST(JobRunner, CpuAndGpuLanesOverlapAndPreserveQueueOrder) {
    auto cpu = job_of({{TaskKind::ffmpeg, {"psnr"}}});
    auto gpu = job_of({{TaskKind::gpu_vmaf, {"vmaf"}}});
    auto engine = job_of({{TaskKind::ffmpeg, {"ms_ssim"}}});
    engine.tasks.front().engine_lane = true;
    std::vector<VmafJob> jobs{cpu, cpu, cpu, gpu, engine};
    jobs[2].options.n_threads = 5;
    Meeting rounds[2];
    struct Lane {
        std::atomic<int> running = 0, next = 0;
    } processors, graphics;
    Reported reported;
    reported.run(jobs, [&](const auto& job, const VmafOptions& options, const auto&...) {
        const auto index = &job - jobs.data();
        auto& lane = index < 3 ? processors : graphics;
        EXPECT_EQ(++lane.running, 1);
        const int round = lane.next++;
        EXPECT_EQ(index, index < 3 ? round : 3 + round);
        EXPECT_EQ(options.n_threads, index == 2 ? 5 : 0);
        if (round < 2) rounds[round].meet();
        --lane.running;
        return two_frames(options.requested_metrics());
    });
    EXPECT_EQ(reported.finished.size(), jobs.size());
}

VmafJob vmaf_and_vship(const Keys& keys = {"ssimulacra2", "butteraugli"}) {
    return with_direct(job_of({{TaskKind::gpu_vmaf, {"vmaf"}}}), TaskKind::vship_gpu, keys);
}

// One task publishes SSIMULACRA2 before Butteraugli fails. Separate tasks publish both, then replace
// Butteraugli's provisional frame with the full series.
TEST(JobRunner, VshipKeepsCompletedScoresAndReplacesProvisionalOnes) {
    const auto groups = [](const VideoState& state) {
        std::vector<Keys> all;
        for (const auto& pass : state.passes) {
            auto& group = all.emplace_back();
            for (const auto& metric : pass.metrics) group.push_back(metric.key);
        }
        return all;
    };
    const Keys metrics{"ssimulacra2", "butteraugli"};
    for (const bool together : {false, true}) {
        SCOPED_TRACE(together ? "combined" : "split");
        std::atomic<int> now = 100;
        std::vector<Keys> asked;
        std::vector<Keys> initial;
        Reported reported([&](std::size_t, const VideoState& state) {
            if (initial.empty()) initial = groups(state);
            for (const auto& pass : state.passes) {
                if (pass.phase == PassPhase::ended && pass.frames > 0) {
                    EXPECT_EQ(pass.fps, 12.0);
                }
            }
        });
        // Both tasks use the same serial GPU lane.
        ComparisonResult latest;
        reported.events.result_updated = [&](std::size_t, const ComparisonResult& result) { latest = result; };
        reported.run({vmaf_and_vship()}, score_vmaf,
            [&](const auto&, const Keys& keys, bool combined, const DirectTaskHooks& hooks, const auto&) {
                EXPECT_EQ(combined, together);
                asked.push_back(keys);
                auto first = output_with({{"ssimulacra2", {0, 1}}}, 2);
                if (!together) {
                    if (keys == Keys{"ssimulacra2"}) return first;
                    hooks.on_pass_done(output_with({{"butteraugli", {0}}}, 1));
                    expect_frames(latest, "ssimulacra2", {0, 1});
                    expect_frames(latest, "butteraugli", {0});
                    return output_with({{"butteraugli", {0, 1}}}, 2);
                }
                EXPECT_EQ(initial, (std::vector<Keys>{{"vmaf"}, metrics}));
                hooks.on_pass(1, 2, {"ssimulacra2"});
                hooks.on_progress(24, 96);
                now += 2;
                hooks.on_progress(48, 96);
                hooks.on_pass_done(output_with({{"ssimulacra2", {0, 1}}}, 20));
                expect_frames(latest, "ssimulacra2", {0, 1});
                const auto done = test::pass_with(reported.latest(), "ssimulacra2");
                EXPECT_EQ(done.phase, PassPhase::ended);
                EXPECT_EQ(done.fps, 12.0);  // 24 frames in two seconds, including frames outside the scored range.
                hooks.on_pass(2, 2, {"butteraugli"});
                first.failures = {{"butteraugli", "out of GPU memory"}};
                return first;
            }, together, CancelToken([&] { return now.load(); }));

        if (together) {
            EXPECT_EQ(asked, std::vector<Keys>{metrics});
            EXPECT_EQ(groups(reported.latest()), (std::vector<Keys>{{"vmaf"}, {"ssimulacra2"}, {"butteraugli"}}));
            const auto& partial = reported.partial.at(0);
            EXPECT_EQ(partial.result.metric_results.keys(), (Keys{"vmaf", "ssimulacra2"}));
            EXPECT_EQ(partial.message, "Butteraugli failed: out of GPU memory");
            EXPECT_EQ(partial.failures, (MetricFailures{{"butteraugli", "out of GPU memory"}}));
        } else {
            EXPECT_EQ(asked, (std::vector<Keys>{{"ssimulacra2"}, {"butteraugli"}}));
            const auto& result = reported.finished.at(0);
            EXPECT_EQ(result.metric_results.keys(), (Keys{"vmaf", "ssimulacra2", "butteraugli"}));
            expect_frames(result, "butteraugli", {0, 1});
        }
    }
}

TEST(JobRunner, AMetricFailedInAPassOfAFailedTaskKeepsThePassesReason) {
    Reported reported;
    const auto& facts = reported.facts;
    reported.run({vmaf_and_vship()}, score_vmaf,
        [](const auto&, const Keys&, bool, const DirectTaskHooks& hooks, const auto&) -> DirectTaskOutput {
            hooks.on_pass(1, 2, {"butteraugli"});
            DirectTaskOutput output = output_with({}, 2);
            output.failures = {{"butteraugli", "out of GPU memory"}};
            hooks.on_pass_done(output);
            throw DirectRunError("Vship stopped.");
        }, true);

    ASSERT_EQ(reported.partial.size(), 1u);
    const Reported::Partial& partial = reported.partial.at(0);
    EXPECT_TRUE(partial.result.has_metric("vmaf"));
    EXPECT_EQ(partial.message,
              "SSIMULACRA2, Butteraugli failed: Vship stopped.\nButteraugli failed: out of GPU memory");
    EXPECT_EQ(partial.failures,
              (MetricFailures{{"ssimulacra2", "Vship stopped."}, {"butteraugli", "out of GPU memory"}}));
    ASSERT_EQ(facts.size(), 1u);
    EXPECT_EQ(facts.at(0).metrics, (std::vector<std::pair<std::string, MetricOutcome>>{
                                    {"vmaf", {metric_calculated, ""}},
                                    {"ssimulacra2", {metric_failed, "Vship stopped."}},
                                    {"butteraugli", {metric_failed, "out of GPU memory"}}}));
}

VmafJob job_with_vship_beside() {
    VmafJob job = vmaf_and_vship({"ssimulacra2"});
    job.tasks[0].hosts_side_scorers = true;
    job.gpu_answers.vship_beside = true;
    return job;
}

// An isolated run skips physical Vulkan device enumeration until a worker
// has proved the device. These fake scorers only need the fixed budget.
struct IsolatedScorers {
    std::optional<std::filesystem::path> previous = isolation_program();
    IsolatedScorers() { set_isolation_program(platform::executable_path()); }
    ~IsolatedScorers() { set_isolation_program(previous); }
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
        int own_passes = 0;
        reported.run({job},
            [&](const auto&, const VmafOptions& options, const auto& progress, const auto& status, const auto&) {
                progress(10, 100);
                EXPECT_TRUE(options.cvvdp_beside.same_as(job.cvvdp));
                ComparisonResult result;
                result.metric_results.add(FrameMetricResult{"vmaf", {0, 1}, {0, 1 / 24.0}, {91, 93}, {}});
                if (trial == low_memory) {
                    EXPECT_TRUE(options.vship_beside.empty());
                    return result;
                }
                EXPECT_EQ(options.vship_beside, Keys{"ssimulacra2"});
                if (trial == shared) {
                    result.metric_results.add(FrameMetricResult{"ssimulacra2", {0, 1}, {0, 1 / 24.0}, {65, 69}, {}});
                    return result;
                }
                if (trial == no_model) throw VmafRunError("no model");
                if (trial == cpu) {
                    status({.text = "VMAF on the CPU",
                            .kind = StatusKind::gpu_vmaf_failed,
                            .restart = Restart::gpu_error,
                            .restarting = {"vmaf"},
                            .to_cpu = {"vmaf"}});
                }
                result.metric_failures["ssimulacra2"] = "FFmpeg decodes the videos";
                return result;
            },
            [&](const auto&, const Keys& keys, bool, const DirectTaskHooks& hooks, const auto&) {
                ++own_passes;
                EXPECT_EQ(keys, Keys{"ssimulacra2"});
                if (trial == low_memory || trial == retry) {
                    EXPECT_TRUE(reported.has_scores({"vmaf"}));
                }
                const auto said = test::said_of(reported.latest());
                if (trial == retry) {
                    EXPECT_TRUE(said.starts_with("Starting over after an error"));
                }
                if (trial == cpu) {
                    EXPECT_NE(said.find("CPU metrics done"), std::string::npos);
                }
                hooks.on_pass(1, 1, keys);
                if (trial == no_gpu) throw DirectRunError("no GPU");
                if (trial == cancelled) {
                    cancel.cancel();
                    throw Cancelled();
                }
                auto output = ssimulacra2_scores(74, 78);
                hooks.on_pass_done(output);
                return output;
            }, false, cancel);

        EXPECT_EQ(own_passes, trial == shared ? 0 : 1);
        const auto& passes = reported.facts.at(0).passes;
        Keys outcomes;
        for (const auto& pass : passes) outcomes.push_back(pass.end);
        ASSERT_EQ(outcomes, ends);
        if (trial == retry) {
            EXPECT_EQ(passes[0].task, TaskKind::gpu_vmaf);
            EXPECT_EQ(passes[0].metric_keys, Keys{"vmaf"});
            EXPECT_EQ(passes[0].on, Device::gpu);
            EXPECT_EQ(passes[1].task, TaskKind::vship_gpu);
            EXPECT_EQ(passes[1].metric_keys, Keys{"ssimulacra2"});
            EXPECT_EQ(passes[1].on, Device::gpu);
        }
        if (!failures.empty()) {
            EXPECT_EQ(reported.partial.at(0).failures, failures);
        }
        const auto& result = failures.empty() ? reported.finished.at(0) : reported.partial.at(0).result;
        Keys kept;
        if (trial != no_model) {
            kept.push_back("vmaf");
            expect_pair(result, "vmaf", {91, 93});
        }
        if (trial != no_gpu && trial != cancelled) {
            kept.push_back("ssimulacra2");
            const std::vector<float> values = trial == shared ? std::vector<float>{65, 69} : std::vector<float>{74, 78};
            expect_pair(result, "ssimulacra2", values);
        }
        EXPECT_EQ(result.metric_results.keys(), kept);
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

// If memory runs short, move the most expensive metric into its own pass first.
TEST(JobRunner, TheMetricThatTakesTheMostMemoryLeavesVmafsPassFirst) {
    VmafJob job = job_with_vship_beside();
    job.metric_keys = {"vmaf", "ssimulacra2", "butteraugli"};
    job.tasks[1].metric_keys = {"ssimulacra2", "butteraugli"};
    job.source_info = full_hd("reference.mkv", "yuv420p10le");
    job.distorted_info = full_hd("test.mkv", "yuv420p10le");
    const std::vector<MetricTask> tasks = merge_shared_passes(arrange_gpu_tasks(job.tasks, false, 1920, 1080),
                                                           true, true, 1920, 1080);
    const IsolatedScorers apart;
    // Just too little for all
    const test::ScopedVariable memory("VML_GPU_MEMORY_BUDGET_MB",
                                      std::to_string(tasks[0].gpu_cost.memory_mb + gpu_memory_reserve_mb - 50));
    Reported reported;
    reported.run({job}, [](const auto&, const VmafOptions& options, const auto&...) {
        EXPECT_EQ(options.vship_beside, Keys{"ssimulacra2"});
        return two_frames({"vmaf", "ssimulacra2"});
    }, [](const auto&, const Keys& keys, const auto&...) {
        EXPECT_EQ(keys, Keys{"butteraugli"});
        return output_with({{"butteraugli", {0, 1}}}, 2);
    });
    EXPECT_EQ(reported.finished.at(0).metric_results.keys(), job.metric_keys);
}

TEST(JobRunner, AWithdrawalAfterTheHandOverLeavesVshipsScores) {
    const IsolatedScorers apart;
    VmafRetry vmaf;
    auto& reported = vmaf.reported;
    std::atomic<int> vship_runs = 0;
    reported.run({job_with_vship_beside()},
        [&](const auto&, const VmafOptions& options, const auto&, const StatusCallback& on_status, const auto&) {
            auto result = vmaf.score(on_status);
            if (vmaf.runs == 1) {
                EXPECT_EQ(options.vship_beside, Keys{"ssimulacra2"});
                result.metric_failures["ssimulacra2"] = "FFmpeg decodes the videos";
            } else {
                EXPECT_EQ(vship_runs.load(), 1);
                EXPECT_TRUE(options.vship_beside.empty());
            }
            return result;
        },
        [&](const auto&, const Keys& keys, const auto&...) {
            EXPECT_EQ(vmaf.runs.load(), 1);
            EXPECT_EQ(++vship_runs, 1);
            EXPECT_EQ(keys, Keys{"ssimulacra2"});
            distrust_gpu_decoding("a wrong picture");
            return ssimulacra2_scores(71, 72);
        });
    EXPECT_EQ(vmaf.runs.load(), 2);
    EXPECT_EQ(vship_runs.load(), 1);
    EXPECT_EQ(reported.withdrawn, Keys{"vmaf"});
    ASSERT_EQ(reported.finished.size(), 1u);  // not partly failed
    const auto& result = reported.finished.at(0);
    EXPECT_EQ(result.metric_results.keys(), (Keys{"vmaf", "ssimulacra2"}));
    expect_pair(result, "vmaf", {80, 90});
    expect_pair(result, "ssimulacra2", {71, 72});
}

// Two 10-second videos at 24 fps. Count actual frames only when the scored span looks short.
TEST(JobRunner, CountOnlySuspiciouslyShortPairsAndRememberRefusedCounts) {
    auto job = job_of({{TaskKind::ffmpeg, {"psnr"}}});
    job.source_info.path = "reference.mkv";
    job.distorted_info.path = "encode.mkv";
    job.source_info.duration = job.distorted_info.duration = 10;
    job.source_info.fps = job.distorted_info.fps = 24;
    const auto short_frames = frame_indices(0, 235);
    int counted = 0;
    const auto check = [&](const std::vector<int>& frames, int source, int test) {
        Reported reported;
        if (source > 0) {
            reported.events.count_frames = [&](const VideoInfo& video) {
                ++counted;
                return video.path == job.source_info.path ? source : test;
            };
        }
        reported.run({job}, [&](const auto&...) {
            auto result = result_with({{"psnr", frames}});
            result.source_info = job.source_info;
            result.distorted_info = job.distorted_info;
            result.leads = job.options.pair_leads();
            return result;
        });
        return reported.finished.at(0).frames_short;
    };

    FramesShort refused{235, 240, std::nullopt, std::nullopt, 240, 240};
    EXPECT_EQ(check(short_frames, 0, 0), refused);
    EXPECT_EQ(check(short_frames, 235, 240), (FramesShort{235, 240, 235, 240, 240, 240}));
    EXPECT_TRUE(check(short_frames, 235, 235).value().in_step());
    refused.counts_refused = true;  // The probe returned fields instead of frames.
    EXPECT_EQ(check(short_frames, 470, 240), refused);
    EXPECT_EQ(counted, 6);
    job.cached_result = result_with({{"psnr", short_frames}});
    job.cached_result->frames_short = refused;
    EXPECT_EQ(check(short_frames, 470, 240), refused);
    job.cached_result.reset();
    job.options.range_end = 5;
    EXPECT_FALSE(check(short_frames, 235, 240));
    job.options.range_end = 0;
    EXPECT_FALSE(check(frame_indices(0, 240, 2), 235, 240));
    EXPECT_EQ(counted, 6);
    job.options.leads.source = 20;
    EXPECT_EQ(check(frame_indices(20, 200), 200, 219), (FramesShort{180, 220, 180, 219, 220, 240}));
    job.options.leads.source = 22;
    job.options.n_subsample = 5;
    EXPECT_FALSE(check(frame_indices(25, 240, 5), 240, 240));  // rounded first multiple
}

// Frames 0 and 1 of the reference correspond to the last two frames of a five-frame encode.
TEST(JobRunner, PartialBitrateIsReusedOnlyForTheSameTestFrames) {
    auto job = job_of({{TaskKind::ffmpeg, {"psnr"}}});
    job.distorted_info.path = "encode.mkv";
    job.source_info.fps = job.distorted_info.fps = 24;
    job.source_info.nb_frames = 2;
    job.distorted_info.nb_frames = 5;
    job.options.leads.test = 3;
    auto fresh = two_frames({"psnr"});
    fresh.source_info = job.source_info;
    fresh.distorted_info = job.distorted_info;
    fresh.leads.test = 3;
    job.cached_result = fresh;
    job.cached_result->scored_bit_rate = 77000;

    const auto check = [&](int saved_lead, bool fail, std::optional<long long> expected) {
        SCOPED_TRACE(testing::Message() << "saved lead=" << saved_lead << " read failure=" << fail);
        job.cached_result->leads.test = saved_lead;
        int reads = 0;
        Reported reported;
        reported.events.part_bit_rate = [&](const VideoInfo& video, long long first, long long end, const CancelToken&) {
            ++reads;
            EXPECT_EQ(video.path, job.distorted_info.path);
            EXPECT_EQ(first, 3);
            EXPECT_EQ(end, 5);
            EXPECT_EQ(reported.latest().step, VideoStep::reading_bitrate);
            if (fail) throw std::runtime_error("packet read failed");
            return 82000LL;
        };
        reported.run({job}, [&](const auto&...) { return fresh; });
        EXPECT_EQ(reads, saved_lead == 3 ? 0 : 1);
        const auto& result = reported.finished.at(0);
        EXPECT_TRUE(result.has_metric("psnr"));
        EXPECT_EQ(result.scored_bit_rate, expected);
    };
    check(3, false, 77000);
    check(2, false, 82000);
    check(2, true, std::nullopt);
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
    reported.run({first, display}, no_ffmpeg, [](const auto&, const Keys& keys, const auto&...) {
        return keys == Keys{"cvvdp"} ? output_with({{"cvvdp", {0, 1}}}, 2)
                                     : output_with({{"ssimulacra2", {0, 3, 6}}}, 9);
    });

    ASSERT_EQ(reported.finished.size(), 2u);
    const ComparisonResult& result = reported.finished.at(0);
    EXPECT_EQ(result.source, std::filesystem::path("reference.mkv"));
    EXPECT_EQ(result.distorted, std::filesystem::path("named encode.mkv"));
    EXPECT_EQ(result.fps, 25.0);  // the source's
    EXPECT_EQ(result.compared_frame_count, 9);
    EXPECT_EQ(result.source_crop, (CropBox{3840, 1608, 0, 276}));
    expect_frames(result, "ssimulacra2", {0, 3, 6});
    EXPECT_EQ(reported.finished.at(1).distorted, *display.result_distorted_path);
    EXPECT_TRUE(reported.finished.at(1).resample_target);
}

TEST(JobRunner, SavedVmafRequiresMatchingCropsAndUsesCurrentGrainMetadata) {
    auto stale = with_direct(job_of({}), TaskKind::vship_gpu, {"ssimulacra2"});
    stale.metric_keys = {"vmaf", "ssimulacra2"};
    cache(stale, result_with({{"vmaf", {0, 3, 6}}}, "version=vmaf_v0.6.1"));
    stale.cached_result->source_crop = CropBox{3840, 1600, 0, 280};

    // The score predates grain detection. Reusing it must preserve the new run's cache identity.
    auto matching = stale;
    const CropBox current{3840, 1608, 0, 276};
    matching.cached_result->source_crop = current;
    matching.source_info.film_grain = 0u;
    matching.distorted_info.film_grain = film_grain_h274;
    matching.distorted_info.with_film_grain = false;
    Reported reported;
    reported.run({matching, stale}, no_ffmpeg, [](const auto&...) {
        return output_with({{"ssimulacra2", {0, 3, 6}}}, 9);
    });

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

    // The sharing cases below have one metric per task. A missing task is not evidence of separate decoding.
    void expect_hosts(const Keys& asked, const Keys& side, const Keys& engine = {}) const {
        SCOPED_TRACE(testing::PrintToString(asked));
        Keys planned, side_hosts, engine_hosts;
        for (const auto& task : tasks(asked)) {
            append(planned, task.metric_keys);
            if (task.hosts_side_scorers) append(side_hosts, task.metric_keys);
            if (task.hosts_engine_lane) append(engine_hosts, task.metric_keys);
            if (task.hosts_others()) {
                const bool vmaf = task.metric_keys == Keys{"vmaf"};
                EXPECT_EQ(task.kind, vmaf ? TaskKind::gpu_vmaf : TaskKind::ffmpeg);
                EXPECT_EQ(task.engine_lane, !vmaf);
            }
        }
        EXPECT_TRUE(std::ranges::is_permutation(planned, asked)) << testing::PrintToString(planned);
        EXPECT_EQ(side_hosts, side);
        EXPECT_EQ(engine_hosts, engine);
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
    p.expect(asked, {}, saved_scores(asked));
    p.expect(asked, {{ffmpeg, {"psnr"}}, {vship_gpu, {"butteraugli"}}}, saved_scores({"vmaf", "ssimulacra2"}));
    p.expect(asked, {{vship_gpu, {"ssimulacra2"}}}, saved_scores({"vmaf", "psnr", "butteraugli"}));
    p.expect({"vmaf", "vmaf_neg", "vmaf_v1", "psnr", "ssim", "xpsnr"}, {{ffmpeg, {"vmaf_neg", "xpsnr"}, Work::heavy}},
             saved_scores({"vmaf", "vmaf_v1", "psnr", "ssim"}));

    p.expect({"vmaf", "psnr", "vmaf_yuv", "vmaf_yuv_y"}, {{ffmpeg, {"vmaf", "psnr"}, Work::heavy}},
             saved_scores({"vmaf_yuv"}));
    const Keys yuv{"psnr_yuv", "ssim_yuv"};
    const Planner uncached;
    uncached.expect(yuv, {{ffmpeg, {"psnr_yuv", "psnr_yuv_y", "psnr_yuv_u", "psnr_yuv_v",
                                    "ssim_yuv", "ssim_yuv_y", "ssim_yuv_u", "ssim_yuv_v"}, Work::engine}});
    uncached.expect(yuv, {{ffmpeg, {"ssim_yuv", "ssim_yuv_y", "ssim_yuv_u", "ssim_yuv_v"}, Work::engine}},
                    saved_scores({"psnr_yuv"}));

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

    // PSNR converts both sides to one depth. 3-SSIM needs the original luma from each.
    const Keys keys{"psnr", "3ssim"};
    p.expect_hosts(keys, {"psnr"});
    p.test = full_hd("encode10.mkv", "yuv420p10le");
    p.expect_hosts(keys, {});
    p.test = full_hd("encode.mkv");
    VmafOptions skipping;
    skipping.n_subsample = 3;
    EXPECT_TRUE(structural_can_share(keys, p.source, p.test, skipping));
    VideoInfo disc = p.source;
    disc.chroma_location = "topleft";  // As UHD discs are marked.
    EXPECT_TRUE(structural_can_share(keys, disc, p.test, skipping));
    skipping.set_compared_range({60, 120, RangeUnit::frames});
    EXPECT_FALSE(structural_can_share(keys, p.source, p.test, skipping));
    VmafOptions smaller;
    smaller.resample_test = resample_target_of_width(1280);
    EXPECT_FALSE(structural_can_share(keys, p.source, p.test, smaller));

    // XPSNR needs every frame. GPU VMAF can sample each metric independently.
    p.gpu.vmaf = GpuVmafBackend{GpuApi::vulkan, 0, "Vulkan"};
    p.gpu.vship_beside = true;
    p.options.n_subsample = 3;
    p.expect_hosts({"vmaf", "xpsnr", "ssimulacra2", "3ssim"}, {"vmaf"}, {"vmaf"});
    p.expect_hosts({"xpsnr", "ssimulacra2", "3ssim"}, {});
    p.expect_hosts({"psnr", "ssimulacra2", "3ssim"}, {"psnr"});
    p.options.n_subsample = 1;
    p.expect_hosts({"xpsnr", "ssimulacra2", "3ssim"}, {"xpsnr"});
}

TEST(JobRunner, GpuVmafsPassTakesPsnrAlongForVideoVshipCannotRead) {
    Planner p;
    p.test = full_hd("encode.mkv", "yuv420p10le");
    p.share_decode = true;
    p.gpu.engine = EnginePlace{true, 0};
    p.gpu.vmaf = GpuVmafBackend{GpuApi::vulkan, 0, "Vulkan"};
    p.gpu.vmaf->verified_12_bit = true;
    p.options.vvc_on_gpu = true;
    p.source = full_hd("reference.mov", "yuv422p12le");
    p.expect_hosts({"vmaf", "psnr"}, {}, {"vmaf"});
    p.source = full_hd("reference.vvc", "yuv420p10le");
    p.source.codec_name = "vvc";
    p.expect_hosts({"vmaf", "psnr"}, {});
}

VmafJob cpu_job(const Keys& keys, std::optional<ComparisonResult> saved = {}) {
    auto options = options_for_metrics({}, keys);
    options.devices.set_all(MetricDevice::cpu);
    options.gpu_decode = false;
    options.crop_mode = CropMode::none;
    const auto source = full_hd("reference.mkv");
    const auto test = full_hd("encode.mkv");
    return pair_job(source, test, pair_setup(source, test, options, keys, "ffmpeg"), keys, {}, {}, saved,
                    saved ? saved->metric_results : MetricResultSet{}, "encode.mkv");
}

TEST(JobRunner, OnlyChangedCropsReopenACachedJob) {
    auto matching = cpu_job({"psnr"}, two_frames({"psnr"}));
    matching.cached_result->source_crop = CropBox{1920, 1080, 0, 0};
    auto changed = matching;
    changed.options.crop_mode = CropMode::manual;
    changed.options.manual_source_crop = {22, 22, 0, 0};
    changed.options.manual_test_crop = changed.options.manual_source_crop;
    std::atomic<bool> saw_cached = false;
    Reported reported([&](std::size_t video, const VideoState& state) {
        if (video == 0) {
            saw_cached = true;
            EXPECT_EQ(test::said_of(state), "Finishing");
        }
    });
    int attempts = 0;
    JobScheduler scheduler({matching, changed}, reported.events, [&](const VmafJob& job, const auto&...) {
        ++attempts;
        EXPECT_EQ(job.options.crop_mode, CropMode::manual);
        EXPECT_FALSE(job.cached_result);
        EXPECT_TRUE(job.cached_metrics.empty());
        return result_with({{"psnr", {0, 1, 2}}});  // Distinguish fresh scores from the saved pair.
    }, DirectTaskRunner{}, false, gpu_pass_capacity, CancelToken{});
    scheduler.calculate_saved_scores_of_other_bars("");
    scheduler.run();
    EXPECT_EQ(attempts, 1);
    EXPECT_TRUE(saw_cached.load());
    ASSERT_EQ(reported.finished.size(), 2u);
    EXPECT_EQ(reported.finished.at(0).metric_results.keys(), Keys{"psnr"});
    expect_values(reported.finished.at(0), "psnr", {0, 1});
    expect_values(reported.finished.at(1), "psnr", {0, 1, 2});
    EXPECT_TRUE(reported.facts.at(0).passes.empty());
    EXPECT_EQ(reported.facts.at(1).passes.size(), 1u);
}

FrameMetricResult plane(const std::string& key, double a, double b) {
    return {key, {0, 1}, {0, 1 / 24.0}, {static_cast<float>(a), static_cast<float>(b)}, {}, {}, {a, b}};
}

TEST(JobRunner, YuvScoresUseExactSavedLumaAndRequireBothChromaPlanes) {
    const Keys vmaf_keys{"vmaf", "psnr", "vmaf_yuv", "vmaf_yuv_y"};
    const auto vmaf = cpu_job(vmaf_keys);
    ASSERT_EQ(vmaf.tasks.size(), 2u);
    EXPECT_EQ(vmaf.tasks[0].metric_keys, (Keys{"vmaf", "psnr"}));
    EXPECT_EQ(vmaf.tasks[1].metric_keys, (Keys{"vmaf_yuv_u", "vmaf_yuv_v"}));
    auto failed = vmaf;
    failed.label = "missing V";

    auto saved = two_frames({"ssim"});  // Legacy SSIM lacks unrounded scores.
    const auto psnr = plane("psnr", 40.1234567891, 41.5);
    saved.metric_results.add(psnr);
    const auto reused = cpu_job({"psnr", "ssim", "psnr_yuv", "ssim_yuv"}, saved);
    ASSERT_EQ(reused.tasks.size(), 1u);
    EXPECT_EQ(reused.tasks.front().metric_keys,
              (Keys{"psnr_yuv_u", "psnr_yuv_v", "ssim_yuv", "ssim_yuv_y", "ssim_yuv_u", "ssim_yuv_v"}));

    const std::map<std::string, std::pair<double, double>> values{
        {"vmaf", {80, 90}}, {"psnr", {40, 41}}, {"vmaf_yuv_u", {60, 70}}, {"vmaf_yuv_v", {40, 50}},
        {"psnr_yuv_u", {30.2500001, 31}}, {"psnr_yuv_v", {35.0000004, 36}},
        {"ssim_yuv", {0.9, 0.95}}, {"ssim_yuv_y", {0.9, 0.95}}, {"ssim_yuv_u", {0.9, 0.95}},
        {"ssim_yuv_v", {0.9, 0.95}}};
    Reported reported;
    reported.run({vmaf, failed, reused}, [&](const auto& job, const VmafOptions& options, const auto&...) {
        ComparisonResult result;
        for (const auto& key : options.requested_metrics()) {
            if (key == "vmaf_yuv_v" && job.label == "missing V") {
                result.metric_failures[key] = "its chroma is too small";
            } else {
                const auto [a, b] = values.at(key);
                result.metric_results.add(plane(key, a, b));
            }
        }
        return result;
    });

    expect_values(reported.finished.at(0), "vmaf_yuv", {72.5F, 82.5F});
    expect_values(reported.finished.at(0), "vmaf_yuv_y", {80, 90});
    EXPECT_EQ(reported.finished.at(0).metric_results.keys(),
              (Keys{"vmaf", "psnr", "vmaf_yuv_u", "vmaf_yuv_v", "vmaf_yuv", "vmaf_yuv_y"}));
    const auto& partial = reported.partial.at(1);
    EXPECT_FALSE(partial.result.has_metric("vmaf_yuv"));
    EXPECT_TRUE(partial.result.has_metric("vmaf_yuv_u"));
    EXPECT_EQ(partial.failures, (MetricFailures{{"vmaf_yuv", "its chroma is too small"}}));
    EXPECT_EQ(partial.message, "VMAF YUV (6:1:1) failed: its chroma is too small");
    // (6Y + U + V)/8 rounded to six decimals. Rounding the planes first changes the first float.
    const auto& combined = reported.finished.at(2);
    expect_values(combined, "psnr_yuv", {38.248843F, 39.5F});
    expect_values(combined, "psnr_yuv_y", psnr.values);
    expect_values(combined, "ssim_yuv", {0.9F, 0.95F});

    MetricResultSet kept;
    keep_exact_lumas(kept, saved.metric_results, {"psnr_yuv", "ssim_yuv"});
    ASSERT_EQ(kept.keys(), Keys{"psnr_yuv_y"});
    ASSERT_NE(kept.frame("psnr_yuv_y"), nullptr);
    EXPECT_EQ(kept.frame("psnr_yuv_y")->exact, psnr.exact);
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
        p.expect(asked, {{ffmpeg, {"psnr"}}, {ffmpeg, {"ms_ssim", "cambi", "ciede2000"}, engine}});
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
    const auto arranged = arrange_gpu_tasks(chroma, false, 3840, 2160);
    ASSERT_EQ(arranged.size(), 1U);
    EXPECT_EQ(arranged.front().metric_keys, chroma.front().metric_keys);
    EXPECT_EQ(arranged.front().gpu_planned, chroma.front().gpu_planned);
    EXPECT_EQ(arranged.front().gpu_cost.weight, 5);
    const auto hdr = p.tasks({"vmaf_hdr", "psnr"});
    ASSERT_EQ(hdr.size(), 1u);
    EXPECT_TRUE(hdr.front().reserves_gpu());
    const auto planned = arrange_gpu_tasks(hdr, false, 3840, 2160, 24, true);
    ASSERT_EQ(planned.size(), 1U);
    EXPECT_EQ(planned.front().metric_keys, hdr.front().metric_keys);
    EXPECT_EQ(planned.front().gpu_planned, hdr.front().gpu_planned);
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

// Heavy tasks cannot overlap across queues. The light PSNR task can run while CPU-bound VMAF is active.
TEST(JobRunner, AVideosHeavyTasksRunOneAtATime) {
    const Tasks tasks{{.kind = TaskKind::gpu_vmaf, .metric_keys = {"vmaf"}, .heavy_cpu = true},
                      {.kind = TaskKind::ffmpeg, .metric_keys = {"cambi"}, .heavy_cpu = true},
                      {TaskKind::ffmpeg, {"psnr"}}};
    Meeting heavy_and_light;
    std::atomic<int> heavy_running = 0;
    std::atomic<int> runs = 0;
    Reported reported;
    reported.run({job_of(tasks)}, [&](const auto&, const VmafOptions& options, const auto&...) {
        const auto key = options.requested_metrics().front();
        EXPECT_EQ(options.n_threads, 0);
        ++runs;
        if (key != "psnr") {
            EXPECT_EQ(++heavy_running, 1);
        }
        if (key == "psnr" || key == "vmaf") {
            heavy_and_light.meet();
        }
        if (key != "psnr") --heavy_running;
        return result_with({{key, {0}}});
    });
    EXPECT_EQ(runs, 3);
    ASSERT_EQ(reported.finished.size(), 1u);
    EXPECT_EQ(reported.finished.at(0).metric_results.keys(), (Keys{"vmaf", "cambi", "psnr"}));
}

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
    struct Pair {
        const char* key;
        float first, second;
    };
    const auto scored = [](std::initializer_list<Pair> pairs, const std::string& model = {}) {
        ComparisonResult result;
        result.model = model;
        for (const auto& [key, first, second] : pairs) {
            result.metric_results.add(FrameMetricResult{key, {0, 1}, {0.0, 1 / 24.0}, {first, second}, {}});
        }
        return result;
    };
    VmafJob neg = job_of({{TaskKind::ffmpeg, {"vmaf_neg"}}});
    neg.metric_keys = {"vmaf", "vmaf_neg", "vmaf_v1", "vmaf_hdr"};
    cache(neg, scored({{"vmaf", 81, 82}, {"vmaf_v1", 83, 84}, {"vmaf_hdr", 85, 86}, {"ssim", 0.8F, 0.9F}},
                      "version=vmaf_4k_v0.6.1"));
    neg.cached_result->model_v1 = "vmaf_v1_4k";
    neg.cached_result->model_choice_v1 = "4k";
    neg.cached_result->model_hdr = "hdr_vmaf_3d0h";
    neg.cached_result->model_choice_hdr = "hdr_vmaf_3d0h";
    neg.cached_metrics.remove("ssim");
    VmafJob xpsnr = job_of({{TaskKind::ffmpeg, {"xpsnr"}}}, 2);
    xpsnr.metric_keys = {"psnr", "xpsnr"};
    cache(xpsnr, result_with({{"psnr", {0, 2, 4}}}));

    auto kept = job_of({{TaskKind::ffmpeg, {"psnr"}}});
    auto replaced = job_of({{TaskKind::ffmpeg, {"vmaf", "psnr"}}});
    kept.metric_keys = replaced.metric_keys = {"vmaf", "psnr", "ssimulacra2"};
    cache(kept, scored({{"vmaf", 70, 71}, {"ssimulacra2", 61, 62}}, "version=vmaf_4k_v0.6.1"));
    cache(replaced, scored({{"vmaf", 72, 73}, {"ssimulacra2", 63, 64}}, "version=vmaf_4k_v0.6.1"));

    Reported reported;
    reported.run({neg, xpsnr, kept, replaced}, [scored](const auto&, const VmafOptions& options, const auto&...) {
        if (options.switches.on("vmaf_neg")) return scored({{"vmaf_neg", 77, 78}});
        if (options.switches.on("xpsnr")) return result_with({{"xpsnr", {0, 1, 2, 3, 4}}});
        if (!options.switches.on("vmaf")) return scored({{"psnr", 38, 39}});
        return scored({{"psnr", 40, 41}, {"vmaf", 80, 90}}, "version=vmaf_v0.6.1");
    });

    ASSERT_EQ(reported.finished.size(), 4u);
    const ComparisonResult& with_neg = reported.finished.at(0);
    EXPECT_EQ(with_neg.model, "version=vmaf_4k_v0.6.1");
    EXPECT_EQ(with_neg.model_v1, "vmaf_v1_4k");
    EXPECT_EQ(with_neg.model_choice_v1, std::optional<std::string>("4k"));
    EXPECT_EQ(with_neg.model_hdr, "hdr_vmaf_3d0h");
    EXPECT_EQ(with_neg.model_choice_hdr, std::optional<std::string>("hdr_vmaf_3d0h"));
    EXPECT_FALSE(with_neg.has_metric("ssim"));
    expect_values(with_neg, "vmaf", {81, 82});
    expect_values(with_neg, "vmaf_v1", {83, 84});
    expect_values(with_neg, "vmaf_hdr", {85, 86});
    expect_values(with_neg, "vmaf_neg", {77, 78});
    const ComparisonResult& with_xpsnr = reported.finished.at(1);
    expect_frames(with_xpsnr, "xpsnr", {0, 1, 2, 3, 4});
    expect_frames(with_xpsnr, "psnr", {0, 2, 4});

    const auto& original = reported.finished.at(2);
    EXPECT_EQ(original.model, "version=vmaf_4k_v0.6.1");
    expect_values(original, "vmaf", {70, 71});
    expect_values(original, "psnr", {38, 39});
    expect_values(original, "ssimulacra2", {61, 62});

    const auto& updated = reported.finished.at(3);
    EXPECT_EQ(updated.model, "version=vmaf_v0.6.1");
    expect_values(updated, "vmaf", {80, 90});
    expect_values(updated, "psnr", {40, 41});
    expect_values(updated, "ssimulacra2", {63, 64});
}

TEST(JobRunner, AVideoCancelledBeforeAnyScoreIsCancelledWhateverIsSaved) {
    VmafJob job = job_of({{TaskKind::ffmpeg, {"psnr"}}});
    job.metric_keys = {"vmaf", "psnr"};
    cache(job, two_frames({"vmaf"}, "version=vmaf_v0.6.1"));
    CancelToken cancel;
    Reported reported;
    reported.run({job}, [&cancel](const auto&...) -> ComparisonResult {
        cancel.cancel();
        throw Cancelled();
    }, cancel);

    EXPECT_TRUE(reported.finished.empty());
    EXPECT_TRUE(reported.partial.empty());
    EXPECT_TRUE(reported.failed.empty());
    EXPECT_EQ(reported.cancelled, 1);
}

TEST(JobRunner, CpuMetricsTheGpuMayTakeAreNamedSo) {
    const Keys keys{"psnr", "cambi", "ciede2000"};
    DeviceChoices gpu;  // CAMBI/CIEDE2000/MS-SSIM on GPU; PSNR/SSIM kept on CPU here to test mixed CPU+GPU text
    for (const auto* key : {"psnr", "ssim"}) test::put(gpu, key, MetricDevice::cpu);
    DeviceChoices cpu = gpu;
    for (const auto* key : {"cambi", "ciede2000", "ms_ssim"}) test::put(cpu, key, MetricDevice::cpu);
    EXPECT_EQ(cpu_metrics_text(keys, gpu), "PSNR; CAMBI and CIEDE2000 (\xCE\x94" "E) on the GPU where it can");
    EXPECT_EQ(cpu_metrics_text({"ciede2000"}, gpu), "CIEDE2000 (\xCE\x94" "E) on the GPU where it can");
    EXPECT_EQ(cpu_metrics_text(keys, cpu), "PSNR, CAMBI, CIEDE2000 (\xCE\x94" "E)");
    DeviceChoices cambi_cpu = gpu;
    test::put(cambi_cpu, "cambi", MetricDevice::cpu);
    EXPECT_EQ(cpu_metrics_text(keys, cambi_cpu), "PSNR, CAMBI; CIEDE2000 (\xCE\x94" "E) on the GPU where it can");
    EXPECT_EQ(cpu_metrics_text({"psnr", "ssim"}, gpu), "PSNR, SSIM");
    EXPECT_EQ(cpu_metrics_text({"psnr", "ssim"}, DeviceChoices{}), "PSNR and SSIM on the GPU where it can");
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
    auto job = job_of({{.kind = TaskKind::gpu_vmaf, .metric_keys = {"vmaf"},
                        .structural_beside = {"3ssim"}, .hosts_side_scorers = true},
                       {.kind = TaskKind::direct_builtin, .metric_keys = {}, .stands_by_for = {"3ssim"}}});
    job.metric_keys.push_back("3ssim");  // A side scorer has no FFmpeg switch.
    job.tasks[0].metric_keys = job.metric_keys;
    std::vector<Keys> perceptual_asked;
    Reported reported;
    // VMAF alone leaves the standby task responsible for 3-SSIM.
    reported.run({job}, score_vmaf, [&](const auto&, const Keys& keys, const auto&...) {
        perceptual_asked.push_back(keys);
        return output_with({{"3ssim", {0, 1}}});
    }, true);

    EXPECT_EQ(perceptual_asked, (std::vector<Keys>{{"3ssim"}}));
    ASSERT_EQ(reported.finished.size(), 1u);
    EXPECT_TRUE(reported.finished.at(0).has_metric("vmaf"));
    EXPECT_TRUE(reported.finished.at(0).has_metric("3ssim"));
}

TEST(JobStandby, DropsLargestVramStandbyAndPromotesReadyTasks) {
    Tasks plan{
        {.kind = TaskKind::gpu_vmaf, .metric_keys = {"vmaf", "ssimulacra2", "3ssim"},
         .vship_beside = {"ssimulacra2"}, .structural_beside = {"3ssim"}, .hosts_side_scorers = true,
         .gpu_cost = {.weight = 100, .memory_mb = 3000}},
        {.kind = TaskKind::direct_builtin, .metric_keys = {}, .stands_by_for = {"3ssim"}, .memory_beside_mb = 120},
        {.kind = TaskKind::vship_gpu, .metric_keys = {}, .stands_by_for = {"ssimulacra2"}, .memory_beside_mb = 1400},
    };
    ASSERT_EQ(job_parts::next_standby_to_drop(plan, 0, 2000), std::optional<std::size_t>{2});
    job_parts::transfer_keys_to_standby(plan, 0, 2, plan[2].stands_by_for);
    EXPECT_EQ(plan[0].gpu_cost.memory_mb, 1600);
    EXPECT_EQ(plan[0].metric_keys, (Keys{"vmaf", "3ssim"}));
    EXPECT_TRUE(plan[0].vship_beside.empty());
    EXPECT_EQ(plan[0].structural_beside, Keys{"3ssim"});
    EXPECT_EQ(plan[2].metric_keys, Keys{"ssimulacra2"});
    EXPECT_EQ(job_parts::next_standby_to_drop(plan, 0, 2000), std::nullopt);

    EXPECT_EQ(job_parts::promote_ready_standby(plan), std::vector<std::size_t>{2});
    EXPECT_FALSE(plan[2].stands_by());
    EXPECT_TRUE(plan[1].stands_by());
}

}  // namespace
}  // namespace vml
