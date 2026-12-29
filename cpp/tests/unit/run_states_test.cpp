// Scheduler status transitions with in-memory scores. video_words_test.cpp covers wording.
#include <gtest/gtest.h>

#include <cstddef>
#include <functional>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "run_fixtures.h"
#include "scheduler.h"
#include "slower_progress.h"
#include "vml/gpu_plan.h"
#include "vml/job_runner.h"
#include "vml/run_errors.h"
#include "vml/run_record.h"

namespace vml {

using test::job_of;
using test::output_with;
using test::result_with;

namespace {

using Lines = std::vector<std::string>;

// One video at a time here. Keep the text transitions as well as the actual pass states.
struct Watched : test::Reported {
    Lines said;

    Watched() : Reported([this](std::size_t, const VideoState& state) {
        const auto text = test::said_of(state);
        if (said.empty() || said.back() != text) said.push_back(text);
    }) {}

    std::string now() { return test::said_of(latest()); }
    PassState pass(const std::string& key) { return test::pass_with(latest(), key); }

    void cpu(const VmafJob& job, const std::function<void(const ProgressCallback&, const StatusCallback&)>& score) {
        run({job}, [&](const auto&, const auto&, const auto& progress, const auto& status, const auto&) {
            score(progress, status);
            return test::two_frames(job.metric_keys);
        });
    }

    void direct(const Lines& keys, const std::function<DirectTaskOutput(const DirectTaskHooks&)>& score,
                TaskKind kind = TaskKind::vship_gpu, bool heavy = false) {
        auto job = test::with_direct(job_of({}), kind, keys);
        job.tasks.front().heavy_cpu = heavy;
        run({job}, test::no_ffmpeg, [&](const auto&, const auto&, bool, const auto& hooks, const auto&) {
            return score(hooks);
        }, true);
    }
};

// Without a usable GPU, SSIMULACRA2 runs on the CPU in the GPU's queue, one at a time with the video's other heavy
// metric: the CPU's line names the one that runs, and nothing is said of a GPU that is not there.
TEST(RunStates, HeavyMetricsWithoutAGpuAreTheCpus) {
    auto job = test::with_direct(job_of({{TaskKind::ffmpeg, {"vmaf"}}}), TaskKind::vship_gpu, {"ssimulacra2"});
    for (auto& task : job.tasks) task.heavy_cpu = true;
    Watched watched;
    watched.run({job},
        [&](const auto&...) {
            EXPECT_TRUE(watched.now().ends_with(": VMAF v0.6.1")) << watched.now();
            return result_with({{"vmaf", {0, 1}}});
        },
        [&](const auto&, const Lines& keys, bool, const DirectTaskHooks& hooks, const auto&) {
            hooks.on_cpu(keys);
            EXPECT_TRUE(watched.now().ends_with(": SSIMULACRA2")) << watched.now();
            return output_with({{"ssimulacra2", {0, 1}}}, 2);
        },
        true);
    for (const std::string& line : watched.said) {
        EXPECT_EQ(line.find("GPU"), std::string::npos) << line;
    }
}

// Both videos need the CPU for PSNR and the GPU for VMAF.
std::vector<VmafJob> queued_jobs() {
    const auto job = job_of({{TaskKind::ffmpeg, {"psnr"}}, {TaskKind::gpu_vmaf, {"vmaf"}}});
    return {job, job};
}

// Keep the first CPU task active until the second video has reported its queue position.
TEST(RunStates, QueuedMetricNamesTheBusyLane) {
    const auto jobs = queued_jobs();
    test::Signal queued;
    bool saw_first_cpu = false;
    test::Reported reported([&](std::size_t video, const VideoState& state) {
        if (video == 1 && test::said_of(state).find("CPU metrics: PSNR queued (waiting for a free CPU slot)") !=
                              std::string::npos) {
            queued.send();
        }
    });
    reported.run(jobs, [&](const VmafJob& video, const VmafOptions& options, const auto&...) {
        const auto key = options.requested_metrics().front();
        if (&video == &jobs.front() && key == "psnr") {
            saw_first_cpu = queued.wait();
        }
        return result_with({{key, {0}}});
    });
    EXPECT_TRUE(saw_first_cpu);
    EXPECT_EQ(reported.finished.size(), jobs.size());
}

// The lanes publish outside the scheduler lock. Deliver their snapshots out of order
// so an old free-slot report cannot clear the second video's current wait.
TEST(RunStates, ADelayedUpdateCannotClearANewerWait) {
    using job_parts::TaskWait;
    using Waits = std::vector<std::optional<PassWait>>;
    Waits shown;
    RunEvents events;
    events.video_state = [&](std::size_t, const VideoState& state) {
        shown.push_back(test::pass_with(state, "psnr").wait);
    };
    const auto jobs = queued_jobs();
    const CancelToken cancel;
    job_parts::Scheduler scheduler(jobs, events, {}, false, gpu_pass_alone, cancel);
    job_parts::JobRun run(scheduler, 1, jobs[1]);
    ASSERT_EQ(run.task_count(), 2u);
    ASSERT_TRUE(run.begin());
    shown.clear();

    const PassWait busy{{}, true};
    run.take_waits({2, {TaskWait{{}, true}, std::nullopt}});
    EXPECT_EQ(shown, Waits{busy});
    run.take_waits({1, {TaskWait{}, std::nullopt}});
    EXPECT_EQ(shown, Waits{busy});
    run.take_waits({3, {TaskWait{}, std::nullopt}});
    EXPECT_EQ(shown, (Waits{busy, PassWait{}}));
}

// A receiver that fails as a video is told what it waits for ends the run with its error, as any other failing does,
// and the video it was at with it.
TEST(RunStates, AReceiversErrorOverAWaitEndsTheRun) {
    RunEvents events;
    VideoEnd end = VideoEnd::none;
    bool first_ended = false;
    events.video_state = [&](std::size_t, const VideoState& state) {
        end = state.end;
        if (first_ended && state.passes.back().phase == PassPhase::queued) {  // told its turn
            throw std::runtime_error("the receiver failed");
        }
        first_ended = state.passes.front().phase == PassPhase::ended;
    };
    auto one_lane = job_of({{TaskKind::gpu_vmaf, {"vmaf"}}, {TaskKind::ffmpeg, {"ms_ssim"}}});
    one_lane.tasks[1].engine_lane = true;
    EXPECT_THROW(run_jobs(
                     {one_lane}, events,
                     [](const auto&, const VmafOptions& options, const auto&...) { return result_with({{options.requested_metrics().front(), {0}}}); },
                     CancelToken()),
                 std::runtime_error);
    EXPECT_EQ(end, VideoEnd::failed);
}

// A reason belongs to the metrics it is about. VMAF's check of the GPU failed: PSNR beside it only starts.
TEST(RunStates, AFailedCheckIsSaidOfItsMetricsAlone) {
    VmafJob job = job_of({{TaskKind::ffmpeg, {"vmaf", "psnr"}}});
    job.tasks[0].fallbacks = {{.text = "NOTE", .backup = {Backup::cpu_without_gpu, {"vmaf"}, "why"}}};
    Watched watched;
    watched.cpu(job, [&](const auto& progress, const auto&) {
        progress(0, 100);
        progress(10, 100);
    });
    EXPECT_EQ(watched.said,
              (Lines{"Starting | CPU metrics: VMAF v0.6.1, PSNR",
                     "Starting on the CPU instead of the GPU | CPU metrics: VMAF v0.6.1 (starting on the CPU instead of "
                     "the GPU)   ·   CPU metrics: PSNR starting",
                     "runs | CPU metrics: VMAF v0.6.1, PSNR   10.0%",
                     "Finishing | CPU metrics done"}));
}

// CAMBI fails on the GPU beside PSNR: it alone moves to the CPU, at once, and PSNR, never on the GPU, starts over with
// it.
TEST(RunStates, AMetricLeavesTheGpuAlone) {
    VmafJob job = job_of({{TaskKind::ffmpeg, {"psnr", "cambi"}}});
    Watched watched;
    watched.cpu(job, [&](const auto& progress, const auto& status) {
        status({metrics_on_gpu_text({"psnr", "cambi"}, {"cambi"}), StatusKind::metrics_on_gpu});
        progress(50, 100);
        status({.text = "TEXT", .restart = Restart::gpu_error, .to_cpu = {"cambi"}});
        status({metrics_on_gpu_text({"psnr", "cambi"}, {}), StatusKind::metrics_on_gpu});
        progress(0, 100);
        progress(10, 100);
    });
    EXPECT_EQ(
        watched.said,
        (Lines{"Starting | CPU metrics: PSNR, CAMBI", "Starting | CPU metrics: PSNR | GPU metrics: CAMBI",
               "runs | CPU metrics: PSNR   50.0% | "
               "GPU metrics: CAMBI   50.0%",
               "Starting over on the CPU after a GPU error | CPU metrics: PSNR (starting over after a GPU error)   ·   "
               "CPU metrics: CAMBI (starting over on the CPU after a GPU error)",
               "runs | CPU metrics: PSNR, CAMBI   10.0%", "Finishing | CPU metrics done"}));
}

// SSIMULACRA2 takes its frames from PSNR's GPU pass, without VMAF: both are GPU metrics from the first word on.
TEST(RunStates, VshipBesideAnotherGpuPassIsAGpuMetric) {
    VmafJob job = job_of({{TaskKind::ffmpeg, {"psnr"}}});
    for (auto* keys : {&job.metric_keys, &job.tasks[0].metric_keys}) keys->push_back("ssimulacra2");
    job.tasks[0].engine_lane = true;
    job.tasks[0].gpu_planned = {"psnr"};
    job.tasks[0].vship_beside = {"ssimulacra2"};
    Watched watched;
    watched.cpu(job, [](const auto& progress, const auto&) { progress(50, 100); });
    EXPECT_EQ(watched.said.front(), "Starting | GPU metrics: PSNR, SSIMULACRA2");
}

// 3-SSIM on the GPU and HDR PSNR on the CPU take their frames from PSNR's GPU pass: the pass says so of each, beside
// what its first scorer says of its own metrics, so that neither changes place once frames are counted.
TEST(RunStates, StructuralMetricsBesideAnotherPassKeepTheirPlace) {
    VmafJob job = job_of({{TaskKind::ffmpeg, {"psnr"}}});
    for (auto* keys : {&job.metric_keys, &job.tasks[0].metric_keys}) keys->insert(keys->end(), {"3ssim", "hdr_psnr"});
    job.tasks[0].engine_lane = true;
    job.tasks[0].gpu_planned = {"psnr", "3ssim"};
    job.tasks[0].structural_beside = {"3ssim", "hdr_psnr"};
    Watched watched;
    watched.cpu(job, [](const auto& progress, const auto& status) {
        GpuPlan plan;
        plan.structural = {{{"3ssim"}, true}, {{"hdr_psnr"}, false}};
        plan.on_gpu_metrics = [&status](const auto& metrics, const auto& on_gpu) {
            status({metrics_on_gpu_text(metrics, on_gpu), StatusKind::metrics_on_gpu});
        };
        report_structural_places(plan);
        plan.on_gpu_metrics({"psnr"}, {"psnr"});
        progress(50, 100);
    });
    ASSERT_GE(watched.said.size(), 2U);
    EXPECT_EQ(watched.said[0], "Starting | CPU metrics: HDR PSNR | GPU metrics: PSNR, 3-SSIM");
    EXPECT_EQ(watched.said[1], "runs | CPU metrics: HDR PSNR   50.0% | GPU metrics: PSNR, 3-SSIM   50.0%");
}

// HDR VMAF without VMAF is a pass of FFmpeg's kind that reserves the GPU: a GPU metric from the first word on, and the
// CPU's once its scorer says that it fell back.
TEST(RunStates, HdrVmafAloneIsAGpuMetricUntilItFallsBack) {
    VmafJob job = job_of({{TaskKind::ffmpeg, {"vmaf_hdr"}}});
    job.tasks[0].reserve_hdr = true;
    Watched watched;
    watched.cpu(job, [](const auto& progress, const auto& status) {
        progress(50, 100);
        status({metrics_on_gpu_text({"vmaf_hdr"}, {}), StatusKind::metrics_on_gpu});
    });
    ASSERT_GE(watched.said.size(), 3U);
    EXPECT_EQ(watched.said[0], "Starting | GPU metrics: HDR VMAF");
    EXPECT_EQ(watched.said[1], "runs | GPU metrics: HDR VMAF   50.0%");
    EXPECT_EQ(watched.said[2], "runs | CPU metrics: HDR VMAF   50.0%");
}

// Frames counted from the start again with no word of why: it starts over, and its percent does not just fall.
TEST(RunStates, ACountThatFallsIsAStartOver) {
    Watched watched;
    watched.cpu(job_of({{TaskKind::ffmpeg, {"psnr"}}}), [&](const auto& progress, const auto&) {
        progress(60, 100);
        progress(1, 100);  // its first report may have a frame already
        const auto restarted = watched.pass("psnr");
        EXPECT_EQ(restarted.restart, Restart::error);
        EXPECT_EQ(restarted.attempt, 1);
        progress(10, 100);
        EXPECT_EQ(watched.pass("psnr").frames, 10);
    });
    EXPECT_EQ(watched.said,
              (Lines{"Starting | CPU metrics: PSNR", "runs | CPU metrics: PSNR   60.0%",
                     "Starting over after an error | CPU metrics: PSNR",
                     "runs | CPU metrics: PSNR   10.0%", "Finishing | CPU metrics done"}));
}

// A part of a task scored beside the rest starts over: its metrics say so, and the others go on with their figures.
TEST(RunStates, APartThatStartsOverIsSaidOfItsMetricsAlone) {
    Watched watched;
    watched.cpu(job_of({{TaskKind::ffmpeg, {"psnr", "xpsnr"}}}), [&](const auto& progress, const auto& status) {
        progress(60, 100);
        status({.text = "again", .restart = Restart::read_problem, .restarting = {"xpsnr"}});
        const auto retry = watched.pass("xpsnr");
        EXPECT_EQ(retry.metrics, (std::vector<MetricState>{{"xpsnr", Device::cpu, MetricPhase::running}}));
        EXPECT_EQ(retry.restart, Restart::read_problem);
        EXPECT_EQ(watched.pass("psnr").restart, Restart::none);
        progress(1, 100);  // of the part behind
        EXPECT_EQ(watched.pass("xpsnr").frames, 1);
        EXPECT_EQ(watched.pass("psnr").frames, 60);
        progress(70, 100);
        EXPECT_EQ(watched.pass("xpsnr").frames, 70);
        EXPECT_EQ(watched.pass("psnr").frames, 70);
    });
    EXPECT_EQ(
        watched.said,
        (Lines{"Starting | CPU metrics: PSNR, XPSNR",
               "runs | CPU metrics: PSNR, XPSNR   60.0%",
               "runs | CPU metrics: PSNR   60.0%   ·   "
               "CPU metrics: XPSNR (starting over after a problem reading a video)",
               "runs | CPU metrics: PSNR, XPSNR   1.0%", "runs | CPU metrics: PSNR, XPSNR   70.0%",
               "Finishing | CPU metrics done"}));
}

// Parts scored side by side count as the one behind, of those still going: one that failed or ended holds nothing up.
// Each one's own count is told besides.
TEST(RunStates, APartThatHasEndedHoldsNothingUp) {
    std::vector<long long> reported;
    std::vector<std::string> said;
    const StatusCallback on_status = [&said](const RunStatus& status) {
        said.push_back(status.kind == StatusKind::part_counts
                           ? status.counting.front() + " " + std::to_string(status.progress->done)
                           : status.restarting.front() + " again");
    };
    run_parts::SlowerProgress progress([&reported](long long done, long long) { reported.push_back(done); }, 2);
    const ProgressCallback first = progress.part(0);
    const ProgressCallback second = progress.part(1);
    progress.statuses(0, {"psnr"}, on_status);
    const StatusCallback restarts = progress.restarts(1, {"xpsnr"}, on_status);
    const auto score = [](const CancelToken& token) {
        if (token.cancelled()) throw VmafRunError("it ended early");
        return 100;
    };

    first(40, 100);
    EXPECT_TRUE(reported.empty());  // not before both count
    second(10, 100);
    restarts({.text = "again", .restart = Restart::decoding});
    first(50, 100);
    second(5, 100);
    CancelToken stopped;
    stopped.cancel();
    EXPECT_THROW(progress.ending(1, score)(stopped), VmafRunError);
    first(60, 100);
    first(100, 100);
    EXPECT_EQ(progress.ending(0, score)(CancelToken()), 100);
    EXPECT_EQ(reported, (std::vector<long long>{10, 5, 50, 60, 100}));
    // With the start over the other's own count, which it might not say again
    EXPECT_EQ(said, (std::vector<std::string>{"psnr 40", "xpsnr 10", "xpsnr again", "psnr 40", "psnr 50", "xpsnr 5",
                                              "psnr 60", "psnr 100"}));
}

// Until the task ends, a later pass can still supply a missing score.
TEST(RunStates, MissingScoresWaitUntilTheTaskEnds) {
    for (const bool split : {false, true}) {
        const std::string first = split ? "cvvdp" : "ssimulacra2";
        const std::string second = split ? "ssimulacra2" : "butteraugli";
        SCOPED_TRACE(first);
        Watched watched;
        watched.direct({first, second}, [&](const DirectTaskHooks& hooks) {
            if (split) hooks.on_cpu({second});
            hooks.on_pass(1, 2, {first});
            hooks.on_progress(50, 200);
            hooks.on_pass(2, 2, {second});
            hooks.on_progress(150, 200);
            EXPECT_EQ(watched.now().find("failed"), std::string::npos) << watched.now();
            if (split) {
                EXPECT_TRUE(watched.now().ends_with(
                    "GPU metrics: CVVDP queued (waiting for this video's SSIMULACRA2 to finish)")) << watched.now();
            }
            return output_with({{second, {0, 1}}}, 2);
        });
        if (split) {
            EXPECT_TRUE(watched.now().ends_with("GPU metrics: CVVDP failed")) << watched.now();
        } else {
            EXPECT_EQ(watched.now(), "Finishing | GPU metrics 1 of 2: SSIMULACRA2 failed");
        }
    }
}

// A failed CVVDP task must leave no dependent pass waiting. The state rules check the dependency.
TEST(RunStates, AFailedTaskIsNotWaitedFor) {
    auto job = job_of({{TaskKind::ffmpeg, {"vmaf"}}});
    job.metric_keys = {"vmaf", "cvvdp", "ssimulacra2"};
    job.tasks.insert(job.tasks.begin(), {TaskKind::vship_gpu, {"cvvdp", "ssimulacra2"}});
    for (auto& task : job.tasks) task.heavy_cpu = true;
    Watched watched;
    watched.run({job}, [](const auto&...) { return test::two_frames({"vmaf"}); },
        [](const auto&, const Lines& keys, const auto&...) -> DirectTaskOutput {
            if (keys == std::vector<std::string>{"cvvdp"}) {
                throw std::runtime_error("no memory left");
            }
            return output_with({{"ssimulacra2", {0, 1}}}, 2);
        });
    EXPECT_NE(watched.now().find("CVVDP failed"), std::string::npos) << watched.now();
}

// Vship's check fails for SSIMULACRA2 alone: CVVDP, which its task calculates too, is not said to move.
TEST(RunStates, VshipsFailedCheckIsSaidOfTheMetricsItMoves) {
    Watched watched;
    watched.direct({"cvvdp", "ssimulacra2"}, [&](const DirectTaskHooks& hooks) {
        hooks.on_status({.text = "TEXT",
                         .kind = StatusKind::gpu_vship_failed,
                         .restart = Restart::no_gpu,
                         .restarting = {"ssimulacra2"},
                         .to_cpu = {"ssimulacra2"}});
        hooks.on_cpu({"ssimulacra2"});
        hooks.on_pass(1, 1, {"ssimulacra2"});
        hooks.on_progress(10, 100);
        return output_with({{"ssimulacra2", {0, 1}}}, 2);
    });
    const auto& said = watched.said;
    ASSERT_GE(said.size(), 2u);
    EXPECT_EQ(said[1],
              "Starting on the CPU instead of the GPU | CPU metrics: SSIMULACRA2 (starting on the CPU instead of the GPU) | "
              "GPU metrics: CVVDP starting");
}

// SSIMULACRA2, then Butteraugli on the CPU, each in a pass of its own: the line says which is under way, the one before
// is done, and the second starts as the first did. Planned for the CPU (Vship found no GPU), they are never the GPU's.
TEST(RunStates, VshipsMetricsOnTheCpuAreSaidOneAfterTheOther) {
    for (const TaskKind kind : {TaskKind::vship_gpu, TaskKind::direct_builtin}) {  // in the GPU's queue, or the CPU's
        Watched watched;
        watched.direct({"ssimulacra2", "butteraugli"}, [&](const DirectTaskHooks& hooks) {
            const std::vector<std::string> keys{"ssimulacra2", "butteraugli"};
            if (kind == TaskKind::vship_gpu) {
                hooks.on_status({.text = "TEXT", .restart = Restart::no_gpu, .restarting = keys, .to_cpu = keys});
            }
            hooks.on_cpu(keys);
            hooks.on_pass(1, 2, {"ssimulacra2"});
            hooks.on_progress(10, 200);
            hooks.on_progress(100, 200);
            hooks.on_pass_done(output_with({{"ssimulacra2", {0, 1}}}, 2));
            hooks.on_pass(2, 2, {"butteraugli"});
            EXPECT_TRUE(watched.now().ends_with(" | CPU metrics 2 of 2: Butteraugli")) << watched.now();
            hooks.on_progress(110, 200);
            EXPECT_EQ(watched.now(), "runs | CPU metrics 2 of 2: Butteraugli   10.0%");
            return output_with({{"ssimulacra2", {0, 1}}, {"butteraugli", {0, 1}}}, 2);
        }, kind, true);
        for (const std::string& line : watched.said) {
            EXPECT_EQ(line.find("GPU metrics"), std::string::npos) << line;
        }
    }
}

// The second pass starts at zero even if the first counted to 100. A retry resets only
// the unfinished pass, whether it waits for other work or switches to a different engine.
TEST(RunStates, SecondPassAndRetriesCountTheirOwnFrames) {
    enum class Retry { none, alone, waiting, other_engine };
    for (const Retry retry : {Retry::none, Retry::alone, Retry::waiting, Retry::other_engine}) {
        SCOPED_TRACE(static_cast<int>(retry));
        Watched watched;
        watched.direct({"ssimulacra2", "butteraugli"}, [&](const DirectTaskHooks& hooks) {
            hooks.on_pass(1, 2, {"ssimulacra2"});
            hooks.on_progress(0, 200);
            hooks.on_progress(100, 200);
            hooks.on_pass_done(output_with({{"ssimulacra2", {0, 1}}}, 2));
            hooks.on_pass(2, 2, {"butteraugli"});
            hooks.on_progress(100, 200);
            EXPECT_EQ(watched.now(), "Starting | GPU metrics 2 of 2: Butteraugli");
            if (retry != Retry::none) {
                hooks.on_progress(150, 200);
                if (retry == Retry::other_engine) {
                    hooks.on_status({.text = "TEXT", .restart = Restart::gpu_error, .restarting = {"butteraugli"}});
                    hooks.on_pass(1, 1, {"butteraugli"});
                } else {
                    hooks.on_status(gpu_retry_alone_status({"butteraugli"}, retry == Retry::waiting));
                    if (retry == Retry::waiting) {
                        EXPECT_EQ(watched.now(), "Starting | GPU metrics 2 of 2: Butteraugli");
                    }
                    hooks.on_pass(3, 3, {"butteraugli"});
                }
                if (retry != Retry::waiting) hooks.on_progress(0, 100);
            }
            const int offset = retry == Retry::none ? 100 : 0;
            hooks.on_progress(offset + 40, offset + 100);
            EXPECT_EQ(watched.now(), "runs | GPU metrics 2 of 2: Butteraugli   40.0%");
            hooks.on_progress(offset + 100, offset + 100);
            return output_with({{"ssimulacra2", {0, 1}}, {"butteraugli", {0, 1}}}, 2);
        });
        const auto& facts = watched.facts.at(0);
        ASSERT_FALSE(facts.passes.empty());
        EXPECT_EQ(facts.passes.back().metric_keys, Lines{"butteraugli"});
        EXPECT_EQ(facts.passes.back().frames, 100);
    }
}

// Vship's metrics that failed in a shared pass are retried in passes of their own, whose progress goes on counting after
// what the shared pass had reached: the lines say why they start over, then each retry's own share, from 0.
TEST(RunStates, RetriesOfASharedPassCountFromTheirOwnStart) {
    Watched watched;
    watched.direct({"ssimulacra2", "butteraugli"}, [&](const DirectTaskHooks& hooks) {
        hooks.on_pass(1, 1, {"ssimulacra2", "butteraugli"});
        hooks.on_progress(100, 250);
        hooks.on_status({.text = "TEXT", .restart = Restart::gpu_error});
        EXPECT_EQ(watched.now(), "Starting over after a GPU error | GPU metrics: SSIMULACRA2, Butteraugli");
        hooks.on_pass(2, 3, {"ssimulacra2"});
        hooks.on_progress(110, 600);  // 10 of its 250
        EXPECT_EQ(watched.now(), "runs | GPU metrics 1 of 2: SSIMULACRA2   4.0%");
        const auto first = watched.pass("ssimulacra2");
        EXPECT_EQ(first.frames, 10);
        EXPECT_EQ(first.length, 250);
        const auto waiting = watched.pass("butteraugli");
        EXPECT_EQ(waiting.phase, PassPhase::queued);
        EXPECT_EQ(waiting.wait, PassWait{{first.id}});
        EXPECT_EQ(waiting.restart, Restart::gpu_error);
        hooks.on_pass_done(output_with({{"ssimulacra2", {0, 1}}}, 2));
        hooks.on_pass(3, 3, {"butteraugli"});
        EXPECT_EQ(watched.pass("butteraugli").phase, PassPhase::starting);
        EXPECT_EQ(watched.pass("butteraugli").restart, Restart::gpu_error);
        return output_with({{"ssimulacra2", {0, 1}}, {"butteraugli", {0, 1}}}, 2);
    });
}

// Why a pass starts over is said through what its next start says, until frames are counted again. The scorers' texts
// never are. Frames past the total say that the total was wrong. It is finishing once its scorer says that the last frame
// is in.
TEST(RunStates, TheReasonAPassStartsOverIsSaidUntilItCountsAgain) {
    Watched watched;
    watched.cpu(job_of({{TaskKind::ffmpeg, {"psnr"}}}), [&](const auto& progress, const auto& status) {
        RunStatus bars{"TEXT", StatusKind::step, Activity::black_bars};
        bars.progress = StepProgress{8, 20, 4.4};
        status(bars);
        status({"TEXT"});
        progress(55, 100);
        status({"TEXT", StatusKind::decoder_fallback, Activity::none, Restart::other_decoder});
        status({"TEXT"});
        status(bars);
        status({"TEXT"});
        progress(0, 100);
        progress(1, 100);
        EXPECT_EQ(watched.pass("psnr").length, 100);
        progress(120, whole_so_far(120, 100));
        EXPECT_TRUE(watched.pass("psnr").past_length);
        progress(121, 121);
        const auto end = watched.pass("psnr");
        EXPECT_EQ(end.phase, PassPhase::finishing);
        EXPECT_EQ(end.length, 121);
    });
    EXPECT_EQ(watched.said,
              (Lines{"Starting | CPU metrics: PSNR", "Checking for black bars 40.0% (0:00:04 remaining) | CPU metrics: PSNR",
                     "Starting | CPU metrics: PSNR", "runs | CPU metrics: PSNR   55.0%",
                     "Starting over with another decoder | CPU metrics: PSNR", "runs | CPU metrics: PSNR   1.0%",
                     "More frames than expected | CPU metrics: PSNR",
                     "Finishing | CPU metrics: PSNR   100.0%", "Finishing | CPU metrics done"}));
}

// Two passes one after the other as one run (low memory): the second counts on from where the first really ended, also
// when that was past what the videos' lengths promised.
TEST(RunStates, PassesInSequenceCountOnFromTheOneBefore) {
    std::vector<std::pair<long long, long long>> told;
    PartsInSequence passes([&told](long long done, long long whole) { told.emplace_back(done, whole); }, 2);
    const ProgressCallback first = passes.next();
    first(50, 100);
    first(101, 0);
    first(102, 102);
    const ProgressCallback second = passes.next();
    second(0, 100);
    second(102, 102);
    EXPECT_EQ(told,
              (std::vector<std::pair<long long, long long>>{{50, 200}, {101, 0}, {102, 204}, {102, 202}, {204, 204}}));
    EXPECT_FALSE(PartsInSequence(nullptr, 2).next());
}

// "Finishing" is said by the scorer (its last report: as many frames as it counts in all), not read from the count:
// the videos' lengths may promise a frame more or fewer than come.
TEST(RunStates, TheScorerSaysItsLastFrameIsIn) {
    for (const long long promised : {99LL, 100LL, 101LL}) {
        SCOPED_TRACE(promised);
        Watched watched;
        watched.cpu(job_of({{TaskKind::ffmpeg, {"psnr"}}}), [&](const auto& progress, const auto&) {
            for (const long long done : {50LL, 99LL, 100LL}) {
                progress(done, whole_so_far(done, promised));
                if (done == 99 && promised == 100) {
                    EXPECT_EQ(watched.pass("psnr").length, 100);
                }
            }
            if (promised == 100) {
                const auto at_estimate = watched.pass("psnr");
                EXPECT_EQ(at_estimate.length, 100);
                EXPECT_EQ(at_estimate.phase, PassPhase::playing);
                EXPECT_FALSE(at_estimate.past_length);
            }
            progress(100, 100);
        });
        const auto& said = watched.said;
        ASSERT_GE(said.size(), 4u);
        EXPECT_EQ(said.back(), "Finishing | CPU metrics done");
        EXPECT_EQ(said[said.size() - 2], "Finishing | CPU metrics: PSNR   100.0%");
        const bool past_it = said[said.size() - 3] == "More frames than expected | CPU metrics: PSNR";
        EXPECT_EQ(past_it, promised == 99) << said[said.size() - 3];
    }
}

}  // namespace
}  // namespace vml
