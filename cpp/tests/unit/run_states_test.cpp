// What a video's lines say as its run goes: the real scheduler and video runs (job_runner.h), with stand-in scorers that
// send the events the real ones send, in their order. The catalog (video_words_test.cpp) holds the words; these hold each
// to what really runs.
#include <gtest/gtest.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <functional>
#include <iterator>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

#include "run_fixtures.h"
#include "slower_progress.h"
#include "vml/job_runner.h"
#include "vml/run_errors.h"
#include "vml/run_record.h"

namespace vml {

using test::job_of;
using test::output_with;
using test::result_with;

namespace {

using Lines = std::vector<std::string>;

// A run watched from its events, as the programs watch theirs: what each video's lines say after each event (said_of),
// once for as long as it stays the same.
class Watched {
public:
    RunEvents events() {
        RunEvents events;
        test::hold_to_the_rules(events, [this](std::size_t video, const VideoState& state) {
            const std::string text = test::said_of(state);
            const std::lock_guard lock(mutex_);
            if (said_[video].empty() || said_[video].back() != text) {
                said_[video].push_back(text);
            }
            changed_.notify_all();
        });
        events.job_facts = [this](std::size_t, const RunFacts& facts) {
            const std::lock_guard lock(mutex_);
            facts_ = facts;
        };
        return events;
    }

    Lines said(std::size_t video = 0) const {
        const std::lock_guard lock(mutex_);
        return said_.at(video);
    }
    std::string now(std::size_t video = 0) const { return said(video).back(); }
    RunFacts facts() const {
        const std::lock_guard lock(mutex_);
        return facts_;
    }

    // Waits until the lines of `video` say `text`, at most a minute. False when they never did.
    bool comes_to_say(const std::string& text, std::size_t video = 0) {
        std::unique_lock lock(mutex_);
        return changed_.wait_for(lock, std::chrono::minutes(1), [&] {
            return said_.contains(video) && said_.at(video).back().find(text) != std::string::npos;
        });
    }

private:
    mutable std::mutex mutex_;
    std::condition_variable changed_;
    std::map<std::size_t, Lines> said_;
    RunFacts facts_;
};

// A video with one task that Vship scores.
VmafJob vship_job(const std::vector<std::string>& keys) {
    VmafJob job = job_of({});
    job.metric_keys = keys;
    job.tasks = {{TaskKind::perceptual, keys}};
    return job;
}

using VshipScorer = std::function<PerceptualTaskOutput(const PerceptualHooks&)>;

// Runs `job`, its Vship task scored by `scorer`.
void run_vship(const VmafJob& job, Watched& watched, const VshipScorer& scorer) {
    run_jobs(
        {job}, watched.events(),
        [](const VmafJob&, const VmafOptions&, const ProgressCallback&, const StatusCallback&, const CancelToken&) {
            return ComparisonResult();
        },
        [&scorer](const VmafJob&, const std::vector<std::string>&, bool, const PerceptualHooks& hooks,
                  const CancelToken&) { return scorer(hooks); },
        true, gpu_pass_capacity, CancelToken());
}

// Without a usable GPU, SSIMULACRA2 runs on the CPU in the GPU's queue, one at a time with the video's other heavy
// metric: the CPU's line names the one that runs, and nothing is said of a GPU that is not there.
TEST(RunStates, HeavyMetricsWithoutAGpuAreTheCpus) {
    VmafJob job = job_of({{TaskKind::ffmpeg, {"vmaf"}}});
    job.metric_keys.emplace_back("ssimulacra2");
    job.tasks.push_back({TaskKind::perceptual, {"ssimulacra2"}});
    job.tasks[0].heavy_cpu = true;
    job.tasks[1].heavy_cpu = true;
    Watched watched;
    run_jobs(
        {job}, watched.events(),
        [&](const VmafJob&, const VmafOptions&, const ProgressCallback&, const StatusCallback&, const CancelToken&) {
            EXPECT_TRUE(watched.now().ends_with(": VMAF v0.6.1")) << watched.now();
            return result_with({{"vmaf", {0, 1}}});
        },
        [&](const VmafJob&, const std::vector<std::string>& keys, bool, const PerceptualHooks& hooks,
            const CancelToken&) {
            hooks.on_cpu(keys);
            EXPECT_TRUE(watched.now().ends_with(": SSIMULACRA2")) << watched.now();
            return output_with({{"ssimulacra2", {0, 1}}}, 2);
        },
        true, gpu_pass_capacity, CancelToken());
    for (const std::string& line : watched.said()) {
        EXPECT_EQ(line.find("GPU"), std::string::npos) << line;
    }
}

// A video whose PSNR another video's keeps waiting says so.
TEST(RunStates, AMetricWaitsForAnotherVideosByItsPlace) {
    const VmafJob job = job_of({{TaskKind::ffmpeg, {"psnr"}}, {TaskKind::gpu_vmaf, {"vmaf"}}});
    Watched watched;
    std::atomic<int> psnrs = 0;
    bool said = false;
    run_jobs(
        {job, job}, watched.events(),
        [&](const VmafJob&, const VmafOptions& options, const ProgressCallback&, const StatusCallback&,
            const CancelToken&) {
            const std::string key = options.requested_metrics().front();
            if (key == "psnr" && psnrs++ == 0) {
                said = watched.comes_to_say("CPU metrics: PSNR queued (waiting for a free CPU slot)", 1);
            }
            return result_with({{key, {0}}});
        },
        CancelToken());
    EXPECT_TRUE(said) << testing::PrintToString(watched.said(1));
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
    const VmafJob job = job_of({{TaskKind::gpu_vmaf, {"vmaf"}}, {TaskKind::ffmpeg, {"ms_ssim"}}});
    VmafJob one_lane = job;
    one_lane.tasks[1].engine_lane = true;
    EXPECT_THROW(run_jobs(
                     {one_lane}, events,
                     [](const VmafJob&, const VmafOptions& options, const ProgressCallback&, const StatusCallback&,
                        const CancelToken&) { return result_with({{options.requested_metrics().front(), {0}}}); },
                     CancelToken()),
                 std::runtime_error);
    EXPECT_EQ(end, VideoEnd::failed);
}

// A reason belongs to the metrics it is about. VMAF's check of the GPU failed: PSNR beside it only starts.
TEST(RunStates, AFailedCheckIsSaidOfItsMetricsAlone) {
    VmafJob job = job_of({{TaskKind::ffmpeg, {"vmaf", "psnr"}}});
    job.tasks[0].fallbacks = {{.text = "NOTE", .backup = {Backup::cpu_without_gpu, {"vmaf"}, "why"}}};
    Watched watched;
    run_jobs(
        {job}, watched.events(),
        [](const VmafJob&, const VmafOptions&, const ProgressCallback& progress, const StatusCallback&,
           const CancelToken&) {
            progress(0, 100, 0.0);
            progress(10, 100, 5.0);
            return result_with({{"vmaf", {0, 1}}, {"psnr", {0, 1}}});
        },
        CancelToken());
    EXPECT_EQ(watched.said(),
              (Lines{"Starting | CPU metrics: VMAF v0.6.1, PSNR",
                     "Starting on the CPU instead of the GPU | CPU metrics: VMAF v0.6.1 (starting on the CPU instead of "
                     "the GPU)   ·   CPU metrics: PSNR starting",
                     "runs | CPU metrics: VMAF v0.6.1, PSNR   10.0% (5.0 fps, 0:00:18 remaining)",
                     "Finishing | CPU metrics done"}));
}

// CAMBI fails on the GPU beside PSNR: it alone moves to the CPU, at once, and PSNR, never on the GPU, starts over with
// it.
TEST(RunStates, AMetricLeavesTheGpuAlone) {
    VmafJob job = job_of({{TaskKind::ffmpeg, {"psnr", "cambi"}}});
    Watched watched;
    run_jobs(
        {job}, watched.events(),
        [&](const VmafJob&, const VmafOptions&, const ProgressCallback& progress, const StatusCallback& status,
            const CancelToken&) {
            status({metrics_on_gpu_text({"psnr", "cambi"}, {"cambi"}), StatusKind::metrics_on_gpu});
            progress(50, 100, 5.0);
            status({.text = "TEXT", .restart = Restart::gpu_error, .to_cpu = {"cambi"}});
            status({metrics_on_gpu_text({"psnr", "cambi"}, {}), StatusKind::metrics_on_gpu});
            progress(0, 100, 0.0);
            progress(10, 100, 5.0);
            return result_with({{"psnr", {0, 1}}, {"cambi", {0, 1}}});
        },
        CancelToken());
    EXPECT_EQ(
        watched.said(),
        (Lines{"Starting | CPU metrics: PSNR, CAMBI", "Starting | CPU metrics: PSNR | GPU metrics: CAMBI",
               "runs | CPU metrics: PSNR   50.0% (5.0 fps, 0:00:10 remaining) | "
               "GPU metrics: CAMBI   50.0% (5.0 fps, 0:00:10 remaining)",
               "Starting over on the CPU after a GPU error | CPU metrics: PSNR (starting over after a GPU error)   ·   "
               "CPU metrics: CAMBI (starting over on the CPU after a GPU error)",
               "runs | CPU metrics: PSNR, CAMBI   10.0% (5.0 fps, 0:00:18 remaining)", "Finishing | CPU metrics done"}));
}

// Frames counted from the start again with no word of why: it starts over, and its percent does not just fall.
TEST(RunStates, ACountThatFallsIsAStartOver) {
    Watched watched;
    run_jobs(
        {job_of({{TaskKind::ffmpeg, {"psnr"}}})}, watched.events(),
        [](const VmafJob&, const VmafOptions&, const ProgressCallback& progress, const StatusCallback&,
           const CancelToken&) {
            progress(60, 100, 10.0);
            progress(1, 100, 0.0);  // its first report may have a frame already
            progress(10, 100, 5.0);
            return result_with({{"psnr", {0, 1}}});
        },
        CancelToken());
    EXPECT_EQ(watched.said(),
              (Lines{"Starting | CPU metrics: PSNR", "runs | CPU metrics: PSNR   60.0% (10.0 fps, 0:00:04 remaining)",
                     "Starting over after an error | CPU metrics: PSNR",
                     "runs | CPU metrics: PSNR   10.0% (5.0 fps, 0:00:18 remaining)", "Finishing | CPU metrics done"}));
}

// A part of a task scored beside the rest starts over: its metrics say so, and the others go on with their figures.
TEST(RunStates, APartThatStartsOverIsSaidOfItsMetricsAlone) {
    Watched watched;
    run_jobs(
        {job_of({{TaskKind::ffmpeg, {"psnr", "xpsnr"}}})}, watched.events(),
        [](const VmafJob&, const VmafOptions&, const ProgressCallback& progress, const StatusCallback& status,
           const CancelToken&) {
            progress(60, 100, 10.0);
            status({.text = "again", .restart = Restart::read_problem, .restarting = {"xpsnr"}});
            progress(1, 100, 10.0);  // of the part behind
            return result_with({{"psnr", {0, 1}}, {"xpsnr", {0, 1}}});
        },
        CancelToken());
    EXPECT_EQ(
        watched.said(),
        (Lines{"Starting | CPU metrics: PSNR, XPSNR",
               "runs | CPU metrics: PSNR, XPSNR   60.0% (10.0 fps, 0:00:04 remaining)",
               "runs | CPU metrics: PSNR   60.0% (10.0 fps, 0:00:04 remaining)   ·   "
               "CPU metrics: XPSNR (starting over after a problem reading a video)",
               "runs | CPU metrics: PSNR, XPSNR   1.0% (10.0 fps, 0:00:09 remaining)", "Finishing | CPU metrics done"}));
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
    run_parts::SlowerProgress progress([&reported](long long done, long long, double) { reported.push_back(done); }, 2);
    const ProgressCallback first = progress.part(0);
    const ProgressCallback second = progress.part(1);
    progress.statuses(0, {"psnr"}, on_status);
    const StatusCallback restarts = progress.restarts(1, {"xpsnr"}, on_status);
    bool fails = true;
    const auto failing = progress.ending(1, [&fails](const CancelToken&) {
        if (fails) {
            throw VmafRunError("it ended early");
        }
        return 0;
    });

    first(40, 100, 1.0);
    EXPECT_TRUE(reported.empty());  // not before both count
    second(10, 100, 1.0);
    restarts({.text = "again", .restart = Restart::decoding});
    first(50, 100, 1.0);
    second(5, 100, 1.0);
    EXPECT_EQ(reported, (std::vector<long long>{10, 5}));
    EXPECT_THROW(failing(CancelToken()), VmafRunError);
    first(60, 100, 1.0);
    first(100, 100, 1.0);
    EXPECT_EQ(reported, (std::vector<long long>{10, 5, 50, 60, 100}));
    // With the start over the other's own count, which it might not say again
    EXPECT_EQ(said, (std::vector<std::string>{"psnr 40", "xpsnr 10", "xpsnr again", "psnr 40", "psnr 50", "xpsnr 5",
                                              "psnr 60", "psnr 100"}));
}

// A video with every score saved has no metrics to say, from its start.
TEST(RunStates, AVideoWithNothingToCalculateIsFinishing) {
    Watched watched;
    run_jobs(
        {job_of({})}, watched.events(),
        [](const VmafJob&, const VmafOptions&, const ProgressCallback&, const StatusCallback&, const CancelToken&) {
            return ComparisonResult();
        },
        CancelToken());
    EXPECT_EQ(watched.said(), Lines{"Finishing"});
}

// A pass that gave no scores of its metric: its task may try it again once the others of it are done, for which it waits.
TEST(RunStates, AMetricWithoutScoresWaitsForItsTasksOthers) {
    Watched watched;
    run_vship(vship_job({"cvvdp", "ssimulacra2"}), watched, [&](const PerceptualHooks& hooks) {
        hooks.on_cpu({"ssimulacra2"});
        hooks.on_pass(1, 2, {"cvvdp"});
        hooks.on_progress(10, 200, 10.0);
        hooks.on_pass(2, 2, {"ssimulacra2"});  // the first gave none
        hooks.on_progress(120, 200, 10.0);
        EXPECT_TRUE(watched.now().ends_with(
            "GPU metrics: CVVDP queued (waiting for this video's SSIMULACRA2 to finish)"))
            << watched.now();
        return output_with({{"ssimulacra2", {0, 1}}}, 2);
    });
    EXPECT_TRUE(watched.now().ends_with("GPU metrics: CVVDP failed")) << watched.now();
}

// Each of Vship's metrics in a task of its own: after CVVDP's has failed, nothing is said to wait for it (the states'
// rules, hold_to_the_rules), and its line says so.
TEST(RunStates, AFailedTaskIsNotWaitedFor) {
    VmafJob job = job_of({{TaskKind::ffmpeg, {"vmaf"}}});
    job.tasks[0].heavy_cpu = true;
    job.metric_keys = {"vmaf", "cvvdp", "ssimulacra2"};
    job.tasks.insert(job.tasks.begin(), {TaskKind::perceptual, {"cvvdp", "ssimulacra2"}});
    job.tasks[0].heavy_cpu = true;
    Watched watched;
    run_jobs(
        {job}, watched.events(),
        [](const VmafJob&, const VmafOptions&, const ProgressCallback&, const StatusCallback&, const CancelToken&) {
            return result_with({{"vmaf", {0, 1}}});
        },
        [](const VmafJob&, const std::vector<std::string>& keys, bool, const PerceptualHooks&,
            const CancelToken&) -> PerceptualTaskOutput {
            if (keys == std::vector<std::string>{"cvvdp"}) {
                throw std::runtime_error("no memory left");
            }
            return output_with({{"ssimulacra2", {0, 1}}}, 2);
        },
        false, gpu_pass_capacity, CancelToken());
    EXPECT_NE(watched.now().find("CVVDP failed"), std::string::npos) << watched.now();
}

// Vship's check fails for SSIMULACRA2 alone: CVVDP, which its task calculates too, is not said to move.
TEST(RunStates, VshipsFailedCheckIsSaidOfTheMetricsItMoves) {
    Watched watched;
    run_vship(vship_job({"cvvdp", "ssimulacra2"}), watched, [&](const PerceptualHooks& hooks) {
        hooks.on_status({.text = "TEXT",
                         .kind = StatusKind::gpu_perceptual_failed,
                         .restart = Restart::no_gpu,
                         .restarting = {"ssimulacra2"},
                         .to_cpu = {"ssimulacra2"}});
        hooks.on_cpu({"ssimulacra2"});
        hooks.on_pass(1, 1, {"ssimulacra2"});
        hooks.on_progress(10, 100, 5.0);
        return output_with({{"ssimulacra2", {0, 1}}}, 2);
    });
    const Lines said = watched.said();
    ASSERT_GE(said.size(), 2u);
    EXPECT_EQ(said[1],
              "Starting on the CPU instead of the GPU | CPU metrics: SSIMULACRA2 (starting on the CPU instead of the GPU) | "
              "GPU metrics: CVVDP starting");
}

// SSIMULACRA2, then Butteraugli on the CPU, each in a pass of its own: the line says which is under way, the one before
// is done, and the second starts as the first did. Planned for the CPU (Vship found no GPU), they are never the GPU's.
TEST(RunStates, VshipsMetricsOnTheCpuAreSaidOneAfterTheOther) {
    for (const TaskKind kind : {TaskKind::perceptual, TaskKind::perceptual_cpu}) {  // in the GPU's queue, or the CPU's
        VmafJob job = vship_job({"ssimulacra2", "butteraugli"});
        job.tasks[0].kind = kind;
        job.tasks[0].heavy_cpu = true;
        Watched watched;
        run_vship(job, watched, [&](const PerceptualHooks& hooks) {
            const std::vector<std::string> keys{"ssimulacra2", "butteraugli"};
            if (kind == TaskKind::perceptual) {
                hooks.on_status({.text = "TEXT", .restart = Restart::no_gpu, .restarting = keys, .to_cpu = keys});
            }
            hooks.on_cpu(keys);
            hooks.on_pass(1, 2, {"ssimulacra2"});
            hooks.on_progress(10, 200, 5.0);
            hooks.on_progress(100, 200, 5.0);
            hooks.on_pass_done(output_with({{"ssimulacra2", {0, 1}}}, 2));
            hooks.on_pass(2, 2, {"butteraugli"});
            EXPECT_TRUE(watched.now().ends_with(" | CPU metrics 2 of 2: Butteraugli")) << watched.now();
            hooks.on_progress(110, 200, 5.0);
            EXPECT_EQ(watched.now(), "runs | CPU metrics 2 of 2: Butteraugli   10.0% (5.0 fps, 0:00:18 remaining)");
            return output_with({{"ssimulacra2", {0, 1}}, {"butteraugli", {0, 1}}}, 2);
        });
        for (const std::string& line : watched.said()) {
            EXPECT_EQ(line.find("GPU metrics"), std::string::npos) << line;
        }
    }
}

// A pass that ends without one of its metrics' scores: the next may still bring them, so the metric has not failed
// and is not counted as ended, until the task has.
TEST(RunStates, AMetricHasFailedOnceItsTaskHasEnded) {
    Watched watched;
    run_vship(vship_job({"ssimulacra2", "butteraugli"}), watched, [&](const PerceptualHooks& hooks) {
        hooks.on_pass(1, 2, {"ssimulacra2"});
        hooks.on_progress(50, 200, 5.0);
        hooks.on_pass(2, 2, {"butteraugli"});  // SSIMULACRA2 gave no scores
        hooks.on_progress(150, 200, 5.0);
        EXPECT_EQ(watched.now().find("failed"), std::string::npos) << watched.now();
        return output_with({{"butteraugli", {0, 1}}}, 2);
    });
    EXPECT_EQ(watched.now(), "Finishing | GPU metrics 1 of 2: SSIMULACRA2 failed");
}

// A task's later pass starts, as its first did, until it counts a frame: not "0.0%" while its decoders start.
TEST(RunStates, ALaterPassStartsUntilItsFirstFrame) {
    Watched watched;
    run_vship(vship_job({"ssimulacra2", "butteraugli"}), watched, [&](const PerceptualHooks& hooks) {
        hooks.on_pass(1, 2, {"ssimulacra2"});
        hooks.on_progress(100, 200, 50.0);
        hooks.on_pass_done(output_with({{"ssimulacra2", {0, 1}}}, 2));
        hooks.on_pass(2, 2, {"butteraugli"});
        hooks.on_progress(100, 200, 0.0);
        EXPECT_EQ(watched.now(), "Starting | GPU metrics 2 of 2: Butteraugli");
        hooks.on_progress(110, 200, 5.0);
        EXPECT_EQ(watched.now(), "runs | GPU metrics 2 of 2: Butteraugli   10.0% (5.0 fps, 0:00:18 remaining)");
        return output_with({{"ssimulacra2", {0, 1}}, {"butteraugli", {0, 1}}}, 2);
    });
}

// A Vship metric that failed beside other GPU metrics runs again on its own (gpu_retry_alone): until it can, it is not
// said to run, the pass done before it stays done, and its retry counts from 0.
TEST(RunStates, ARetryAloneIsSaidFromItsStart) {
    Watched watched;
    run_vship(vship_job({"ssimulacra2", "butteraugli"}), watched, [&](const PerceptualHooks& hooks) {
        hooks.on_pass(1, 2, {"ssimulacra2"});
        hooks.on_progress(100, 200, 50.0);
        hooks.on_pass_done(output_with({{"ssimulacra2", {0, 1}}}, 2));
        hooks.on_pass(2, 2, {"butteraugli"});
        hooks.on_progress(150, 200, 50.0);
        hooks.on_status(gpu_retry_alone_status({"butteraugli"}, true));
        EXPECT_EQ(watched.now(), "Starting | GPU metrics 2 of 2: Butteraugli");
        hooks.on_pass(3, 3, {"butteraugli"});
        hooks.on_progress(10, 100, 0.0);
        EXPECT_EQ(watched.now(), "runs | GPU metrics 2 of 2: Butteraugli   10.0%");
        return output_with({{"ssimulacra2", {0, 1}}, {"butteraugli", {0, 1}}}, 2);
    });
}

// Vship's metrics that failed in a shared pass are retried in passes of their own, whose progress goes on counting after
// what the shared pass had reached: the lines say why they start over, then each retry's own share, from 0.
TEST(RunStates, RetriesOfASharedPassCountFromTheirOwnStart) {
    Watched watched;
    run_vship(vship_job({"ssimulacra2", "butteraugli"}), watched, [&](const PerceptualHooks& hooks) {
        hooks.on_pass(1, 1, {"ssimulacra2", "butteraugli"});
        hooks.on_progress(100, 250, 50.0);
        hooks.on_status({.text = "TEXT", .restart = Restart::gpu_error});
        EXPECT_EQ(watched.now(), "Starting over after a GPU error | GPU metrics: SSIMULACRA2, Butteraugli");
        hooks.on_pass(2, 3, {"ssimulacra2"});
        hooks.on_progress(110, 600, 0.0);  // 10 of its 250
        EXPECT_EQ(watched.now(), "runs | GPU metrics 1 of 2: SSIMULACRA2   4.0%");
        return output_with({{"ssimulacra2", {0, 1}}, {"butteraugli", {0, 1}}}, 2);
    });
}

// Why a pass starts over is said through what its next start says, until frames are counted again. The scorers' texts
// never are. Frames past the total say that the total was wrong. It is finishing once its scorer says that the last frame
// is in.
TEST(RunStates, TheReasonAPassStartsOverIsSaidUntilItCountsAgain) {
    Watched watched;
    run_jobs(
        {job_of({{TaskKind::ffmpeg, {"psnr"}}})}, watched.events(),
        [](const VmafJob&, const VmafOptions&, const ProgressCallback& progress, const StatusCallback& status,
           const CancelToken&) {
            RunStatus bars{"TEXT", StatusKind::step, Activity::black_bars};
            bars.progress = StepProgress{8, 20, 4.4};
            status(bars);
            status({"TEXT"});
            progress(55, 100, 10.0);
            status({"TEXT", StatusKind::decoder_fallback, Activity::none, Restart::other_decoder});
            status({"TEXT"});
            status(bars);
            status({"TEXT"});
            progress(0, 100, 0.0);
            progress(1, 100, 0.0);
            progress(120, whole_so_far(120, 100), 10.0);
            progress(121, 121, 10.0);
            return result_with({{"psnr", {0, 1}}});
        },
        CancelToken());
    EXPECT_EQ(watched.said(),
              (Lines{"Starting | CPU metrics: PSNR", "Checking for black bars 40.0% (0:00:04 remaining) | CPU metrics: PSNR",
                     "Starting | CPU metrics: PSNR", "runs | CPU metrics: PSNR   55.0% (10.0 fps, 0:00:04 remaining)",
                     "Starting over with another decoder | CPU metrics: PSNR", "runs | CPU metrics: PSNR   1.0%",
                     "More frames than expected | CPU metrics: PSNR   10.0 fps",
                     "Finishing | CPU metrics: PSNR   100.0%", "Finishing | CPU metrics done"}));
}

// The results' passes have their own frames and speeds: of a retry alone after its first try's 50, and of stock Vship's
// second pass after the app's own Vship had counted on past it.
TEST(RunStates, ARetrysPassCountsItsOwnFrames) {
    for (const bool alone : {true, false}) {
        Watched watched;
        run_vship(vship_job({"ssimulacra2", "butteraugli"}), watched, [&](const PerceptualHooks& hooks) {
            hooks.on_pass(1, 2, {"ssimulacra2"});
            hooks.on_progress(0, 200, 0.0);
            hooks.on_progress(100, 200, 50.0);
            hooks.on_pass_done(output_with({{"ssimulacra2", {0, 1}}}, 2));
            hooks.on_pass(2, 2, {"butteraugli"});
            hooks.on_progress(100, 200, 0.0);
            hooks.on_progress(150, 200, 50.0);
            if (alone) {
                hooks.on_status(gpu_retry_alone_status({"butteraugli"}, false));
                hooks.on_pass(3, 3, {"butteraugli"});
            } else {
                hooks.on_status({.text = "TEXT", .restart = Restart::gpu_error, .restarting = {"butteraugli"}});
                hooks.on_pass(1, 1, {"butteraugli"});
            }
            hooks.on_progress(0, 100, 0.0);
            hooks.on_progress(40, 100, 5.0);
            EXPECT_EQ(watched.now(), "runs | GPU metrics 2 of 2: Butteraugli   40.0% (5.0 fps, 0:00:12 remaining)");
            hooks.on_progress(100, 100, 5.0);
            return output_with({{"ssimulacra2", {0, 1}}, {"butteraugli", {0, 1}}}, 2);
        });
        const RunFacts facts = watched.facts();
        ASSERT_FALSE(facts.passes.empty());
        EXPECT_EQ(facts.passes.back().metric_keys, std::vector<std::string>{"butteraugli"});
        EXPECT_EQ(facts.passes.back().frames, 100) << alone;
    }
}

// Two passes one after the other as one run (low memory): the second counts on from where the first really ended, also
// when that was past what the videos' lengths promised.
TEST(RunStates, PassesInSequenceCountOnFromTheOneBefore) {
    std::vector<std::pair<long long, long long>> told;
    PartsInSequence passes([&told](long long done, long long whole, double) { told.emplace_back(done, whole); }, 2);
    const ProgressCallback first = passes.next();
    first(50, 100, 1.0);
    first(101, 0, 1.0);
    first(102, 102, 1.0);
    const ProgressCallback second = passes.next();
    second(0, 100, 1.0);
    second(102, 102, 1.0);
    EXPECT_EQ(told,
              (std::vector<std::pair<long long, long long>>{{50, 200}, {101, 0}, {102, 204}, {102, 202}, {204, 204}}));
    EXPECT_FALSE(PartsInSequence(nullptr, 2).next());
}

// "Finishing" is said by the scorer (its last report: as many frames as it counts in all), not read from the count:
// the videos' lengths may promise a frame more or fewer than come.
TEST(RunStates, TheScorerSaysItsLastFrameIsIn) {
    for (const long long promised : {99LL, 100LL, 101LL}) {
        Watched watched;
        run_jobs(
            {job_of({{TaskKind::ffmpeg, {"psnr"}}})}, watched.events(),
            [promised](const VmafJob&, const VmafOptions&, const ProgressCallback& progress, const StatusCallback&,
                       const CancelToken&) {
                for (const long long done : {50LL, 99LL, 100LL}) {
                    progress(done, whole_so_far(done, promised), 10.0);
                }
                progress(100, 100, 10.0);
                return result_with({{"psnr", {0, 1}}});
            },
            CancelToken());
        const Lines said = watched.said();
        ASSERT_GE(said.size(), 4u);
        EXPECT_EQ(said.back(), "Finishing | CPU metrics done");
        EXPECT_EQ(said[said.size() - 2], "Finishing | CPU metrics: PSNR   100.0%");
        const bool past_it = said[said.size() - 3] == "More frames than expected | CPU metrics: PSNR   10.0 fps";
        EXPECT_EQ(past_it, promised == 99) << said[said.size() - 3];
    }
}

}  // namespace
}  // namespace vml
