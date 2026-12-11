// What a video's line says as its run goes: the real scheduler and video
// runs (job_runner.h), with stand-in scorers that send the events the real
// ones send, in their order. The catalog (run_line_test.cpp) holds the words;
// these hold each to what really runs.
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
#include "vml/run_line.h"
#include "vml/run_record.h"

namespace vml {

using test::job_of;
using test::output_with;
using test::result_with;

namespace {

using Lines = std::vector<std::string>;

// A run watched from its events, as the programs watch theirs: each video's line after each event, once for as long
// as it stays the same.
class Watched {
public:
    RunEvents events() {
        RunEvents events;
        test::hold_to_the_rules(events);
        events.task_progress = [this](std::size_t video, const std::vector<TaskSnapshot>& tasks) {
            const MetricLine line = metric_line(tasks, false);
            std::string text;
            for (const std::string& part : line.parts) {
                text += (text.empty() ? "" : " | ") + part;
            }
            const std::lock_guard lock(mutex_);
            hold_waits_to_their_tasks(tasks);
            latest_[video] = tasks;
            tooltips_[video] = line.tooltip;
            if (said_[video].empty() || said_[video].back() != text) {
                said_[video].push_back(text);
            }
            changed_.notify_all();
        };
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
    std::string tooltip() const {
        const std::lock_guard lock(mutex_);
        return tooltips_.at(0);
    }
    TaskSnapshot task() const {
        const std::lock_guard lock(mutex_);
        return latest_.at(0).front();
    }
    RunFacts facts() const {
        const std::lock_guard lock(mutex_);
        return facts_;
    }

    // Waits until the line of `video`, or its tooltip (which names the metrics the line leaves out), says `text`, at
    // most a minute. False when it never did.
    bool comes_to_say(const std::string& text, std::size_t video = 0) {
        std::unique_lock lock(mutex_);
        return changed_.wait_for(lock, std::chrono::minutes(1), [&] {
            return said_.contains(video) && (said_.at(video).back().find(text) != std::string::npos ||
                                             tooltips_.at(video).find(text) != std::string::npos);
        });
    }

private:
    // A metric another one waits for is under way: in a task that neither waits nor has ended.
    static void hold_waits_to_their_tasks(const std::vector<TaskSnapshot>& tasks) {
        for (const TaskSnapshot& waiting : tasks) {
            for (const std::string& key : waiting.waiting_on) {
                EXPECT_TRUE(std::any_of(tasks.begin(), tasks.end(), [&key](const TaskSnapshot& task) {
                    return std::count(task.metric_keys.begin(), task.metric_keys.end(), key) > 0 &&
                           task.state != TaskStatus::waiting &&
                           !task_ended(task.state);
                })) << key;
            }
        }
    }

    mutable std::mutex mutex_;
    std::condition_variable changed_;
    std::map<std::size_t, Lines> said_;
    std::map<std::size_t, std::string> tooltips_;
    std::map<std::size_t, std::vector<TaskSnapshot>> latest_;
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

// Cancel: a video with one task says so too, before that task has ended.
TEST(RunStates, ACancelledOneTaskVideoIsCanceling) {
    Watched watched;
    CancelToken cancel;
    run_jobs(
        {job_of({{TaskKind::ffmpeg, {"psnr"}}})}, watched.events(),
        [&](const VmafJob&, const VmafOptions&, const ProgressCallback& progress, const StatusCallback&,
            const CancelToken& token) {
            progress(42, 100, 9.8);
            cancel.cancel();
            token.throw_if_cancelled();
            return ComparisonResult();
        },
        cancel);
    EXPECT_EQ(watched.said(), (Lines{"CPU metric: PSNR (starting)", "CPU metric: PSNR 42.0% (9.8 fps, 0:00:05 "
                                                                   "remaining)", "Canceling..."}));
}

// Without a usable GPU, SSIMULACRA2 runs on the CPU in the GPU's queue, one at a time with the video's other heavy
// metric: whichever starts second waits for the other by name, never for a GPU that is not there.
TEST(RunStates, AHeavyMetricWaitsForTheOtherByName) {
    VmafJob job = job_of({{TaskKind::ffmpeg, {"vmaf"}}});
    job.metric_keys.emplace_back("ssimulacra2");
    job.tasks.push_back({TaskKind::perceptual, {"ssimulacra2"}});
    job.tasks[0].heavy_cpu = true;
    job.tasks[1].heavy_cpu = true;
    Watched watched;
    std::atomic<bool> second = false;
    std::atomic<bool> named = false;
    const auto waits_for = [&](const std::string& other, const std::string& own) {
        if (!second.exchange(true)) {
            named = watched.comes_to_say("CPU metric: " + other + " (waiting for " + own + " to finish)");
        }
    };
    run_jobs(
        {job}, watched.events(),
        [&](const VmafJob&, const VmafOptions&, const ProgressCallback&, const StatusCallback&, const CancelToken&) {
            waits_for("SSIMULACRA2", "VMAF v0.6.1");
            return result_with({{"vmaf", {0, 1}}});
        },
        [&](const VmafJob&, const std::vector<std::string>& keys, bool, const PerceptualHooks& hooks,
            const CancelToken&) {
            hooks.on_cpu(keys);
            waits_for("VMAF v0.6.1", "SSIMULACRA2");
            return output_with({{"ssimulacra2", {0, 1}}}, 2);
        },
        true, gpu_pass_capacity, CancelToken());
    EXPECT_TRUE(named) << testing::PrintToString(watched.said());
    for (const std::string& line : watched.said()) {
        EXPECT_EQ(line.find("waiting for the"), std::string::npos) << line;
        EXPECT_EQ(line.find("GPU"), std::string::npos) << line;
    }
}

// A video whose PSNR another video's keeps waiting says so; that video's own never did.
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
                said = watched.comes_to_say("CPU metric: PSNR (waiting for the CPU)", 1);
            }
            return result_with({{key, {0}}});
        },
        CancelToken());
    EXPECT_TRUE(said) << testing::PrintToString(watched.said(1));
    for (const std::string& line : watched.said(0)) {
        EXPECT_EQ(line.find("PSNR (waiting"), std::string::npos) << line;
    }
}

// A receiver that fails as a video is told what it waits for ends the run with its error, as any other failing does,
// and the video it was at with it.
TEST(RunStates, AReceiversErrorOverAWaitEndsTheRun) {
    RunEvents events;
    events.task_progress = [](std::size_t, const std::vector<TaskSnapshot>& tasks) {
        if (tasks.front().state == TaskStatus::done && tasks.back().state == TaskStatus::starting) {  // told its turn
            throw std::runtime_error("the receiver failed");
        }
    };
    VideoEnd end = VideoEnd::none;
    events.video_state = [&end](std::size_t, const VideoState& state) { end = state.end; };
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
    job.tasks[0].fallbacks = {{"NOTE", {"vmaf"}}};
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
              (Lines{"CPU metrics: VMAF v0.6.1, PSNR (starting)",
                     "CPU metric: PSNR (starting) | CPU metric: VMAF v0.6.1 (starting on the CPU instead of the GPU)",
                     "CPU metrics: VMAF v0.6.1, PSNR 10.0% (5.0 fps, 0:00:18 remaining)",
                     "CPU metrics: VMAF v0.6.1, PSNR (finishing)"}));
}

// CAMBI fails on the GPU beside PSNR: it alone moves to the CPU, at once, and PSNR, never on the GPU, starts over with
// it. The counts a program reads stay what they were until frames are counted again.
TEST(RunStates, AMetricLeavesTheGpuAlone) {
    VmafJob job = job_of({{TaskKind::ffmpeg, {"psnr", "cambi"}}});
    Watched watched;
    TaskSnapshot failed;
    run_jobs(
        {job}, watched.events(),
        [&](const VmafJob&, const VmafOptions&, const ProgressCallback& progress, const StatusCallback& status,
            const CancelToken&) {
            status({metrics_on_gpu_text({"psnr", "cambi"}, {"cambi"}), StatusKind::metrics_on_gpu});
            progress(50, 100, 5.0);
            status({.text = "TEXT", .restart = Restart::gpu_error, .to_cpu = {"cambi"}});
            failed = watched.task();
            status({metrics_on_gpu_text({"psnr", "cambi"}, {}), StatusKind::metrics_on_gpu});
            progress(0, 100, 0.0);
            progress(10, 100, 5.0);
            return result_with({{"psnr", {0, 1}}, {"cambi", {0, 1}}});
        },
        CancelToken());
    EXPECT_EQ(
        watched.said(),
        (Lines{"CPU metrics: PSNR, CAMBI (starting)", "CPU metric: PSNR (starting) | GPU metric: CAMBI (starting)",
               "CPU metric: PSNR 50.0% (5.0 fps, 0:00:10 remaining) | "
               "GPU metric: CAMBI 50.0% (5.0 fps, 0:00:10 remaining)",
               "CPU metric: PSNR (starting over after a GPU error) | "
               "CPU metric: CAMBI (starting over on the CPU after a GPU error)",
               "CPU metrics: PSNR, CAMBI 10.0% (5.0 fps, 0:00:18 remaining)", "CPU metrics: PSNR, CAMBI (finishing)"}));
    EXPECT_EQ(failed.current, 50);
    EXPECT_EQ(failed.expected, 100);
    EXPECT_EQ(failed.state, TaskStatus::running);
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
              (Lines{"CPU metric: PSNR (starting)", "CPU metric: PSNR 60.0% (10.0 fps, 0:00:04 remaining)",
                     "CPU metric: PSNR (starting over after an error)",
                     "CPU metric: PSNR 10.0% (5.0 fps, 0:00:18 remaining)", "CPU metric: PSNR (finishing)"}));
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
        (Lines{"CPU metrics: PSNR, XPSNR (starting)", "CPU metrics: PSNR, XPSNR 60.0% (10.0 fps, 0:00:04 remaining)",
               "CPU metric: PSNR 60.0% (10.0 fps, 0:00:04 remaining) | "
               "CPU metric: XPSNR (starting over after a problem reading a video)",
               "CPU metrics: PSNR, XPSNR 1.0% (10.0 fps, 0:00:09 remaining)", "CPU metrics: PSNR, XPSNR (finishing)"}));
}

// Parts scored side by side count as the one behind, of those still going: one that failed or ended holds nothing up.
TEST(RunStates, APartThatHasEndedHoldsNothingUp) {
    std::vector<long long> reported;
    std::vector<RunStatus> said;
    const StatusCallback on_status = [&said](const RunStatus& status) { said.push_back(status); };
    run_parts::SlowerProgress progress([&reported](long long done, long long, double) { reported.push_back(done); }, 2);
    const ProgressCallback first = progress.part(0);
    const ProgressCallback second = progress.part(1);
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
    progress.restarts(1, {"xpsnr"}, on_status)({.text = "again", .restart = Restart::decoding});
    first(50, 100, 1.0);
    second(5, 100, 1.0);
    EXPECT_EQ(reported, (std::vector<long long>{10, 5}));
    EXPECT_THROW(failing(CancelToken()), VmafRunError);
    first(60, 100, 1.0);
    first(100, 100, 1.0);
    EXPECT_EQ(reported, (std::vector<long long>{10, 5, 50, 60, 100}));
    ASSERT_EQ(said.size(), 1u);
    EXPECT_EQ(said[0].restarting, std::vector<std::string>{"xpsnr"});
}

// A video with every score saved, whose frames are counted: its line says so from its start.
TEST(RunStates, AVideoWithNothingToCalculateIsFinishing) {
    Watched watched;
    run_jobs(
        {job_of({})}, watched.events(),
        [](const VmafJob&, const VmafOptions&, const ProgressCallback&, const StatusCallback&, const CancelToken&) {
            return ComparisonResult();
        },
        CancelToken());
    EXPECT_EQ(watched.said(), Lines{"finishing"});
}

// A metric that failed is not waited for: the pass of its task under way is.
TEST(RunStates, AFailedMetricIsNotWaitedFor) {
    VmafJob job = job_of({{TaskKind::ffmpeg, {"vmaf"}}});
    job.tasks[0].heavy_cpu = true;
    job.metric_keys = {"vmaf", "cvvdp", "ssimulacra2"};
    job.tasks.insert(job.tasks.begin(), {TaskKind::perceptual, {"cvvdp", "ssimulacra2"}});
    job.tasks[0].heavy_cpu = true;
    Watched watched;
    std::atomic<bool> vship_first = false;
    run_jobs(
        {job}, watched.events(),
        [](const VmafJob&, const VmafOptions&, const ProgressCallback&, const StatusCallback&, const CancelToken&) {
            return result_with({{"vmaf", {0, 1}}});
        },
        [&](const VmafJob&, const std::vector<std::string>&, bool, const PerceptualHooks& hooks, const CancelToken&) {
            vship_first = watched.now().find("(done)") == std::string::npos;
            hooks.on_pass(1, 2, {"cvvdp"});
            hooks.on_progress(10, 200, 10.0);
            hooks.on_pass(2, 2, {"ssimulacra2"});  // the first failed
            hooks.on_progress(20, 200, 10.0);
            if (vship_first) {
                EXPECT_TRUE(watched.comes_to_say("VMAF v0.6.1 (waiting for SSIMULACRA2 to finish)")) << watched.now();
            }
            return output_with({{"ssimulacra2", {0, 1}}}, 2);
        },
        true, gpu_pass_capacity, CancelToken());  // both in one task
}

// The same with a task for each of Vship's metrics: after CVVDP's has failed, VMAF waits for SSIMULACRA2's alone.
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
        [&](const VmafJob&, const std::vector<std::string>& keys, bool, const PerceptualHooks&,
            const CancelToken&) -> PerceptualTaskOutput {
            if (keys == std::vector<std::string>{"cvvdp"}) {
                throw std::runtime_error("no memory left");
            }
            if (watched.now().find("VMAF v0.6.1 (done)") == std::string::npos) {  // VMAF's may have been first
                EXPECT_TRUE(watched.comes_to_say("VMAF v0.6.1 (waiting for SSIMULACRA2 to finish)")) << watched.now();
            }
            return output_with({{"ssimulacra2", {0, 1}}}, 2);
        },
        false, gpu_pass_capacity, CancelToken());
    EXPECT_NE(watched.now().find("CVVDP (failed)"), std::string::npos) << watched.now();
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
    ASSERT_GE(said.size(), 3u);
    EXPECT_NE(said[1].find("SSIMULACRA2 (starting on the CPU instead of the GPU)"), std::string::npos) << said[1];
    EXPECT_EQ(said[1].find("CVVDP (starting on"), std::string::npos) << said[1];
}

// SSIMULACRA2, then Butteraugli on the CPU, each in a pass of its own: the line says which is under way, the one before
// is done, and the second starts as the first did. Planned for the CPU (Vship found no GPU), they are never the GPU's.
TEST(RunStates, VshipsMetricsOnTheCpuAreSaidOneAfterTheOther) {
    for (const TaskKind kind : {TaskKind::perceptual, TaskKind::perceptual_cpu}) {  // in the GPU's queue, or the CPU's
        VmafJob job = vship_job({"ssimulacra2", "butteraugli"});
        job.tasks[0].kind = kind;
        job.tasks[0].heavy_cpu = true;
        Watched watched;
        std::string tooltip;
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
            tooltip = watched.tooltip();
            hooks.on_progress(110, 200, 5.0);
            return output_with({{"ssimulacra2", {0, 1}}, {"butteraugli", {0, 1}}}, 2);
        });
        const Lines said = watched.said();
        for (const std::string& line : said) {
            EXPECT_EQ(line.find("GPU metric"), std::string::npos) << line;
        }
        EXPECT_NE(tooltip.find("SSIMULACRA2 (done)"), std::string::npos) << tooltip;
        const auto starts = std::find(said.begin(), said.end(), "CPU metric 2 of 2: Butteraugli (starting)");
        ASSERT_NE(starts, said.end()) << testing::PrintToString(said);
        EXPECT_EQ(*std::next(starts), "CPU metric 2 of 2: Butteraugli 10.0% (5.0 fps, 0:00:18 remaining)");
    }
}

// A pass that ends without one of its metrics' scores: the next may still bring them, so the metric has not failed
// and is not counted as ended, until the task has.
TEST(RunStates, AMetricHasFailedOnceItsTaskHasEnded) {
    Watched watched;
    std::string tooltip;
    std::string line;
    run_vship(vship_job({"ssimulacra2", "butteraugli"}), watched, [&](const PerceptualHooks& hooks) {
        hooks.on_pass(1, 2, {"ssimulacra2"});
        hooks.on_progress(50, 200, 5.0);
        hooks.on_pass(2, 2, {"butteraugli"});  // SSIMULACRA2 gave no scores
        hooks.on_progress(150, 200, 5.0);
        tooltip = watched.tooltip();
        line = watched.now();
        return output_with({{"butteraugli", {0, 1}}}, 2);
    });
    EXPECT_EQ(tooltip.find("failed"), std::string::npos) << tooltip;
    EXPECT_EQ(line.find("GPU metric 2 of 2"), std::string::npos) << line;
    EXPECT_NE(watched.tooltip().find("SSIMULACRA2 (failed)"), std::string::npos) << watched.tooltip();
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
        hooks.on_progress(110, 200, 5.0);
        return output_with({{"ssimulacra2", {0, 1}}, {"butteraugli", {0, 1}}}, 2);
    });
    const Lines said = watched.said();
    const auto starts =
        std::find(said.begin(), said.end(), "GPU metric 2 of 2: Butteraugli (starting)");
    ASSERT_NE(starts, said.end()) << testing::PrintToString(said);
    EXPECT_EQ(*std::next(starts), "GPU metric 2 of 2: Butteraugli 10.0% (5.0 fps, 0:00:18 remaining)");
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
            EXPECT_NE(watched.now().find("Butteraugli 40.0% (5.0 fps"), std::string::npos) << watched.now();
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
        Lines said = watched.said();
        EXPECT_EQ(std::count(said.begin(), said.end(), "CPU metric: PSNR (finishing)"), 1) << promised;
        said.resize(said.size() - 2);  // finishing, then done
        for (const std::string& line : said) {
            EXPECT_EQ(line.find("finishing"), std::string::npos) << line;
            EXPECT_TRUE(promised < 100 || line.find("frames done") == std::string::npos) << line;
        }
    }
}

}  // namespace
}  // namespace vml
