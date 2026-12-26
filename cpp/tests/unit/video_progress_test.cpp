// How far a video is and how long it takes yet (video_progress.h), over whole runs played on a clock of the test's: the
// state's writer gets what real scorers report, four times a second.

#include <gtest/gtest.h>

#include <algorithm>
#include <cstddef>
#include <map>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "state_writer.h"
#include "video_progress.h"
#include "vml/video_state.h"

namespace vml {

using job_parts::MetricEnd;
using job_parts::PlannedPass;
using job_parts::StateWriter;
using job_parts::TaskWait;
using job_parts::VideoProgress;

namespace {

constexpr std::size_t cpu_task = 0;
constexpr std::size_t gpu_task = 1;
constexpr long long full_hd = 1920LL * 1080;

// PSNR on the CPU, then SSIMULACRA2 on the GPU, which waits for it.
class Played {
public:
    // `length`: what the files promise; `timed`: this PC's seconds a frame for each metric's pass.
    explicit Played(long long length, std::map<std::string, double> timed = {})
        : writer_({{{Device::cpu, {{"psnr", Device::cpu}}}}, {{Device::gpu, {{"ssimulacra2", Device::gpu}}}}}),
          progress_(
              [timed = std::move(timed)](const PassState& pass, long long) {
                  const auto found = timed.find(pass.metrics.front().key);
                  return found != timed.end() ? std::optional(found->second) : std::nullopt;
              },
              full_hd, length) {
        writer_.waits({std::nullopt, TaskWait{{cpu_task}}});
        look();
    }

    void takes(std::size_t task) {
        writer_.takes(task);
        look();
    }
    // The task's pass plays from `from` until `to` at `fps`, told as of `total` frames.
    void plays(std::size_t task, long long from, long long to, long long total, double fps) {
        constexpr double between_reports = 0.25;
        const double began = now_;
        for (long long frames = from; frames < to;) {
            now_ += between_reports;
            frames = std::min(to, from + static_cast<long long>((now_ - began) * fps));
            writer_.counts(task, {frames, frames > total ? 0 : std::max(frames, total)});
            look();
        }
    }
    void ends(std::size_t task) {
        writer_.ends(task, [](const std::string&) { return MetricEnd{}; });
        look();
    }
    void says(std::size_t task, const RunStatus& status) {
        writer_.says(task, status);
        look();
    }
    void waits_for_others(double seconds) {
        holds_the_gpu();
        now_ += seconds;
        writer_.waits({std::nullopt, std::nullopt});
        look();
    }
    // Another video's pass has the GPU from here on.
    void holds_the_gpu() {
        writer_.waits({std::nullopt, TaskWait{{}, true}});
        look();
    }
    void ends_video() {
        writer_.ends_video(VideoEnd::finished);
        look();
    }

    const VideoState& state() const { return state_; }
    double percent() const { return state_.percent.value_or(-1.0); }
    double seconds_left() const { return state_.seconds_left.value_or(-1.0); }

private:
    // What is shown now, with what holds at every moment of every run.
    void look() {
        const double before = percent();
        state_ = writer_.state();
        progress_.work_out(state_, now_);
        EXPECT_EQ(broken_rule(state_), "");
        EXPECT_GE(percent(), before) << "a percent that falls, at " << now_;
        EXPECT_LE(percent(), state_.end == VideoEnd::none ? 99.9 : 100.0);
    }

    StateWriter writer_;
    VideoProgress progress_;
    double now_ = 1000.0;
    VideoState state_;
};

// 100 s at 10 fps, then 50 s at 20 fps, both known from earlier runs: the percent is the share of the time, whichever
// pass plays, and the time left is true from the first moment. Nothing is said before the first frame's score.
TEST(VideoProgress, ThePercentIsTheShareOfTheTime) {
    Played run(1000, {{"psnr", 0.1}, {"ssimulacra2", 0.05}});
    run.takes(cpu_task);
    EXPECT_EQ(run.state().percent, std::nullopt);
    EXPECT_DOUBLE_EQ(run.seconds_left(), 150.0);
    run.plays(cpu_task, 0, 750, 1000, 10.0);
    EXPECT_NEAR(run.percent(), 50.0, 0.5);
    EXPECT_NEAR(run.seconds_left(), 75.0, 1.0);
    run.plays(cpu_task, 750, 1000, 1000, 10.0);
    run.ends(cpu_task);
    run.takes(gpu_task);
    run.plays(gpu_task, 0, 500, 1000, 20.0);
    EXPECT_NEAR(run.percent(), 83.3, 0.5);
    EXPECT_NEAR(run.seconds_left(), 25.0, 1.0);
    run.plays(gpu_task, 500, 1000, 1000, 20.0);
    EXPECT_DOUBLE_EQ(run.percent(), 99.9);
    run.ends(gpu_task);
    run.ends_video();
    EXPECT_DOUBLE_EQ(run.percent(), 100.0);
    EXPECT_EQ(run.state().seconds_left, std::nullopt);
}

// A heavy metric that waited for another video starts beside one that is well on its way (the old line fell to the least
// done of the two): the percent has counted it from the beginning, so that it does not move.
TEST(VideoProgress, AMetricThatJoinsDoesNotMoveThePercent) {
    Played run(1000, {{"psnr", 0.1}, {"ssimulacra2", 0.25}});
    run.holds_the_gpu();  // not PSNR
    run.takes(cpu_task);
    EXPECT_EQ(run.state().seconds_left, std::nullopt);  // how long the other video holds it is not known
    run.plays(cpu_task, 0, 500, 1000, 10.0);
    const double percent = run.percent();
    EXPECT_NEAR(percent, 100.0 * 50.0 / 300.0, 0.5);
    run.takes(gpu_task);
    EXPECT_DOUBLE_EQ(run.percent(), percent);
    EXPECT_NEAR(run.seconds_left(), 250.0, 0.5);
    run.plays(gpu_task, 0, 40, 1000, 4.0);
    EXPECT_NEAR(run.percent(), 100.0 * 60.0 / 300.0, 0.5);
    EXPECT_NEAR(run.seconds_left(), 240.0, 5.0);
}

// A first run: the second pass was never timed here, and takes a third of what a typical PC does, or three times as
// long. No time is said until that pass plays; the percent never falls (Played::look).
TEST(VideoProgress, AFirstRunSaysWhatItKnows) {
    for (const double fps : {375.0, 42.0}) {  // the table: 125 fps
        Played run(10000);
        run.takes(cpu_task);
        run.plays(cpu_task, 0, 10000, 10000, 200.0);
        EXPECT_EQ(run.state().seconds_left, std::nullopt);
        run.ends(cpu_task);
        run.takes(gpu_task);
        run.plays(gpu_task, 0, 5000, 10000, fps);
        EXPECT_NEAR(run.seconds_left(), 5000.0 / fps, 3.0);
        run.plays(gpu_task, 5000, 10000, 10000, fps);
        EXPECT_DOUBLE_EQ(run.percent(), 99.9);
    }
}

// A first run whose second pass takes ten times what a typical PC does: the percent is ahead as that pass begins, and
// goes on all the same, as much in each part of it as that part is of what was left.
TEST(VideoProgress, AGuessTooShortDoesNotStopThePercent) {
    Played run(10000);
    run.takes(cpu_task);
    run.plays(cpu_task, 0, 10000, 10000, 200.0);
    run.ends(cpu_task);
    run.takes(gpu_task);
    run.plays(gpu_task, 0, 2000, 10000, 12.5);
    for (long long frames = 2000; frames < 8000; frames += 2000) {
        const double left = 100.0 - run.percent();
        const double part = 2000.0 / static_cast<double>(10000 - frames);
        run.plays(gpu_task, frames, frames + 2000, 10000, 12.5);
        EXPECT_NEAR(100.0 - run.percent(), left * (1.0 - part), 0.5);
    }
    run.plays(gpu_task, 8000, 10000, 10000, 12.5);
    EXPECT_DOUBLE_EQ(run.percent(), 99.9);
}

// A first run on a PC far slower than the table: the percent waits for the pass's own speed, as it could not come back
// down from the table's.
TEST(VideoProgress, AFirstRunOnASlowPcDoesNotBeginTooHigh) {
    Played run(1000);
    run.takes(cpu_task);
    run.plays(cpu_task, 0, 5, 1000, 5.0);  // 1 s of 200
    EXPECT_DOUBLE_EQ(run.percent(), 0.0);
    run.plays(cpu_task, 5, 20, 1000, 5.0);
    EXPECT_GT(run.percent(), 0.0);
    EXPECT_LT(run.percent(), 2.0);
}

// The record is from when the PC was busy: once a pass has played a while twice as fast as its own says, the one after it
// is taken to be so too.
TEST(VideoProgress, ARecordOfABusyPcIsCorrectedByTheSpeedNow) {
    VideoProgress progress([](const PassState&, long long) { return std::optional(0.02); }, full_hd, 1000);
    VideoState state;
    for (const char* key : {"vmaf", "ssimulacra2"}) {
        state.passes.push_back({.id = static_cast<int>(state.passes.size()) + 1, .queue = Device::gpu});
        state.passes.back().metrics.push_back({.key = key, .place = Device::gpu});
    }
    state.passes[1].wait = PassWait{{1}};
    state.passes[0].phase = PassPhase::playing;
    progress.work_out(state, 0.0);
    EXPECT_DOUBLE_EQ(state.seconds_left.value_or(0.0), 40.0);
    for (const int seconds : {1, 2, 3, 4}) {
        state.passes[0].frames = 100 * seconds;  // 0.01 s a frame
        progress.work_out(state, seconds);
    }
    EXPECT_NEAR(state.seconds_left.value_or(0.0), 6.0 + 10.0, 0.01);
    // It stands still for 10 s just before its end: nothing that the other would do too
    state.passes[0].frames = 999;
    progress.work_out(state, 10.0);
    state.passes[0].frames = 1000;
    state.passes[0].phase = PassPhase::finishing;
    progress.work_out(state, 20.0);
    EXPECT_LT(state.seconds_left.value_or(99.0), 23.0);
}

TEST(VideoProgress, LateHistoryCalibratesCpuAndGpuIndependently) {
    bool available = false;
    VideoProgress progress([&](const PassState&, long long) {
        return available ? std::optional(0.02) : std::nullopt;
    }, full_hd, 1000);
    VideoState state;
    for (const auto device : {Device::cpu, Device::gpu}) {
        const int id = device == Device::cpu ? 1 : 3;
        state.passes.push_back({.id = id, .queue = device});
        state.passes.back().phase = PassPhase::playing;
        state.passes.push_back({.id = id + 1, .queue = device});
        state.passes.back().wait = PassWait{{id}};
    }
    for (int second = 0; second <= 4; ++second) {
        state.passes[0].frames = 100 * second;
        state.passes[2].frames = 25 * second;
        progress.work_out(state, second);
    }
    EXPECT_FALSE(state.seconds_left);
    available = true;
    progress.work_out(state, 4.0);
    // CPU has 600 + 1000 frames at 100 fps. GPU has 900 + 1000 at 25 fps.
    EXPECT_DOUBLE_EQ(state.seconds_left.value(), 76.0);
}

// A metric never timed here is taken to be as much faster than on a typical PC as those beside it were: on a PC twice as
// fast as the table's, VMAF's pass leaves SSIMULACRA2's its true share of the percent.
TEST(VideoProgress, AMetricNeverTimedHereCountsByHowFastThisPcIs) {
    const double vmaf = 0.0026 / 2;  // seconds a frame
    VideoProgress progress(
        [vmaf](const PassState& pass, long long) {
            return pass.metrics.front().key == "vmaf" ? std::optional(vmaf) : std::nullopt;
        },
        full_hd, 1000);
    VideoState state;
    for (const char* key : {"vmaf", "ssimulacra2"}) {
        state.passes.push_back({.id = static_cast<int>(state.passes.size()) + 1, .queue = Device::gpu});
        state.passes.back().metrics.push_back({.key = key, .place = Device::gpu});
    }
    state.passes[1].wait = PassWait{{1}};
    state.passes[0].phase = PassPhase::playing;
    progress.work_out(state, 0.0);
    state.passes[0].frames = 999;
    progress.work_out(state, 1.0);
    const double ssimulacra2 = 1000 * 0.008 / 2;
    EXPECT_NEAR(state.percent.value_or(0.0), 100.0 / (1.0 + ssimulacra2), 0.1);
    EXPECT_EQ(state.seconds_left, std::nullopt);
}

// The time left follows the pass's last ten seconds, and the speed shown is theirs.
TEST(VideoProgress, ThePaceIsThatOfTheLastSeconds) {
    Played run(10000, {{"ssimulacra2", 0.0001}});
    run.takes(cpu_task);
    run.plays(cpu_task, 0, 5000, 10000, 100.0);
    EXPECT_NEAR(run.state().passes[0].fps, 100.0, 1.0);
    run.plays(cpu_task, 5000, 5400, 10000, 20.0);  // 20 s
    EXPECT_NEAR(run.state().passes[0].fps, 20.0, 0.5);
    EXPECT_NEAR(run.seconds_left(), 4600 / 20.0, 5.0);
}

// A pass's decoders start while its first frames are out: what follows that long wait says how fast it is, not the wait.
TEST(VideoProgress, ASlowStartIsNoPace) {
    Played run(1000, {{"psnr", 0.01}, {"ssimulacra2", 0.001}});
    run.takes(cpu_task);
    run.plays(cpu_task, 0, 1, 1000, 4.0);
    run.plays(cpu_task, 1, 2, 1000, 0.1);  // 10 s
    EXPECT_LT(run.seconds_left(), 15.0);
    run.plays(cpu_task, 2, 300, 1000, 100.0);
    EXPECT_NEAR(run.seconds_left(), 8.0, 1.0);
}

// The GPU's programs are made after a pass's first frame: 6 s in a first run's Butteraugli, half a second in
// SSIMULACRA2's. The scorer's own fps has that wait in it, which made a pass of 10 s "0.34 fps, 0:23:10 remaining": none
// is shown until what follows tells one.
TEST(VideoProgress, TheWaitForTheGpusProgramsIsInNoFps) {
    for (const double wait : {6.0, 0.5}) {
        Played run(480);
        run.takes(cpu_task);
        run.plays(cpu_task, 0, 480, 480, 480.0);
        run.ends(cpu_task);
        run.takes(gpu_task);
        run.plays(gpu_task, 0, 1, 480, 4.0);
        run.plays(gpu_task, 1, 2, 480, 1.0 / wait);
        EXPECT_EQ(run.state().passes[1].fps, 0.0);
        run.plays(gpu_task, 2, 46, 480, 44.0);
        EXPECT_NEAR(run.state().passes[1].fps, 44.0, 0.5);
        run.plays(gpu_task, 46, 310, 480, 44.0);
        EXPECT_NEAR(run.state().passes[1].fps, 44.0, 0.5);
    }
}

// A slow metric on the CPU (4 s per frame) has no measured FPS until two post-startup
// samples span at least 0.5 s (frame 3), and then shows its measured pace.
TEST(VideoProgress, ASlowMetricOnTheCpuShowsMeasuredFps) {
    Played run(480);
    run.takes(cpu_task);
    run.plays(cpu_task, 0, 1, 480, 0.25);
    EXPECT_EQ(run.state().passes[0].fps, 0.0);
    run.plays(cpu_task, 1, 2, 480, 0.25);
    EXPECT_EQ(run.state().passes[0].fps, 0.0);
    run.plays(cpu_task, 2, 3, 480, 0.25);
    EXPECT_NEAR(run.state().passes[0].fps, 0.25, 0.01);
    run.plays(cpu_task, 3, 4, 480, 0.25);
    EXPECT_NEAR(run.state().passes[0].fps, 0.25, 0.01);
}

// The GPU fails at 90 %, and the pass begins again: the percent keeps what it had and goes on from there, more slowly, the
// time left grows at once.
TEST(VideoProgress, AStartOverKeepsThePercent) {
    Played run(1000, {{"ssimulacra2", 0.001}});
    run.takes(cpu_task);
    run.plays(cpu_task, 0, 900, 1000, 10.0);
    const double before = run.percent();
    EXPECT_NEAR(before, 90.0, 1.0);
    run.says(cpu_task, {.text = "TEXT", .restart = Restart::error});
    EXPECT_DOUBLE_EQ(run.percent(), before);
    EXPECT_NEAR(run.seconds_left(), 101.0, 1.0);  // at the pace it had
    run.plays(cpu_task, 0, 100, 1000, 10.0);
    EXPECT_NEAR(run.percent(), before + (100.0 - before) / 10.0, 0.2);
    EXPECT_NEAR(run.seconds_left(), 91.0, 1.0);
}

// Time in which nothing of the video runs, as another's pass has the GPU, is no work of its own.
TEST(VideoProgress, WaitingForOthersIsNoProgress) {
    Played run(1000, {{"psnr", 0.1}, {"ssimulacra2", 0.1}});
    run.takes(cpu_task);
    run.plays(cpu_task, 0, 1000, 1000, 10.0);
    run.ends(cpu_task);
    const double before = run.percent();
    EXPECT_NEAR(before, 50.0, 0.5);
    run.holds_the_gpu();
    EXPECT_EQ(run.state().seconds_left, std::nullopt);  // not one that stands still
    run.waits_for_others(1000.0);
    EXPECT_DOUBLE_EQ(run.percent(), before);
    EXPECT_NEAR(run.seconds_left(), 100.0, 0.5);
}

// Files that promise no length: the first pass to end has counted the frames, and from there the video has a percent.
TEST(VideoProgress, TheFirstPassCountsAVideoOfUnknownLength) {
    Played run(0);
    run.takes(cpu_task);
    run.plays(cpu_task, 0, 1000, 0, 10.0);
    EXPECT_EQ(run.state().percent, std::nullopt);
    EXPECT_EQ(run.state().seconds_left, std::nullopt);
    run.plays(cpu_task, 999, 1000, 1000, 10.0);  // the scorer says that the last is in
    run.ends(cpu_task);
    EXPECT_GT(run.percent(), 0.0);
}

// More frames than the files promise: no time is said, as nobody knows how many more, and the percent stands.
TEST(VideoProgress, PastItsLengthNoTimeIsSaid) {
    Played run(1000);
    run.takes(cpu_task);
    run.plays(cpu_task, 0, 1001, 1000, 10.0);
    const double before = run.percent();
    run.plays(cpu_task, 1001, 1100, 1000, 10.0);
    EXPECT_TRUE(run.state().passes[0].past_length);
    EXPECT_DOUBLE_EQ(run.percent(), before);
    EXPECT_EQ(run.state().seconds_left, std::nullopt);
}

}  // namespace
}  // namespace vml
