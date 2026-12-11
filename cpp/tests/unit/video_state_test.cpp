// What a running video does, in terms of its passes (video_state.h), as its run's reports make it (state_writer.h).
// Every other test of a run holds its states to the rules too (run_fixtures.h's hold_to_the_rules).

#include <gtest/gtest.h>

#include <cstddef>
#include <optional>
#include <string>
#include <vector>

#include "run_fixtures.h"
#include "state_writer.h"
#include "vml/video_state.h"

namespace vml {

using job_parts::MetricEnd;
using job_parts::PlannedPass;
using job_parts::StateWriter;
using job_parts::TaskWait;

namespace {

using Keys = std::vector<std::string>;

// A video of two tasks: VMAF and PSNR on the CPU, and Vship's metrics on the GPU, a pass each or all in one.
StateWriter video(bool vship_together = false) {
    const PlannedPass cpu{Device::cpu, {{"vmaf", Device::cpu}, {"psnr", Device::cpu}}};
    const PlannedPass together{Device::gpu, {{"ssimulacra2", Device::gpu}, {"butteraugli", Device::gpu}}};
    const std::vector<PlannedPass> apart{{Device::gpu, {{"ssimulacra2", Device::gpu}}},
                                         {Device::gpu, {{"butteraugli", Device::gpu}}}};
    return StateWriter({{cpu}, vship_together ? std::vector{together} : apart});
}
constexpr std::size_t cpu_task = 0;
constexpr std::size_t vship = 1;

// The pass a metric stands in, once the state has held to its rules.
PassState pass_with(const StateWriter& video, const std::string& key) {
    EXPECT_EQ(broken_rule(video.state()), "");
    for (const PassState& pass : video.state().passes) {
        for (const MetricState& metric : pass.metrics) {
            if (metric.key == key) {
                return pass;
            }
        }
    }
    ADD_FAILURE() << key << " stands in no pass";
    return {};
}

Keys keys_of(const PassState& pass) {
    Keys keys;
    for (const MetricState& metric : pass.metrics) {
        keys.push_back(metric.key);
    }
    return keys;
}

RunStatus over(Restart why, const Keys& about = {}, const Keys& to_cpu = {}) {
    return {.text = "TEXT", .restart = why, .restarting = about, .to_cpu = to_cpu};
}

// A pass waits for what its lane waits for, the next one of its task for that one. Taken, it starts, looks for black
// bars, plays, and has its last frame in.
TEST(VideoState, APassGoesFromItsQueueToItsLastFrame) {
    StateWriter run = video();
    run.waits({std::nullopt, TaskWait{{cpu_task}, true}});
    const int cpu = pass_with(run, "vmaf").id;
    const int first = pass_with(run, "ssimulacra2").id;
    EXPECT_EQ(pass_with(run, "vmaf").wait, PassWait{});
    EXPECT_EQ(pass_with(run, "ssimulacra2").wait, (PassWait{{cpu}, true}));
    EXPECT_EQ(pass_with(run, "butteraugli").wait, PassWait{{first}});

    run.waits({std::nullopt, std::nullopt});
    run.takes(vship);
    run.begins_pass(vship, {"ssimulacra2"}, 2);
    EXPECT_EQ(pass_with(run, "ssimulacra2").phase, PassPhase::starting);
    RunStatus bars{.text = "TEXT", .activity = Activity::black_bars};
    bars.progress = StepProgress{8, 20, 4.0};
    run.says(vship, bars);
    EXPECT_EQ(pass_with(run, "ssimulacra2").phase, PassPhase::black_bars);
    EXPECT_EQ(pass_with(run, "ssimulacra2").check, bars.progress);
    run.says(vship, {"TEXT"});
    run.counts(vship, {0, 200, 0.0});
    EXPECT_EQ(pass_with(run, "ssimulacra2").phase, PassPhase::starting);
    EXPECT_EQ(pass_with(run, "ssimulacra2").length, 100);
    run.counts(vship, {40, 200, 5.0});
    EXPECT_EQ(pass_with(run, "ssimulacra2").phase, PassPhase::playing);
    run.counts(vship, {100, 200, 5.0});
    EXPECT_EQ(pass_with(run, "ssimulacra2").phase, PassPhase::finishing);
    run.made(vship, {"ssimulacra2"});
    EXPECT_EQ(pass_with(run, "ssimulacra2").phase, PassPhase::ended);
    EXPECT_EQ(pass_with(run, "ssimulacra2").metrics[0].phase, MetricPhase::done);

    run.begins_pass(vship, {"butteraugli"}, 1);  // its frames are its own, though the task counts on
    run.counts(vship, {110, 200, 5.0});
    EXPECT_EQ(pass_with(run, "butteraugli").frames, 10);
    EXPECT_EQ(pass_with(run, "butteraugli").length, 100);
}

// The videos' files promise 100 frames: the hundredth may not be the last, the next says that they were wrong, and the
// scorer says the last.
TEST(VideoState, ALengthTooShortIsPassed) {
    StateWriter run = video();
    run.takes(cpu_task);
    const auto after = [&run](long long done, long long total) {
        run.counts(cpu_task, {done, total, 5.0});
        return pass_with(run, "vmaf");
    };
    EXPECT_EQ(after(99, 100).length, 100);
    EXPECT_EQ(after(100, 101).length, 100);
    EXPECT_EQ(after(100, 101).phase, PassPhase::playing);
    EXPECT_FALSE(after(100, 101).past_length);
    EXPECT_TRUE(after(101, 0).past_length);
    EXPECT_EQ(after(102, 102).phase, PassPhase::finishing);
    EXPECT_EQ(after(102, 102).length, 102);
}

// All that a pass has left starts over: the same pass, its next attempt, with the reason until its first frame. Said
// again before that, or before any frame at all, it is still that attempt.
TEST(VideoState, APassStartsOverAsItsNextAttempt) {
    StateWriter run = video();
    run.takes(cpu_task);
    const int id = pass_with(run, "vmaf").id;
    run.says(cpu_task, over(Restart::no_gpu, {"vmaf"}, {"vmaf"}));  // as it begins
    EXPECT_EQ(pass_with(run, "vmaf").attempt, 1);
    EXPECT_EQ(pass_with(run, "vmaf").restarting, Keys{"vmaf"});
    run.counts(cpu_task, {50, 100, 5.0});
    EXPECT_EQ(pass_with(run, "vmaf").restart, Restart::none);
    run.says(cpu_task, over(Restart::other_decoder));
    run.says(cpu_task, over(Restart::decoding));
    const PassState again = pass_with(run, "vmaf");
    EXPECT_EQ(again.id, id);
    EXPECT_EQ(again.attempt, 2);
    EXPECT_EQ(again.frames, 0);
    EXPECT_EQ(again.restart, Restart::decoding);
    EXPECT_EQ(again.restarting, (Keys{"vmaf", "psnr"}));
    EXPECT_EQ(again.length, 100);  // the files' promise stands
    run.counts(cpu_task, {1, 100, 0.0});
    EXPECT_EQ(pass_with(run, "vmaf").restart, Restart::none);
}

// A count that falls with no word of why is a start over too, of the same attempt.
TEST(VideoState, ACountThatFallsIsAStartOver) {
    StateWriter run = video();
    run.takes(cpu_task);
    run.counts(cpu_task, {60, 100, 5.0});
    run.counts(cpu_task, {1, 100, 5.0});
    EXPECT_EQ(pass_with(run, "vmaf").restart, Restart::error);
    EXPECT_EQ(pass_with(run, "vmaf").attempt, 1);
    run.counts(cpu_task, {2, 100, 5.0});
    EXPECT_EQ(pass_with(run, "vmaf").frames, 2);
}

// A part of a pass starts over beside the rest: its metric leaves for a pass of its own, and the others keep their
// frames, whose scorer reports the part behind until that has caught up.
TEST(VideoState, APartThatStartsOverLeavesItsPass) {
    StateWriter run = video();
    run.takes(cpu_task);
    run.counts(cpu_task, {60, 100, 5.0});
    run.says(cpu_task, over(Restart::read_problem, {"psnr"}));
    EXPECT_EQ(keys_of(pass_with(run, "psnr")), Keys{"psnr"});
    EXPECT_EQ(pass_with(run, "psnr").restart, Restart::read_problem);
    EXPECT_EQ(pass_with(run, "vmaf").restart, Restart::none);
    run.counts(cpu_task, {10, 100, 5.0});
    EXPECT_EQ(pass_with(run, "psnr").frames, 10);
    EXPECT_EQ(pass_with(run, "vmaf").frames, 60);
    run.counts(cpu_task, {70, 100, 5.0});
    EXPECT_EQ(pass_with(run, "psnr").frames, 70);
    EXPECT_EQ(pass_with(run, "vmaf").frames, 70);
}

// The GPU fails a pass of two metrics, which are made again one after the other: the first in a new pass, the second
// in what is left of the old one, each with the reason until it counts.
TEST(VideoState, ASharedPassIsMadeAgainInTwo) {
    StateWriter run = video(true);
    run.takes(vship);
    run.begins_pass(vship, {"ssimulacra2", "butteraugli"}, 1);
    run.counts(vship, {100, 250, 5.0});
    run.says(vship, over(Restart::gpu_error, {"ssimulacra2", "butteraugli"}));
    run.begins_pass(vship, {"ssimulacra2"}, 2);
    run.counts(vship, {110, 600, 5.0});
    EXPECT_EQ(pass_with(run, "ssimulacra2").frames, 10);
    EXPECT_EQ(pass_with(run, "ssimulacra2").length, 250);
    EXPECT_EQ(pass_with(run, "butteraugli").phase, PassPhase::queued);
    EXPECT_EQ(pass_with(run, "butteraugli").wait, PassWait{{pass_with(run, "ssimulacra2").id}});
    EXPECT_EQ(pass_with(run, "butteraugli").restart, Restart::gpu_error);
    run.made(vship, {"ssimulacra2"});
    run.begins_pass(vship, {"butteraugli"}, 1);
    EXPECT_EQ(pass_with(run, "butteraugli").phase, PassPhase::starting);
    EXPECT_EQ(pass_with(run, "butteraugli").restart, Restart::gpu_error);
}

// A metric that failed beside another pass of the GPU waits for that one to end, then is made again alone.
TEST(VideoState, APassMadeAgainAloneWaitsForTheGpusOthers) {
    StateWriter run({{{Device::gpu, {{"vmaf", Device::gpu}}}}, {{Device::gpu, {{"cvvdp", Device::gpu}}}}});
    run.takes(0);
    run.takes(1);
    run.begins_pass(1, {"cvvdp"}, 1);
    run.counts(1, {50, 100, 5.0});
    run.says(1, gpu_retry_alone_status({"cvvdp"}, true));
    EXPECT_EQ(pass_with(run, "cvvdp").phase, PassPhase::queued);
    EXPECT_EQ(pass_with(run, "cvvdp").wait, PassWait{{pass_with(run, "vmaf").id}});
    EXPECT_EQ(pass_with(run, "cvvdp").attempt, 2);
    run.ends(0, [](const std::string&) { return MetricEnd{}; });
    EXPECT_EQ(pass_with(run, "cvvdp").wait, PassWait{});
    run.begins_pass(1, {"cvvdp"}, 1);
    run.counts(1, {10, 100, 5.0});
    EXPECT_EQ(pass_with(run, "cvvdp").attempt, 2);
    EXPECT_EQ(pass_with(run, "cvvdp").frames, 10);
}

// The GPU fails both of Vship's metrics: each goes on on the CPU as its own pass's next attempt, one after the other,
// its frames counted from 0. What fails there has failed, with its reason; what the first made stays.
TEST(VideoState, MetricsGoOnOnTheCpu) {
    StateWriter run = video();
    const Keys both{"ssimulacra2", "butteraugli"};
    run.takes(vship);
    run.begins_pass(vship, {"ssimulacra2"}, 2);
    run.counts(vship, {30, 200, 5.0});
    run.begins_pass(vship, {"butteraugli"}, 1);  // the first gave no scores: not known yet whether it has failed
    EXPECT_EQ(pass_with(run, "ssimulacra2").metrics[0].phase, MetricPhase::to_do);
    run.counts(vship, {60, 130, 5.0});
    run.says(vship, over(Restart::gpu_error, both, both));
    run.goes_on_on_cpu(vship, both);
    run.begins_pass(vship, {"ssimulacra2"}, 2);
    run.counts(vship, {5, 200, 1.0});
    const PassState first = pass_with(run, "ssimulacra2");
    EXPECT_EQ(first.attempt, 2);
    EXPECT_EQ(first.frames, 5);
    EXPECT_EQ(first.metrics[0].place, Device::cpu);
    EXPECT_EQ(first.queue, Device::gpu);
    EXPECT_EQ(pass_with(run, "butteraugli").attempt, 2);
    EXPECT_EQ(pass_with(run, "butteraugli").to_cpu, Keys{"butteraugli"});
    run.made(vship, {"ssimulacra2"});
    run.begins_pass(vship, {"butteraugli"}, 1);
    run.ends(vship, [](const std::string& key) {
        return key == "ssimulacra2" ? MetricEnd{} : MetricEnd{MetricPhase::failed, "no memory"};
    });
    EXPECT_EQ(pass_with(run, "ssimulacra2").metrics[0].phase, MetricPhase::done);
    EXPECT_EQ(pass_with(run, "butteraugli").metrics[0].failure, "no memory");
}

// A finished task whose pictures were found wrong is calculated again, as planned: its passes' next attempts, also of
// what they had made.
TEST(VideoState, AFinishedTaskIsCalculatedAgain) {
    StateWriter run = video();
    run.takes(cpu_task);
    run.counts(cpu_task, {100, 100, 5.0});
    run.ends(cpu_task, [](const std::string&) { return MetricEnd{}; });
    run.starts_afresh(cpu_task, Restart::other_decoder, true);
    const PassState again = pass_with(run, "vmaf");
    EXPECT_EQ(again.attempt, 2);
    EXPECT_EQ(again.phase, PassPhase::queued);
    EXPECT_EQ(again.restart, Restart::other_decoder);
    EXPECT_EQ(again.left(), (Keys{"vmaf", "psnr"}));
}

// broken_rule finds what it is there to find.
TEST(VideoState, ABrokenRuleIsNamed) {
    StateWriter run = video();
    run.takes(cpu_task);
    run.counts(cpu_task, {10, 100, 5.0});
    const VideoState right = run.state();
    EXPECT_EQ(broken_rule(right), "");
    const auto broken = [&right](const auto& change) {
        VideoState wrong = right;
        change(wrong);
        return broken_rule(wrong);
    };
    EXPECT_NE(broken([](VideoState& state) { state.passes[1].metrics.push_back(state.passes[0].metrics[0]); }), "");
    EXPECT_NE(broken([](VideoState& state) { state.passes[0].phase = PassPhase::ended; }), "");
    EXPECT_NE(broken([](VideoState& state) { state.passes[0].frames = 0; }), "");
    EXPECT_NE(broken([](VideoState& state) { state.passes[0].restart = Restart::error; }), "");
    EXPECT_NE(broken([](VideoState& state) { state.passes[1].wait.reset(); }), "");
    EXPECT_NE(broken([](VideoState& state) { state.passes[1].wait->passes = {99}; }), "");
    EXPECT_NE(broken([](VideoState& state) { state.end = VideoEnd::finished; }), "");
}

}  // namespace
}  // namespace vml
