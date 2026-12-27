// What a running video does, in terms of its passes (video_state.h), as its run's reports make it (state_writer.h).
// The scheduler tests check the same invariants via test::Reported.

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

// One CPU pass and two distinct GPU passes. Shared-pass retries run through the scheduler in run_states_test.cpp.
StateWriter video() {
    const PlannedPass cpu{Device::cpu, {{"vmaf", Device::cpu}, {"psnr", Device::cpu}}};
    const std::vector<PlannedPass> gpu{{Device::gpu, {{"ssimulacra2", Device::gpu}}},
                                       {Device::gpu, {{"butteraugli", Device::gpu}}}};
    return StateWriter({{cpu}, gpu});
}
constexpr std::size_t cpu_task = 0;
constexpr std::size_t vship = 1;

// The pass a metric stands in, once the state has held to its rules.
PassState pass_with(const StateWriter& video, const std::string& key) {
    EXPECT_EQ(broken_rule(video.state()), "");
    return test::pass_with(video.state(), key);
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
    run.counts(vship, {0, 200});
    EXPECT_EQ(pass_with(run, "ssimulacra2").phase, PassPhase::starting);
    EXPECT_EQ(pass_with(run, "ssimulacra2").length, 100);
    run.counts(vship, {40, 200});
    EXPECT_EQ(pass_with(run, "ssimulacra2").phase, PassPhase::playing);
    run.counts(vship, {100, 200});
    EXPECT_EQ(pass_with(run, "ssimulacra2").phase, PassPhase::finishing);
    run.made(vship, {"ssimulacra2"});
    EXPECT_EQ(pass_with(run, "ssimulacra2").phase, PassPhase::ended);
    EXPECT_EQ(pass_with(run, "ssimulacra2").metrics[0].phase, MetricPhase::done);

    run.begins_pass(vship, {"butteraugli"}, 1);  // its frames are its own, though the task counts on
    run.counts(vship, {110, 200});
    EXPECT_EQ(pass_with(run, "butteraugli").frames, 10);
    EXPECT_EQ(pass_with(run, "butteraugli").length, 100);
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
    run.counts(cpu_task, {50, 100});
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
    run.counts(cpu_task, {1, 100});
    EXPECT_EQ(pass_with(run, "vmaf").restart, Restart::none);
}

// A metric that failed beside another pass of the GPU waits for that one to end, then is made again alone.
TEST(VideoState, APassMadeAgainAloneWaitsForTheGpusOthers) {
    StateWriter run({{{Device::gpu, {{"vmaf", Device::gpu}}}}, {{Device::gpu, {{"cvvdp", Device::gpu}}}}});
    run.takes(0);
    run.takes(1);
    run.begins_pass(1, {"cvvdp"}, 1);
    run.counts(1, {50, 100});
    run.timed(1, 25.0);
    // CVVDP has two seconds left, but VMAF has not received a frame yet.
    const auto view = view_of(run.state());
    const auto& group = view.places.at(0).groups.at(0);
    EXPECT_EQ(group.names.size(), 2u);
    EXPECT_EQ(group.percent, 0.0);
    EXPECT_EQ(group.fps, 0.0);
    EXPECT_FALSE(group.seconds_left);
    run.says(1, gpu_retry_alone_status({"cvvdp"}, true));
    EXPECT_EQ(pass_with(run, "cvvdp").phase, PassPhase::queued);
    EXPECT_EQ(pass_with(run, "cvvdp").wait, PassWait{{pass_with(run, "vmaf").id}});
    EXPECT_EQ(pass_with(run, "cvvdp").attempt, 2);
    run.ends(0, [](const std::string&) { return MetricEnd{}; });
    EXPECT_EQ(pass_with(run, "cvvdp").wait, PassWait{});
    run.begins_pass(1, {"cvvdp"}, 1);
    run.counts(1, {10, 100});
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
    run.counts(vship, {30, 200});
    run.begins_pass(vship, {"butteraugli"}, 1);  // the first gave no scores: not known yet whether it has failed
    EXPECT_EQ(pass_with(run, "ssimulacra2").metrics[0].phase, MetricPhase::to_do);
    run.counts(vship, {60, 130});
    run.says(vship, over(Restart::gpu_error, both, both));
    run.goes_on_on_cpu(vship, both);
    run.begins_pass(vship, {"ssimulacra2"}, 2);
    run.counts(vship, {5, 200});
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
    run.counts(cpu_task, {100, 100});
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
    run.counts(cpu_task, {10, 100});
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
