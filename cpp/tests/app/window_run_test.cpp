// The window run's bookkeeping (window_run.h): its clock with pauses, how far
// it has got, and how its end is said. Times are given, not read.
#include <gtest/gtest.h>

#include <memory>
#include <vector>

#include "window_run.h"

namespace vml::app {
namespace {

std::vector<std::shared_ptr<RowData>> rows(int count) {
    std::vector<std::shared_ptr<RowData>> made;
    for (int row = 0; row < count; ++row) {
        made.push_back(std::make_shared<RowData>());
    }
    return made;
}

VideoState at(double percent) {
    VideoState state;
    state.percent = percent;
    return state;
}

TEST(WindowRun, ElapsedLeavesOutPausesAndTheRecordCountsAnOpenOne) {
    WindowRun run;
    EXPECT_FALSE(run.elapsed(5.0));
    run.start(rows(1), {}, 0, 10.0, "start");
    run.pause(12.0);
    EXPECT_DOUBLE_EQ(*run.elapsed(14.0), 2.0);  // a pause under way counts too
    run.resume(15.0);
    EXPECT_DOUBLE_EQ(*run.elapsed(20.0), 7.0);
    run.pause(21.0);
    run.complete_record(25.0, "end", MachineFacts{});
    EXPECT_EQ(run.record()->started_utc, "start");
    EXPECT_EQ(run.record()->finished_utc, "end");
    EXPECT_DOUBLE_EQ(run.record()->wall_seconds.value_or(0), 15.0);
    EXPECT_DOUBLE_EQ(run.record()->paused_seconds.value_or(0), 7.0);  // 3 s, then the 4 s still open
}

TEST(WindowRun, ActiveJobsStayInStartOrderAndLeaveOnce) {
    WindowRun run;
    run.start(rows(4), {}, 0, 0.0, {});
    for (const int job : {2, 0, 1}) EXPECT_TRUE(run.job_started(job));
    run.set_state(0, at(30), 1.0);
    EXPECT_FALSE(run.job_started(0));  // a retry must not add another line
    EXPECT_EQ(run.progress().running, (std::vector<int>{2, 0, 1}));
    run.mark_finished(0);
    EXPECT_FALSE(run.job_started(0));
    EXPECT_FALSE(run.set_state(0, at(40), 2.0));
    run.mark_finished(0, true);  // a late cancellation cannot recount a finished video
    EXPECT_EQ(run.progress().running, (std::vector<int>{2, 1}));
    EXPECT_EQ(run.counts().in_progress, 2);
    EXPECT_DOUBLE_EQ(run.counts().fraction, 0.25);
    run.request_cancel();
    run.note_cancelled();
    run.mark_finished(1);  // the other worker still had a finished result to report
    run.complete_record(3.0, "end", {});
    EXPECT_TRUE(run.progress().running.empty());
    EXPECT_EQ(run.counts().finished, 2);
    EXPECT_EQ(run.summary(0), "4 videos: 2 done, 1 canceled, 1 not started");
}

TEST(WindowRun, CountsAVideoInProgressByItsPercent) {
    WindowRun run;
    run.start(rows(2), {}, 0, 0.0, {});
    run.job_started(0);
    run.set_state(0, at(75.0), 0.0);
    run.job_started(1);
    run.job_failed();  // counted before it is marked over, as the window does
    run.mark_finished(1);
    const RunCounts counts = run.counts();
    EXPECT_EQ(counts.total, 2);
    EXPECT_EQ(counts.finished, 1);
    EXPECT_EQ(counts.failed, 1);
    EXPECT_EQ(counts.in_progress, 1);
    EXPECT_DOUBLE_EQ(counts.fraction, (1.0 + 0.75) / 2.0);
    EXPECT_EQ(run.summary(1), "2 videos: 1 done (1 failed), 1 in progress");
}

// Cancelled with video 2 under way: 1 done, 1 canceled, 1 not started, not
// "1 done, 2 queued" (the window asks with none running once it has ended).
TEST(WindowRun, ACancelledRunSaysWhatItCancelled) {
    WindowRun run;
    run.start(rows(3), {}, 0, 0.0, {});
    EXPECT_EQ(run.summary(0), "3 videos starting");
    run.job_started(0);
    run.mark_finished(0);
    run.job_started(1);
    EXPECT_EQ(run.summary(1), "3 videos: 1 done, 1 in progress, 1 waiting");
    run.note_cancelled();
    EXPECT_EQ(run.summary(0), "3 videos: 1 done, 1 canceled, 1 not started");
}

// Cancel clicked with video 1 at 70 % and video 2 half done: the progress stays where it was as they stop. Video 1's result
// then comes, its facts saying PSNR was cancelled: cut short, it is canceled,
// not done, and counted once, before the run's end says it was cancelled and
// after.
TEST(WindowRun, AVideoCutShortByCancelIsCanceledNotDone) {
    WindowRun run;
    run.start(rows(2), {}, 0, 0.0, {});
    run.job_started(0);
    run.set_state(0, at(70.0), 0.0);
    run.job_started(1);
    run.set_state(1, at(50.0), 0.0);
    run.request_cancel();
    EXPECT_TRUE(run.cancel_requested());
    run.set_state(1, at(90.0), 1.0);  // still stopping
    EXPECT_DOUBLE_EQ(run.counts().fraction, (0.7 + 0.5) / 2.0);

    auto facts = std::make_shared<RunFacts>();
    facts->metrics = {{"psnr", {metric_cancelled, ""}}, {"vmaf", {metric_calculated, ""}}};
    run.set_facts(0, facts);
    EXPECT_TRUE(run.was_cancelled(0));
    EXPECT_FALSE(run.was_cancelled(1));  // no facts yet
    run.mark_finished(0, true);
    EXPECT_TRUE(run.over(0));
    const RunCounts counts = run.counts();
    EXPECT_EQ(counts.finished, 0);
    EXPECT_EQ(counts.in_progress, 1);
    EXPECT_DOUBLE_EQ(counts.fraction, (0.7 + 0.5) / 2.0);
    EXPECT_EQ(run.summary(1), "2 videos: 1 in progress, 1 canceled");
    run.note_cancelled();
    EXPECT_EQ(run.summary(0), "2 videos: 2 canceled");

    run.complete_record(5.0, "end", {});
    EXPECT_EQ(run.end_message(0, 8.0), "Canceled after 0:00:05. The finished scores were kept.");

    run.start(rows(1), {}, 0, 0.0, {});
    EXPECT_FALSE(run.cancel_requested());
    run.job_started(0);
    run.request_cancel();
    auto none = std::make_shared<RunFacts>();
    none->metrics = {{"psnr", {metric_cancelled, ""}}};
    run.set_facts(0, none);
    run.mark_finished(0, true);
    run.note_cancelled();
    EXPECT_EQ(run.end_message(0, 5.0), "Canceled after 0:00:05. No scores were finished.");
}

TEST(WindowRun, SaysHowTheRunEnded) {
    WindowRun run;
    run.start(rows(3), {}, 0, 0.0, {});
    EXPECT_EQ(run.end_message(0, 5.0), "Finished in 0:00:05.");
    run.job_started(0);
    run.job_failed();
    run.mark_finished(0);
    run.job_started(1);
    run.job_partly_failed();
    run.mark_finished(1);
    EXPECT_EQ(run.end_message(1, 5.0),
              "Finished in 0:00:05. 1 video failed, some metrics failed for 1 video, 1 video needed a backup method "
              "(hover over their names for details).");
    // The partly failed video is the only one with scores.
    run.note_cancelled();
    EXPECT_EQ(run.end_message(0, 5.0), "Canceled after 0:00:05. The finished scores were kept.");
    run.start(rows(1), {}, 0, 0.0, {});  // a new run starts its counts afresh
    EXPECT_EQ(run.end_message(0, 1.0), "Finished in 0:00:01.");
}

TEST(WindowRun, AllFailuresNameOnlyTheVideosThatWereRecalculated) {
    for (int count : {1, 2}) {
        SCOPED_TRACE(count);
        WindowRun run;
        run.start(rows(count), {}, 3, 0.0, {});
        for (int i = 0; i < count; ++i) {
            run.job_started(i);
            run.job_failed();
            run.mark_finished(i);
        }
        const auto expected =
            count == 1 ? "No scores: video failed (hover over its name for details). 1 video "
                       : "No scores: all videos failed (hover over their names for details). 2 videos ";
        EXPECT_EQ(run.end_details(0, 5.0), QString::fromLatin1(expected) + "(3 already scored, not recalculated).");
    }
    WindowRun single;
    single.start(rows(1), {}, 0, 0.0, {});
    EXPECT_EQ(single.summary(0), "1 video starting");
    single.job_started(0);
    single.mark_finished(0);
    EXPECT_EQ(single.end_details(0, 5.0), "Finished in 0:00:05.");
}

TEST(WindowRun, PauseBeforeFirstProgressKeepsTheFiguresUnknownUntilResume) {
    WindowRun run;
    run.start(rows(2), {}, 0, 0.0, {});
    run.job_started(0);
    run.pause(1.0);
    for (const double percent : {10.0, 40.0}) {
        run.set_state(0, at(percent), 2.0);
        const auto view = run.view(0, 3.0);
        ASSERT_TRUE(view);
        EXPECT_EQ(view->happens, VideoStatus::is_paused);
        EXPECT_FALSE(view->percent);
        EXPECT_FALSE(view->frames_done);
        EXPECT_DOUBLE_EQ(run.counts().fraction, 0.0);
    }
    run.resume(4.0);
    ASSERT_TRUE(run.view(0, 4.0));
    EXPECT_EQ(run.view(0, 4.0)->percent, 40.0);
    EXPECT_DOUBLE_EQ(run.counts().fraction, 0.2);

    run.job_started(1);
    run.pause(5.0);
    run.mark_finished(0);  // scores delivered while paused still count as finished
    EXPECT_FALSE(run.view(0, 5.0));
    run.set_state(1, at(50), 6.0);
    run.request_cancel();
    ASSERT_TRUE(run.view(1, 6.0));
    EXPECT_EQ(run.view(1, 6.0)->happens, VideoStatus::is_canceled);
    EXPECT_FALSE(run.view(1, 6.0)->percent);
    EXPECT_DOUBLE_EQ(run.counts().fraction, 0.5);
}

// Paused, a video stands where it was at the click, though its scorers go through some frames yet; and its time left does
// not go on.
TEST(WindowRun, APausedVideoStandsStill) {
    WindowRun run;
    run.start(rows(1), {}, 0, 0.0, {});
    run.job_started(0);
    VideoState state = at(40.0);
    state.seconds_left = 60.0;
    state.passes.push_back({.id = 1, .phase = PassPhase::playing, .metrics = {{.key = "psnr"}}, .frames = 40});
    run.set_state(0, state, 10.0);
    EXPECT_DOUBLE_EQ(run.view(0, 15.0)->seconds_left.value_or(0.0), 55.0);
    run.pause(15.0);
    state.percent = 42.0;
    state.seconds_left = 50.0;
    run.set_state(0, state, 16.0);
    EXPECT_EQ(run.view(0, 20.0)->happens, VideoStatus::is_paused);
    EXPECT_DOUBLE_EQ(run.view(0, 20.0)->percent.value_or(0.0), 40.0);
    EXPECT_DOUBLE_EQ(run.counts().fraction, 0.4);
    run.resume(25.0);
    EXPECT_DOUBLE_EQ(run.view(0, 27.0)->percent.value_or(0.0), 42.0);
    EXPECT_DOUBLE_EQ(run.view(0, 27.0)->seconds_left.value_or(0.0), 48.0);
}

}  // namespace
}  // namespace vml::app
