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

TaskSnapshot task(TaskStatus state, long long current, long long total) {
    TaskSnapshot snapshot;
    snapshot.state = state;
    snapshot.current = current;
    snapshot.total = total;
    snapshot.expected = total;
    return snapshot;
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

TEST(WindowRun, CountsAVideoInProgressByItsTasks) {
    WindowRun run;
    run.start(rows(2), {}, 0, 0.0, {});
    run.job_started(0);
    run.set_tasks(0, {task(TaskStatus::done, 0, 0), task(TaskStatus::running, 50, 100)});
    run.job_started(1);
    run.job_failed();  // counted before it is marked over, as the window does
    run.mark_over(1);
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
    run.job_started(0);
    run.mark_over(0);
    run.job_started(1);
    EXPECT_EQ(run.summary(1), "3 videos: 1 done, 1 in progress, 1 queued");
    run.note_cancelled();
    EXPECT_EQ(run.summary(0), "3 videos: 1 done, 1 canceled, 1 not started");
}

// Cancel clicked with video 1's VMAF done and its PSNR 40 % in, and video 2
// half done: the progress stays where it was as they stop. Video 1's result
// then comes, its facts saying PSNR was cancelled: cut short, it is canceled,
// not done, and counted once, before the run's end says it was cancelled and
// after.
TEST(WindowRun, AVideoCutShortByCancelIsCanceledNotDone) {
    WindowRun run;
    run.start(rows(2), {}, 0, 0.0, {});
    run.job_started(0);
    run.set_tasks(0, {task(TaskStatus::done, 0, 0), task(TaskStatus::running, 40, 100)});
    run.job_started(1);
    run.set_tasks(1, {task(TaskStatus::running, 50, 100)});
    run.request_cancel();
    EXPECT_TRUE(run.cancel_requested());
    run.set_tasks(1, {task(TaskStatus::cancelled, 90, 100)});  // still stopping
    EXPECT_DOUBLE_EQ(run.counts().fraction, (0.7 + 0.5) / 2.0);

    auto facts = std::make_shared<RunFacts>();
    facts->metrics = {{"psnr", {metric_cancelled, ""}}, {"vmaf", {metric_calculated, ""}}};
    run.set_facts(0, facts);
    EXPECT_TRUE(run.cut_by_cancel(0));
    EXPECT_FALSE(run.cut_by_cancel(1));  // no facts yet
    run.mark_over(0, true);
    EXPECT_TRUE(run.over(0));
    const RunCounts counts = run.counts();
    EXPECT_EQ(counts.finished, 0);
    EXPECT_EQ(counts.in_progress, 1);
    EXPECT_DOUBLE_EQ(counts.fraction, (0.7 + 0.5) / 2.0);
    EXPECT_EQ(run.summary(1), "2 videos: 1 in progress, 1 canceled");
    run.note_cancelled();
    EXPECT_EQ(run.summary(0), "2 videos: 2 canceled");

    run.start(rows(1), {}, 0, 0.0, {});  // a new run: no cancel asked
    EXPECT_FALSE(run.cancel_requested());
}

TEST(WindowRun, SaysHowTheRunEnded) {
    WindowRun run;
    run.start(rows(3), {}, 0, 0.0, {});
    EXPECT_EQ(run.end_message(0, 5.0), "Done in 0:00:05.");
    run.job_failed();
    run.job_partly_failed();
    EXPECT_EQ(run.end_message(1, 5.0),
              "Finished in 0:00:05: 1 video failed, 1 with some metrics failed, 1 with a fallback (hover over "
              "their names for why).");
    run.note_cancelled();
    EXPECT_EQ(run.end_message(0, 5.0), "Canceled after 0:00:05.");
    run.start(rows(1), {}, 0, 0.0, {});  // a new run starts its counts afresh
    EXPECT_EQ(run.end_message(0, 1.0), "Done in 0:00:01.");
}

// Two tasks of the same kind running at once (each Vship metric is a task of its own) each get their own speed, not
// one made of both tasks' frames.
TEST(WindowRun, TasksOfTheSameKindEachGetTheirOwnSpeed) {
    WindowRun run;
    run.start(rows(1), {}, 0, 0.0, {});
    std::vector<TaskSnapshot> first{task(TaskStatus::running, 0, 1000), task(TaskStatus::running, 100, 1000)};
    for (TaskSnapshot& snapshot : first) {
        snapshot.kind = TaskKind::perceptual;
    }
    run.pause_free_rates(0, first, 1.0);
    std::vector<TaskSnapshot> later = first;
    later[0].current = 40;
    later[1].current = 300;
    run.pause_free_rates(0, later, 5.0);
    EXPECT_DOUBLE_EQ(later[0].fps, 10.0);
    EXPECT_DOUBLE_EQ(later[1].fps, 50.0);
}

}  // namespace
}  // namespace vml::app
