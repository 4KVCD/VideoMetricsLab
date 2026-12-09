// A run's end as its notification tells it (run_notifications.h): each
// video still listed, by its state, with its scores where it scored.
#include <gtest/gtest.h>

#include <memory>
#include <set>
#include <vector>

#include "run_notifications.h"
#include "window_run.h"

namespace vml::app {
namespace {

std::shared_ptr<RowData> row(const char* file) {
    auto made = std::make_shared<RowData>();
    made->path = file;
    return made;
}

TEST(NotifiedRun, NamesEachListedVideoByItsStateWithItsScores) {
    const auto scored = row("C:/v/scored.mkv");
    auto completed = std::make_shared<CompletedRun>();
    completed->label = "scored (crf 30)";
    completed->result.compared_frame_count = 3;
    FrameMetricResult psnr;
    psnr.key = "psnr";
    psnr.frame = {0, 1, 2};
    psnr.time = {0.0, 0.04, 0.08};
    psnr.values = {40.0F, 41.0F, 42.0F};
    completed->result.metric_results.add(std::move(psnr));
    scored->completed_run = completed;
    const auto failed = row("C:/v/failed.mkv");
    failed->status_detail = "Could not decode it\n\nFFmpeg said more";
    const auto not_started = row("C:/v/not_started.mkv");
    const auto removed = row("C:/v/removed.mkv");
    WindowRun book;
    book.start({}, {scored, failed, not_started, removed}, 0, 0.0, {});
    const auto state_of = [&](const RowData& row_data) {
        return &row_data == failed.get() ? RowState::failed : RowState::complete;
    };

    const NotifiedRun run = notified_run(
        book, [&](const RowData* row_data) { return row_data != removed.get(); }, state_of, {not_started.get()},
        RunOutcome::cancelled, 12.5, "reference.mkv", {});

    EXPECT_EQ(run.outcome, RunOutcome::cancelled);
    EXPECT_EQ(run.outcome_text, "Canceled");
    EXPECT_EQ(run.seconds, 12.5);
    EXPECT_EQ(run.reference, "reference.mkv");
    ASSERT_EQ(run.videos.size(), 3U);  // the removed row left out
    EXPECT_EQ(run.videos[0].name, "scored (crf 30)");
    EXPECT_EQ(run.videos[0].result, row_state_shown(RowState::complete).toStdString());
    EXPECT_TRUE(run.videos[0].scored);
    EXPECT_EQ(run.videos[0].frames, 3);
    ASSERT_EQ(run.videos[0].metrics.size(), 1U);
    EXPECT_EQ(run.videos[0].metrics.front().first, "psnr");
    EXPECT_EQ(run.videos[1].name, "failed.mkv");
    EXPECT_EQ(run.videos[1].result, row_state_shown(RowState::failed).toStdString() + ": Could not decode it");
    EXPECT_TRUE(run.videos[1].failed);
    EXPECT_FALSE(run.videos[1].scored);
    EXPECT_EQ(run.videos[2].name, "not_started.mkv");
    EXPECT_EQ(run.videos[2].result, "Not started");
    EXPECT_FALSE(run.videos[2].scored);
}

}  // namespace
}  // namespace vml::app
