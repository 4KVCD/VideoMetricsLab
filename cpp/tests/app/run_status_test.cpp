// The lines of the videos in progress as the window draws them (run_status.h).
#include "run_status.h"

#include <QLabel>

#include <gtest/gtest.h>

#include <algorithm>
#include <cstddef>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "title_buttons.h"
#include "video_lines.h"
#include "window_run.h"

namespace vml::app {
namespace {

VideoState state_of(const std::vector<std::string>& keys, PassPhase phase) {
    VideoState state;
    state.asked = keys;
    for (const std::string& key : keys) {
        PassState pass;
        pass.id = static_cast<int>(state.passes.size()) + 1;
        pass.phase = phase;
        const bool runs = phase == PassPhase::playing;
        pass.metrics.push_back({.key = key, .phase = runs ? MetricPhase::running : MetricPhase::to_do});
        if (runs) {
            pass.frames = 42;
            pass.length = 100;
            pass.fps = 9.8;
            state.percent = 42.0;
            state.seconds_left = 5.0;
        } else {
            pass.wait = PassWait{{}, true};
        }
        state.passes.push_back(pass);
    }
    return state;
}

class RunStatusTest : public testing::Test {
protected:
    // How many labels on the videos' lines show `text`.
    std::ptrdiff_t shown(const QString& text) const {
        const QList<QLabel*> labels = lines_.findChildren<QLabel*>();
        return std::count_if(labels.begin(), labels.end(), [&](const QLabel* label) {
            return label->isVisibleTo(&lines_) && label->text().contains(text);
        });
    }
    void starts(const std::vector<VideoState>& states) {
        rows_.clear();
        for (std::size_t i = 0; i < states.size(); ++i) {
            auto row = std::make_shared<RowData>();
            row->path = "clip" + std::to_string(i) + ".mkv";
            rows_.push_back(std::move(row));
        }
        run_.start(rows_, {}, 0, now_, {});
        status_.begin();
        for (int video = 0; video < static_cast<int>(states.size()); ++video) {
            run_.job_started(video);
            status_.job_started(video);
            says(video, states[static_cast<std::size_t>(video)]);
        }
    }
    void says(int video, const VideoState& state) {
        run_.set_state(video, state, now_);
        status_.video_changed(video);
    }
    void cancel() {
        run_.request_cancel();
        status_.hold("Canceling...");
        status_.canceling();
    }

    VideoLines lines_{2};
    std::vector<std::shared_ptr<RowData>> rows_;
    WindowRun run_;
    double now_ = 0.0;
    QString queue_;
    const std::function<double()> clock_ = [this] { return now_; };
    std::unique_ptr<TitleButtons> buttons_;
    RunStatus status_{{.book = run_,
                       .lines = lines_,
                       .clock = clock_,
                       .show_status = [this](const QString& text) { queue_ = text; },
                       .badge = [this] { return buttons_.get(); },
                       .run_active = [] { return true; },
                       .row_index_of = [this](const RowData* row) -> std::optional<int> {
                           for (std::size_t i = 0; i < rows_.size(); ++i) {
                               if (rows_[i].get() == row) return static_cast<int>(i);
                           }
                           return std::nullopt;
                       },
                       .ticks = [] { return RunTicks(); }}};
};

// Cancel was clicked: every video says so at once, under way or still waiting, though none of them has said anything
// since; and goes on saying so whatever they still send.
TEST_F(RunStatusTest, EveryVideoSaysCancelingAtTheClick) {
    const VideoState plays = state_of({"psnr"}, PassPhase::playing);
    starts({plays, state_of({"ssim", "vmaf"}, PassPhase::queued)});
    EXPECT_EQ(shown("42.0%"), 2);
    EXPECT_EQ(shown("0:00:05 remaining"), 2);
    EXPECT_EQ(shown("Waiting for its turn"), 1);

    EXPECT_EQ(shown("clip0"), 1);
    EXPECT_EQ(shown("clip1"), 1);
    now_ = 3.0;
    run_.pause(now_);
    status_.paused(true);
    EXPECT_TRUE(queue_.startsWith("Paused"));
    EXPECT_TRUE(queue_.contains("2 videos in progress, 0:00:03 elapsed")) << queue_.toStdString();
    const auto frozen = queue_;
    now_ += 60.0;
    status_.update();
    EXPECT_EQ(queue_, frozen);
    run_.resume(now_);
    status_.paused(false);
    EXPECT_EQ(queue_, "2 videos in progress, 0:00:03 elapsed");
    cancel();
    EXPECT_EQ(queue_, "Canceling...");
    EXPECT_EQ(shown("Canceling..."), 2);
    says(0, plays);
    status_.update();
    EXPECT_EQ(shown("Canceling..."), 2);
    EXPECT_EQ(shown("remaining"), 0);
    EXPECT_EQ(queue_, "Canceling...");
}

TEST_F(RunStatusTest, CompletedPanelKeepsGroupedFailuresAndCountsOnlySuccessfulBackups) {
    buttons_ = std::make_unique<TitleButtons>();
    const auto playing = state_of({"psnr", "ssim", "ms_ssim", "vmaf"}, PassPhase::playing);
    starts({playing, playing, playing});
    for (int index : {0, 1}) {
        auto update = playing;
        const QString reason = QStringLiteral("decoder issue %1").arg(index);
        update.fallbacks.push_back({"gpu_fallback", "CPU decoding", {Backup::cpu_decoding, {}, reason.toStdString()}});
        says(index, update);
        says(index, update);
        EXPECT_EQ(status_.with_backups(index, "Details").count(reason), 1);
    }

    run_.job_row(0)->analysis_status = RowState::complete;
    auto& partial = *run_.job_row(1);
    partial.analysis_status = RowState::partly_failed;
    partial.metric_failures = {{"psnr", "missing samples"}, {"ssim", "missing samples"}, {"vmaf", "missing model"}};
    run_.job_partly_failed();
    rows_.back()->analysis_status = RowState::failed;
    rows_.back()->status_detail = "removed video error";
    run_.job_failed();
    now_ = 7.0;
    for (int index : {0, 1, 2}) {
        run_.mark_over(index);
        status_.job_over(index);
    }
    rows_.pop_back();  // Removed from the table after failing, still counted in this run.
    status_.end();
    status_.show_badge();
    const auto* button = buttons_->progress_button();
    const QString summary = button->accessibleDescription();
    SCOPED_TRACE(summary.toStdString());
    EXPECT_TRUE(summary.contains("Finished in 0:00:07"));
    EXPECT_TRUE(summary.contains("1 video failed, some metrics failed for 1 video, "
                                 "1 video needed a backup method"));
    EXPECT_FALSE(summary.contains("clip2"));
    EXPECT_FALSE(summary.contains("removed video error"));
    EXPECT_TRUE(summary.contains("clip1"));
    EXPECT_FALSE(summary.contains("clip0"));
    EXPECT_EQ(summary.count("missing samples"), 1);
    EXPECT_TRUE(summary.contains("PSNR, SSIM failed: missing samples"));
    EXPECT_TRUE(summary.contains("VMAF v0.6.1 failed: missing model"));

    partial.metric_failures.clear();
    now_ = 87.0;
    status_.show_badge();
    EXPECT_EQ(button->accessibleDescription(), summary);
}

// After a run canceled before any score, one that only counts saved videos' frames has no videos on the lines: its Cancel
// has none of the run before to draw, whose jobs are gone.
TEST_F(RunStatusTest, ACountAfterACanceledRunHasNoneOfItsVideos) {
    starts({state_of({"psnr"}, PassPhase::playing)});
    cancel();
    run_.note_cancelled();
    status_.end();

    run_.start_count({std::make_shared<RowData>()});
    status_.begin_count({});
    EXPECT_TRUE(run_.progress().running.empty());
    cancel();
    EXPECT_EQ(shown("Canceling..."), 0);
}

}  // namespace
}  // namespace vml::app
