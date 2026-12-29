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
        std::vector<std::shared_ptr<RowData>> rows;
        for (std::size_t i = 0; i < states.size(); ++i) {
            auto row = std::make_shared<RowData>();
            row->path = "clip" + std::to_string(i) + ".mkv";
            rows.push_back(std::move(row));
        }
        run_.start(std::move(rows), {}, 0, now_, {});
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
    WindowRun run_;
    double now_ = 0.0;
    QString queue_;
    const std::function<double()> clock_ = [this] { return now_; };
    RunStatus status_{{.book = run_,
                       .lines = lines_,
                       .clock = clock_,
                       .show_status = [this](const QString& text) { queue_ = text; },
                       .badge = []() -> TitleButtons* { return nullptr; },
                       .run_active = [] { return true; },
                       .row_index_of = [](const RowData*) { return std::nullopt; },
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
