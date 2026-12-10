// The lines of the videos in progress as the window draws them (run_status.h).
#include "run_status.h"

#include <QWidget>

#include <gtest/gtest.h>

#include <memory>
#include <vector>

#include "job_lines.h"
#include "label_widgets.h"
#include "vml/run_line.h"
#include "window_run.h"

namespace vml::app {
namespace {

TaskSnapshot task_of(const std::string& key, Device lane, TaskStatus state) {
    TaskSnapshot task;
    task.lane = lane;
    task.metric_keys = {key};
    task.passes = {{key}};
    task.state = state;
    if (state == TaskStatus::running) {
        task.current = 42;
        task.total = task.expected = 100;
        task.fps = 9.8;
    }
    return task;
}

// Cancel was clicked: every video's line says so at once, with one task or with all of them still waiting, though none
// of them has said anything since; and goes on saying so whatever they still send.
TEST(RunStatus, EveryLineSaysCancelingAtTheClick) {
    QWidget window;
    JobLines lines;
    std::vector<WrappingLabel*> labels;
    for (int line = 0; line < 2; ++line) {
        labels.push_back(new WrappingLabel(&window));
        lines.add_label(labels.back());
    }
    WindowRun run;
    const std::function<double()> clock = [] { return 0.0; };
    RunStatus status({.book = run,
                      .lines = lines,
                      .clock = clock,
                      .show_status = [](const QString&) {},
                      .badge = []() -> TitleButtons* { return nullptr; },
                      .run_active = [] { return true; },
                      .row_index_of = [](const RowData*) { return std::nullopt; },
                      .ticks = [] { return RunTicks(); }});
    run.start({std::make_shared<RowData>(), std::make_shared<RowData>()}, {}, 0, 0.0, {});
    status.begin();
    const std::vector<std::vector<TaskSnapshot>> tasks{
        {task_of("psnr", Device::cpu, TaskStatus::running)},
        {task_of("ssim", Device::cpu, TaskStatus::waiting), task_of("vmaf", Device::gpu, TaskStatus::waiting)}};
    const auto send = [&](int video) {
        run.set_tasks(video, tasks[static_cast<std::size_t>(video)]);
        status.task_progress(video, line_shape(tasks[static_cast<std::size_t>(video)]));
    };
    for (const int video : {0, 1}) {
        run.job_started(video);
        status.job_started(video);
        send(video);
    }
    ASSERT_TRUE(labels[0]->text().endsWith("PSNR 42.0% (9.8 fps, 0:00:05 remaining)")) << labels[0]->text().toStdString();

    run.request_cancel();
    status.canceling();
    for (const WrappingLabel* label : labels) {
        EXPECT_TRUE(label->text().endsWith("— Canceling...")) << label->text().toStdString();
    }
    send(0);
    status.update();
    EXPECT_TRUE(labels[0]->text().endsWith("— Canceling...")) << labels[0]->text().toStdString();
}

}  // namespace
}  // namespace vml::app
