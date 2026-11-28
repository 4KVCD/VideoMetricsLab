// The developers' tools (dev_tools.h): the Tab order they draw is the one
// Tab follows, and the window's state they write names what is shown.
#include <QApplication>
#include <QLineEdit>
#include <QPushButton>
#include <QSignalSpy>
#include <QTest>
#include <QVBoxLayout>
#include <QWidget>

#include <gtest/gtest.h>

#include <vector>

#include "dev_tools.h"
#include "i18n.h"
#include "run_worker.h"

namespace vml::app {
namespace {

// The developers' long-text language only with the tools on: a settings file
// naming it (edited by hand) gives the system's language without them.
TEST(DevTools, TheLongTextLanguageOnlyWithTheTools) {
    EXPECT_EQ(dev::startup_language(QStringLiteral("de"), long_text_language, true), long_text_language);
    EXPECT_EQ(dev::startup_language(QStringLiteral("de"), long_text_language, false), QStringLiteral("de"));
    EXPECT_EQ(dev::startup_language(long_text_language, QString(), false), QString());
    EXPECT_EQ(dev::startup_language(long_text_language, QString(), true), QString());  // asked for only by VML_DEV_LANGUAGE
    EXPECT_EQ(dev::startup_language(QStringLiteral("fr"), QString(), false), QStringLiteral("fr"));
}

// A video to fake a run of: its PSNR to calculate, and its SSIM saved from
// an earlier run, which a real run would keep in the video's result.
VmafJob job_with_saved_scores() {
    VmafJob job;
    job.options.compute_vmaf = false;
    job.options.set_metric_enabled("psnr", true);
    job.metric_keys = {"psnr", "ssim"};
    job.tasks = {{"ffmpeg", {"psnr"}}};
    job.distorted_info.nb_frames = 240;
    ComparisonResult saved;
    FrameMetricResult ssim{"ssim", {0, 1}, {0.0, 1.0 / 24.0}, {0.9F, 0.95F}, {}};
    saved.metric_results.add(std::move(ssim));
    job.cached_metrics = saved.metric_results;
    job.cached_result = std::move(saved);
    return job;
}

// What a run's worker said of its video's result.
struct ResultSpies {
    explicit ResultSpies(RunWorker& worker)
        : updated(&worker, &RunWorker::result_updated),
          finished(&worker, &RunWorker::job_finished),
          partly(&worker, &RunWorker::job_partially_failed),
          failed(&worker, &RunWorker::job_failed),
          cancelled(&worker, &RunWorker::cancelled) {}
    QSignalSpy updated;
    QSignalSpy finished;
    QSignalSpy partly;
    QSignalSpy failed;
    QSignalSpy cancelled;
};

// A faked run over a video scored already (nothing left to plan) runs, and
// can be cancelled, as over one not scored: it did not fail at once as
// having no task.
TEST(DevTools, AFakedRunOverAScoredVideoRuns) {
    VmafJob scored = job_with_saved_scores();
    scored.tasks.clear();
    {
        RunWorker worker({scored}, false, Settings{}, nullptr, FakeRun::endless);
        ResultSpies spies(worker);
        QSignalSpy started(&worker, &RunWorker::job_started);
        QSignalSpy progress(&worker, &RunWorker::task_progress);
        worker.start();
        ASSERT_TRUE(progress.wait(30000) || progress.count() > 0);
        EXPECT_EQ(started.count(), 1);
        worker.cancel();
        ASSERT_TRUE(worker.wait(30000));
        EXPECT_EQ(spies.cancelled.count(), 1);
        EXPECT_EQ(spies.failed.count() + spies.finished.count() + spies.partly.count(), 0);
    }
    {
        RunWorker worker({scored}, false, Settings{}, nullptr, FakeRun::failing);
        QSignalSpy failed(&worker, &RunWorker::job_failed);
        worker.start();
        ASSERT_TRUE(worker.wait(30000));
        ASSERT_EQ(failed.count(), 1);
        EXPECT_TRUE(failed.at(0).at(1).toString().contains("fake")) << failed.at(0).at(1).toString().toStdString();
    }
}

// A faked run that fails, or is cancelled, gives its video no result: the
// window then neither saves scores (save_job_result, on a finished or partly
// failed video only) nor changes the row's earlier ones. A real run gives a
// video with saved scores a result made of them, partly failed.
TEST(DevTools, AFakedRunThatFailsOrIsCancelledGivesNoResult) {
    {
        RunWorker worker({job_with_saved_scores()}, false, Settings{}, nullptr, FakeRun::failing);
        ResultSpies spies(worker);
        worker.start();
        ASSERT_TRUE(worker.wait(30000));
        EXPECT_EQ(spies.failed.count(), 1);
        EXPECT_EQ(spies.updated.count() + spies.finished.count() + spies.partly.count(), 0);
    }
    {
        RunWorker worker({job_with_saved_scores()}, false, Settings{}, nullptr, FakeRun::endless);
        ResultSpies spies(worker);
        QSignalSpy started(&worker, &RunWorker::job_started);
        worker.start();
        ASSERT_TRUE(started.wait(30000) || started.count() > 0);
        worker.cancel();
        ASSERT_TRUE(worker.wait(30000));
        EXPECT_EQ(spies.cancelled.count(), 1);
        EXPECT_EQ(spies.updated.count() + spies.finished.count() + spies.partly.count() + spies.failed.count(), 0);
    }
}

TEST(DevTools, TheTabOrderDrawnIsTheOneTabFollows) {
    QWidget window;
    auto* layout = new QVBoxLayout(&window);
    auto* first = new QLineEdit;
    auto* hidden = new QLineEdit;
    auto* off = new QPushButton(QStringLiteral("Off"));
    auto* second = new QPushButton(QStringLiteral("Second"));
    auto* third = new QLineEdit;
    for (QWidget* widget : std::vector<QWidget*>{first, hidden, off, second, third}) {
        layout->addWidget(widget);
    }
    second->setFocusPolicy(Qt::StrongFocus);  // a push button takes Tab on Windows; on macOS only so
    hidden->hide();
    off->setEnabled(false);
    QWidget::setTabOrder(first, third);  // out of the layout's order
    QWidget::setTabOrder(third, second);
    window.show();
    window.activateWindow();
    ASSERT_TRUE(QTest::qWaitForWindowActive(&window));
    const std::vector<QWidget*> stops = dev::tab_stops(&window);
    ASSERT_EQ(stops, (std::vector<QWidget*>{first, third, second}));
    first->setFocus(Qt::TabFocusReason);
    for (std::size_t index = 1; index < stops.size(); ++index) {
        QTest::keyClick(QApplication::focusWidget(), Qt::Key_Tab);
        EXPECT_EQ(QApplication::focusWidget(), stops[index]) << index;
    }
}

TEST(DevTools, TheStateWrittenNamesTheShownControlsAndTheFocus) {
    QWidget window;
    auto* layout = new QVBoxLayout(&window);
    auto* name = new QLineEdit(QStringLiteral("typed"));
    name->setObjectName(QStringLiteral("nameBox"));
    auto* hidden = new QPushButton(QStringLiteral("Hidden"));
    layout->addWidget(name);
    layout->addWidget(hidden);
    hidden->hide();
    window.show();
    window.activateWindow();
    ASSERT_TRUE(QTest::qWaitForWindowActive(&window));
    name->setFocus();
    const nlohmann::json state = dev::describe_widget(&window, &window);
    ASSERT_TRUE(state.contains("children"));
    const nlohmann::json& children = state["children"];
    ASSERT_EQ(children.size(), 1U);  // the hidden button left out (the layout is no widget)
    EXPECT_EQ(children[0]["name"], "nameBox");
    EXPECT_EQ(children[0]["class"], "QLineEdit");
    EXPECT_EQ(children[0]["text"], "typed");
    EXPECT_EQ(children[0]["focus"], true);
    EXPECT_EQ(children[0]["geometry"][2], name->width());
}

}  // namespace
}  // namespace vml::app
