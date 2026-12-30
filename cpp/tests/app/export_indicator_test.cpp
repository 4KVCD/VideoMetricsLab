// The indicator that says how an export went (export_indicator.h, issue
// #224), in place of the windows that said "Export complete": what it says,
// and a write's outcome reaching it from the writer's thread.
#include "export_indicator.h"

#include <QCoreApplication>
#include <QDir>
#include <QGraphicsOpacityEffect>
#include <QLabel>
#include <QPropertyAnimation>
#include <QTest>
#include <QThread>
#include <QTimer>

#include <gtest/gtest.h>

#include <chrono>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>

#include "file_writes.h"
#include "test_status_row.h"
#include "theme.h"

namespace vml::app {
namespace {

using Note = ExportIndicator::Note;

QList<QTimer*> active_timers(ExportIndicator& indicator) {
    auto timers = indicator.findChildren<QTimer*>(Qt::FindDirectChildrenOnly);
    timers.removeIf([](const QTimer* timer) { return !timer->isActive(); });
    return timers;
}

void start_fade(ExportIndicator& indicator) {
    const auto active = active_timers(indicator);
    ASSERT_EQ(active.size(), 1);
    auto* timer = active.front();
    ASSERT_GT(timer->interval(), 0);
    // Deliver the timeout through Qt without waiting for real time to pass.
    QTimerEvent timeout(timer->timerId());
    QCoreApplication::sendEvent(timer, &timeout);
    EXPECT_FALSE(timer->isActive());
    auto* fade = indicator.findChild<QPropertyAnimation*>();
    ASSERT_NE(fade, nullptr);
    ASSERT_EQ(fade->state(), QAbstractAnimation::Running);
}

void finish_fade(ExportIndicator& indicator) {
    ASSERT_NO_FATAL_FAILURE(start_fade(indicator));
    auto* fade = indicator.findChild<QPropertyAnimation*>();
    fade->setCurrentTime(fade->duration());
}

TEST(ExportIndicator, AClickOnlyDismissesTheNoticeItStartedOn) {
    test_widgets::StatusRow status;
    auto& indicator = status.indicator;
    auto* line = indicator.findChild<QLabel*>();
    ASSERT_NE(line, nullptr);
    indicator.show_note("First", Note::failed);
    QTest::mouseClick(line, Qt::RightButton);
    QCoreApplication::processEvents();
    EXPECT_TRUE(indicator.failed());

    indicator.show_note("Second", Note::failed);
    QTest::mousePress(line, Qt::LeftButton);
    indicator.show_note("Third", Note::failed);
    QTest::mouseRelease(line, Qt::LeftButton);
    QCoreApplication::processEvents();
    EXPECT_TRUE(indicator.failed());

    indicator.show_note("Fourth", Note::failed);
    QTest::mouseClick(line, Qt::LeftButton);
    indicator.show_outcome({{}, "disk full", {}});
    QCoreApplication::processEvents();
    EXPECT_TRUE(indicator.failed());
    EXPECT_TRUE(line->toolTip().contains("disk full"));
}

TEST(ExportIndicator, AHiddenReminderRetainsItsSenderUntilWithdrawn) {
    QWidget row;
    row.resize(1000, 40);
    ExportIndicator indicator(&row);
    const QString owner = note_from::run;
    const auto interrupt = [&] {
        indicator.show_note("Retry", Note::kept, {}, owner);
        EXPECT_FALSE(indicator.isHidden());
        indicator.show_saving();
        EXPECT_TRUE(indicator.text().contains(QStringLiteral("Saving\u2026")));
    };
    interrupt();
    indicator.dismiss_from(owner);
    indicator.show_outcome({});
    EXPECT_TRUE(indicator.isHidden());
    interrupt();
    indicator.show_note("Working", Note::info, {}, owner);
    indicator.show_outcome({});
    EXPECT_TRUE(indicator.isHidden());
    interrupt();
    indicator.show_outcome({});
    indicator.dismiss_from(owner);
    EXPECT_TRUE(indicator.isHidden());

    indicator.still_saving = [] { return true; };
    indicator.show_note("Restart", Note::kept);
    indicator.dismiss_note("Restart");
    indicator.still_saving = {};
    indicator.show_outcome({});
    EXPECT_TRUE(indicator.isHidden());
}

TEST(ExportIndicator, SavedAndFailedLinksUseTheFullOutcome) {
    test_widgets::StatusRow status;
    auto& indicator = status.indicator;
    auto* line = indicator.findChild<QLabel*>();
    ASSERT_NE(line, nullptr);
    QString opened;
    indicator.open_folder = [&](const QString& folder) { opened = folder; };
    indicator.show_outcome({{"Y:/out/a.json", "Y:/out/a.csv"}, {}, {}});
    EXPECT_FALSE(indicator.failed());
    EXPECT_TRUE(indicator.sizePolicy().retainSizeWhenHidden());
    EXPECT_TRUE(indicator.text().contains("Saved 2 files"));
    EXPECT_TRUE(indicator.text().contains("Open folder"));
    EXPECT_TRUE(indicator.text().contains("href=\"open\""));
    line->linkActivated("open");
    EXPECT_EQ(QDir::fromNativeSeparators(opened), "Y:/out");

    const QString reason = "Could not write " + QString(200, 'x');
    QStringList details;
    indicator.show_details = [&](const QString& error, const QString& all) { details << error << all; };
    indicator.show_outcome({{}, reason, "disk full"});
    const QString failure = indicator.text();
    EXPECT_TRUE(failure.contains("Not saved:"));
    EXPECT_TRUE(failure.contains("Could not write"));
    EXPECT_FALSE(failure.contains(reason));
    EXPECT_TRUE(failure.contains("Details"));
    EXPECT_TRUE(failure.contains("href=\"details\""));
    line->linkActivated("details");
    EXPECT_EQ(details, (QStringList{reason, "disk full"}));
    EXPECT_TRUE(indicator.isVisible());
    indicator.show_outcome({});  // cancelling another dialog leaves the error and link intact
    indicator.show_note("a note");
    indicator.show_note("Settings saved.", Note::done, {}, note_from::settings_save);
    EXPECT_TRUE(indicator.failed());
    EXPECT_EQ(indicator.text(), failure);
    indicator.show_saving();
    EXPECT_FALSE(indicator.failed());
    EXPECT_TRUE(indicator.text().contains(QStringLiteral("Saving\u2026")));
}

TEST(ExportIndicator, SaveNotesYieldToClickFeedback) {
    test_widgets::StatusRow status;
    auto& indicator = status.indicator;
    indicator.show_outcome({{"Y:/out/a - results.json"}, {}, {}, "Weak segments omitted."});
    EXPECT_FALSE(indicator.failed());
    EXPECT_TRUE(indicator.text().contains("Saved a - results.json"));
    EXPECT_TRUE(indicator.text().contains("Weak segments omitted."));
    EXPECT_FALSE(indicator.text().contains(theme::color("failed").name()));
    QTest::keyClick(indicator.findChild<QLabel*>(), Qt::Key_Escape);
    EXPECT_TRUE(indicator.isVisible());
    indicator.show_note("Settings saved.");
    EXPECT_TRUE(indicator.text().contains("&#x2713;"));
    EXPECT_FALSE(indicator.text().contains("Saved a - results.json"));
    indicator.show_outcome({{"Y:/out/b.zip"}, {}, {}});
    indicator.show_note("Already in Metric Graphs.", Note::info);
    EXPECT_EQ(indicator.text(), "Already in Metric Graphs.");
    EXPECT_FALSE(indicator.failed());
}

TEST(ExportIndicator, OnlyTheSenderCanReplaceOrClearItsFailure) {
    const auto retry = [](const QString& sender, Note kind, const QString& message) {
        SCOPED_TRACE(sender.toStdString());
        QWidget row;
        row.resize(1000, 40);
        ExportIndicator indicator(&row);
        EXPECT_TRUE(indicator.isHidden());
        indicator.show_note("Failed", Note::failed, {}, sender);
        if (sender != note_from::settings_save) {
            indicator.show_note("Settings saved.", Note::done, {}, note_from::settings_save);
        }
        indicator.show_note("Slack sent", Note::done, {}, note_from::notification("Slack"));
        indicator.dismiss_from(note_from::notification("Slack"));
        EXPECT_TRUE(indicator.failed());
        EXPECT_FALSE(indicator.isHidden());
        EXPECT_TRUE(indicator.text().contains("Failed"));
        indicator.show_note(message, kind, {}, sender);
        EXPECT_FALSE(indicator.failed());
        EXPECT_TRUE(indicator.text().contains(message));
        EXPECT_EQ(indicator.text().contains("&#x2713;"), kind == Note::done);
        indicator.show_note("Failed again", Note::failed, {}, sender);
        indicator.dismiss_from(sender);
        EXPECT_TRUE(indicator.isHidden());
    };
    retry(note_from::notification("Discord"), Note::info, "Sending to Discord...");
    retry(note_from::settings_save, Note::done, "Settings saved.");
    retry(note_from::run, Note::info, "Nothing to run.");
}

TEST(ExportIndicator, KeptAndFailedNotesStayUntilClicked) {
    test_widgets::StatusRow status;
    auto& indicator = status.indicator;
    auto* line = indicator.findChild<QLabel*>();
    ASSERT_NE(line, nullptr);
    const auto click = [&] {
        QTest::mouseClick(line, Qt::LeftButton);
        QCoreApplication::processEvents();
    };
    indicator.show_note("Restart", Note::kept);
    indicator.show_note("Settings saved.");
    EXPECT_EQ(indicator.text(), "Restart");
    indicator.show_note("Could not save", Note::failed, "the whole reason");
    EXPECT_TRUE(indicator.failed());
    EXPECT_TRUE(indicator.text().contains("Could not save"));
    EXPECT_FALSE(indicator.text().contains("Not saved:"));
    EXPECT_EQ(line->toolTip(), "the whole reason");
    click();
    EXPECT_EQ(indicator.text(), "Restart");
    click();
    EXPECT_FALSE(indicator.isVisible());

    indicator.show_note("Could not save", Note::failed);
    EXPECT_EQ(line->focusPolicy(), Qt::TabFocus);
    QTest::keyClick(line, Qt::Key_Escape);
    EXPECT_FALSE(indicator.isVisible());
    indicator.show_note("Restart", Note::kept);
    indicator.dismiss_note("unrelated");
    EXPECT_TRUE(indicator.isVisible());
    indicator.dismiss_note("Restart");
    EXPECT_FALSE(indicator.isVisible());
}

TEST(ExportIndicator, KeptNoteReturnsAfterSaveCancelOrDismissalUnlessWithdrawn) {
    test_widgets::StatusRow status;
    auto& indicator = status.indicator;
    indicator.show_outcome({{}, "disk full", {}});
    indicator.show_note("Restart", Note::kept);
    indicator.show_note("Settings saved.", Note::done, {}, note_from::settings_save);
    EXPECT_EQ(indicator.text(), "Restart");
    indicator.show_saving();
    EXPECT_TRUE(indicator.text().contains(QStringLiteral("Saving\u2026")));
    indicator.show_outcome({{"Y:/out/a.zip"}, {}, {}, "without a bitrate graph"});
    EXPECT_TRUE(indicator.text().contains("Saved a.zip"));
    EXPECT_TRUE(indicator.text().contains("without a bitrate graph"));
    finish_fade(indicator);
    EXPECT_TRUE(indicator.isVisible());
    EXPECT_EQ(indicator.text(), "Restart");
    indicator.show_saving();
    indicator.show_outcome({});
    EXPECT_EQ(indicator.text(), "Restart");
    indicator.show_outcome({{}, "Could not write a.json", {}});
    QTest::mouseClick(indicator.findChild<QLabel*>(), Qt::LeftButton, Qt::NoModifier, QPoint(2, 2));
    QCoreApplication::processEvents();
    EXPECT_EQ(indicator.text(), "Restart");
    indicator.show_saving();
    indicator.dismiss_note("Restart");
    indicator.show_outcome({});
    EXPECT_FALSE(indicator.isVisible());
}

TEST(ExportIndicator, ExportsUnderWayTogetherAreEachSaid) {
    test_widgets::StatusRow status;
    auto& indicator = status.indicator;
    bool saving = true;
    indicator.still_saving = [&] { return saving; };
    indicator.show_saving();
    indicator.show_outcome({{"Y:/out/a.zip"}, {}, {}}, true);
    EXPECT_TRUE(indicator.text().contains("Saved a.zip"));
    finish_fade(indicator);
    EXPECT_TRUE(indicator.text().contains(QStringLiteral("Saving\u2026")));

    const ExportOutcome failed{{}, "Could not write a.zip", {}};
    indicator.show_outcome(failed, true);
    saving = false;
    indicator.resume_saving();
    EXPECT_TRUE(indicator.text().contains(failed.error));
    indicator.show_outcome({{}, "Second failure", {}}, true);
    indicator.show_outcome({{"Y:/out/b.zip"}, {}, {}}, true);
    EXPECT_TRUE(indicator.text().contains(failed.error));
    QTest::keyClick(indicator.findChild<QLabel*>(), Qt::Key_Escape);
    EXPECT_TRUE(indicator.text().contains("Second failure"));
    QTest::keyClick(indicator.findChild<QLabel*>(), Qt::Key_Escape);
    EXPECT_TRUE(indicator.text().contains("Saved b.zip"));
    EXPECT_FALSE(indicator.failed());

    // A failure during the fade must become fully visible and stay visible.
    ASSERT_NO_FATAL_FAILURE(start_fade(indicator));
    auto* fade = indicator.findChild<QPropertyAnimation*>();
    auto* opacity = qobject_cast<QGraphicsOpacityEffect*>(indicator.graphicsEffect());
    ASSERT_NE(opacity, nullptr);
    fade->setCurrentTime(fade->duration() / 2);
    ASSERT_GT(opacity->opacity(), 0.0);
    ASSERT_LT(opacity->opacity(), 1.0);
    indicator.show_outcome(failed, true);
    EXPECT_EQ(fade->state(), QAbstractAnimation::Stopped);
    EXPECT_EQ(opacity->opacity(), 1.0);
    EXPECT_TRUE(active_timers(indicator).isEmpty());
    EXPECT_TRUE(indicator.isVisible());
    EXPECT_TRUE(indicator.text().contains(failed.error));
    indicator.show_outcome({{"Y:/out/stale.zip"}, {}, {}}, true);
    indicator.show_saving();
    EXPECT_TRUE(indicator.text().contains(QStringLiteral("Saving\u2026")));
    indicator.show_outcome({});
    EXPECT_FALSE(indicator.isVisible());
}

// A long line (a path, a long translation) is cut, all of it in the tooltip:
// the indicator shares the window's status line, which it must never widen
// (issue #262).
TEST(ExportIndicator, ALongLineIsCutRatherThanWidenTheWindow) {
    test_widgets::StatusRow status;
    auto& row = status.host;
    auto& indicator = status.indicator;
    row.resize(1600, 40);
    status.progress.set_text(QStringLiteral("Paused"));
    indicator.show();
    auto* line = indicator.findChild<QLabel*>();
    ASSERT_NE(line, nullptr);
    const int widest = line->fontMetrics().averageCharWidth() * 130;  // 90 for the text, the rest its words
    const QString file = "comparison results.json";
    indicator.show_outcome({{"Y:/out/" + file}, {}, {}, "No bitrate graph"});
    const QString full = indicator.accessibleName();
    ASSERT_TRUE(full.contains(file));
    const QString wide = indicator.text();
    ASSERT_TRUE(wide.contains(file)) << wide.toStdString();
    row.resize(480, 40);
    QCoreApplication::sendPostedEvents(&row, QEvent::LayoutRequest);
    ASSERT_EQ(row.width(), 480);
    EXPECT_GE(line->width(), line->sizeHint().width());
    EXPECT_TRUE(row.rect().contains(indicator.geometry()));
    EXPECT_EQ(status.progress.text(), "Paused");
    EXPECT_FALSE(indicator.text().contains(file));
    EXPECT_TRUE(indicator.text().contains("Open folder"));
    EXPECT_EQ(indicator.accessibleName(), full);
    EXPECT_TRUE(line->toolTip().contains(file));
    row.resize(1600, 40);
    EXPECT_EQ(indicator.text(), wide);

    const QString long_note = "Graphs exported to Y:/" + QString(400, 'x');
    indicator.show_note(long_note, ExportIndicator::Note::kept);
    EXPECT_LT(indicator.sizeHint().width(), widest);
    EXPECT_TRUE(line->toolTip().contains(long_note));
    EXPECT_EQ(indicator.accessibleName(), long_note);  // said whole to a screen reader
    indicator.show_outcome({{"Y:/" + QString(400, 'y') + ".json"}, {}, {}});
    EXPECT_LT(indicator.sizeHint().width(), widest);
    indicator.show_outcome({{"Y:/" + QString(400, 'y') + ".json"}, {}, {}, long_note});
    EXPECT_LT(indicator.sizeHint().width(), widest);
    EXPECT_TRUE(indicator.text().contains("Open folder"));
    EXPECT_TRUE(line->toolTip().contains(long_note));
    indicator.show_outcome({{}, "Could not write " + QString(400, 'z'), "all of it"});
    EXPECT_LT(indicator.sizeHint().width(), widest);
    // Gone, it keeps its height (the status line doesn't move) but gives its
    // width back to the line on the left, which a run's progress needs.
    indicator.show_note(long_note, ExportIndicator::Note::kept);
    QCoreApplication::sendPostedEvents(&row, QEvent::LayoutRequest);
    const int height = indicator.sizeHint().height();
    const auto before = status.progress.size();
    indicator.dismiss_note(long_note);
    QCoreApplication::sendPostedEvents(&row, QEvent::LayoutRequest);
    EXPECT_GT(status.progress.width(), before.width());
    EXPECT_EQ(status.progress.height(), before.height());
    EXPECT_EQ(indicator.sizeHint().width(), 0);
    EXPECT_EQ(indicator.sizeHint().height(), height);
}

// A write queued with what to call when it is done calls it on the window's
// thread, with the error where it failed, and not write_failed then.
TEST(ExportIndicator, AWriteSaysHowItWent) {
    static thread_local bool reject;
    reject = true;
    WriteQueue queue([](std::function<void()> run) {
        if (std::exchange(reject, false)) throw std::runtime_error("no worker");
        return std::thread(std::move(run));
    });
    FileWrites writes(queue);
    std::vector<QString> events;
    const auto done = [&](const QString& error) {
        EXPECT_EQ(QThread::currentThread(), writes.thread());
        events.push_back(error);
    };
    QObject::connect(&writes, &FileWrites::write_failed, [&](const QString& name, const QString& error) {
        done(name + ": " + error);
    });
    const auto idle = QObject::connect(&writes, &FileWrites::became_idle, [&] { done("idle"); });
    writes.submit("rejected", [] { ADD_FAILURE(); }, done);
    EXPECT_TRUE(writes.idle());
    EXPECT_TRUE(events.empty());
    QCoreApplication::sendPostedEvents(&writes);
    EXPECT_EQ(events, (std::vector<QString>{"no worker", "idle"}));
    QObject::disconnect(idle);

    events.clear();
    writes.submit("ok", [] {}, done);
    writes.submit("fails", [] { throw std::runtime_error("disk full"); }, done);
    ASSERT_TRUE(writes.wait_until_idle(std::chrono::seconds(10)));
    QCoreApplication::sendPostedEvents(&writes);
    EXPECT_EQ(events, (std::vector<QString>{"", "disk full"}));

    // Without a private callback the failure must reach the window, once.
    events.clear();
    writes.submit("report", [] { throw std::runtime_error("not saved"); });
    ASSERT_TRUE(writes.wait_until_idle(std::chrono::seconds(10)));
    EXPECT_TRUE(events.empty());
    QCoreApplication::sendPostedEvents(&writes);
    EXPECT_EQ(events, (std::vector<QString>{"report: not saved"}));
}

}  // namespace
}  // namespace vml::app
