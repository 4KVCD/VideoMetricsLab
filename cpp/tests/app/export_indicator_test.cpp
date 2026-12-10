// The indicator that says how an export went (export_indicator.h, issue
// #224), in place of the windows that said "Export complete": what it says,
// and a write's outcome reaching it from the writer's thread.
#include "export_indicator.h"

#include <QCoreApplication>
#include <QLabel>
#include <QPropertyAnimation>
#include <QTest>

#include <gtest/gtest.h>

#include <chrono>
#include <vector>
#include <stdexcept>

#include "file_writes.h"
#include "test_session.h"
#include "theme.h"

namespace vml::app {
namespace {

TEST(ExportIndicator, SaysWhatWasSaved) {
    EXPECT_EQ(saved_text({"Y:/out/a - results.json"}).toStdString(), "Saved a - results.json");
    EXPECT_EQ(saved_text({"Y:/out/a.json", "Y:/out/a.csv"}).toStdString(), "Saved 2 files");
    EXPECT_TRUE(saved_folder({"Y:/out/a.json", "Y:/out/a.csv"}).endsWith("out"));

    ExportIndicator indicator;
    indicator.show_outcome({{"Y:/out/a.json", "Y:/out/a.csv"}, {}, {}});
    EXPECT_FALSE(indicator.failed());
    EXPECT_TRUE(indicator.text().contains("Saved 2 files"));
    EXPECT_TRUE(indicator.text().contains("Open folder"));
}

// A failure says why, in short where the reason is long; Details has it all.
TEST(ExportIndicator, SaysWhyNothingWasSaved) {
    ExportIndicator indicator;
    QString shown;
    QString details;
    indicator.show_details = [&](const QString& error, const QString& all) {
        shown = error;
        details = all;
    };
    const QString long_reason = QString("Could not write ") + QString(200, 'x');
    indicator.show_outcome({{}, long_reason, "all of it"});
    EXPECT_TRUE(indicator.failed());
    EXPECT_TRUE(indicator.text().contains("Not saved:"));
    EXPECT_TRUE(indicator.text().contains("Could not write"));
    EXPECT_FALSE(indicator.text().contains(QString(200, 'x')));  // cut short
    EXPECT_TRUE(indicator.text().contains("Details"));
    // A Save dialog's Cancel says nothing, and leaves the failure shown.
    indicator.show_outcome({});
    EXPECT_TRUE(indicator.failed());
    // The next export's own outcome replaces it.
    indicator.show_saving();
    EXPECT_FALSE(indicator.failed());
    EXPECT_TRUE(indicator.text().contains("Saving..."));
}

// A note (what a click did, or why it did nothing) is shown as a save is,
// replacing a save's line; a failure stays over it until clicked.
TEST(ExportIndicator, ANoteSaysWhatAClickDidButNotOverAFailure) {
    ExportIndicator indicator;
    indicator.show_outcome({{"Y:/out/a.json"}, {}, {}});
    indicator.show_note("crf20.mkv is already in Metric Graphs.", ExportIndicator::Note::info);
    EXPECT_EQ(indicator.text().toStdString(), "crf20.mkv is already in Metric Graphs.");
    EXPECT_FALSE(indicator.failed());
    // Hidden, it keeps its room, so nothing beside it moves as it goes: its
    // corner laid out again drew the buttons beside it over for a frame,
    // a flash where the line had faded.
    EXPECT_TRUE(indicator.sizePolicy().retainSizeWhenHidden());
    indicator.show_outcome({{}, "Could not write a.json", {}});
    indicator.show_note("a note");
    EXPECT_TRUE(indicator.failed());
    EXPECT_TRUE(indicator.text().contains("Not saved:"));
}

// A kept note (a restart to make, a run's end) and a failed one stay until
// clicked: a done note doesn't replace them, a click dismisses them. A failed
// note is the failure colour's cross and its line, not an export's "Not
// saved:".
TEST(ExportIndicator, KeptAndFailedNotesStayUntilClicked) {
    ExportIndicator indicator;
    indicator.show();
    indicator.show_note("The new language shows when VideoMetricsLab is next started.", ExportIndicator::Note::kept);
    indicator.show_note("Settings saved.");
    EXPECT_EQ(indicator.text().toStdString(), "The new language shows when VideoMetricsLab is next started.");
    indicator.show_note("Could not write a.json", ExportIndicator::Note::failed, "the whole reason");
    EXPECT_TRUE(indicator.failed());
    EXPECT_TRUE(indicator.text().contains("Could not write a.json"));
    EXPECT_FALSE(indicator.text().contains("Not saved:"));
    auto* line = indicator.findChild<QLabel*>();
    ASSERT_NE(line, nullptr);
    EXPECT_EQ(line->toolTip(), "the whole reason");
    QTest::mouseClick(line, Qt::LeftButton);
    QCoreApplication::processEvents();
    // Dismissed, and the kept note it took the place of is back, until
    // clicked itself.
    EXPECT_EQ(indicator.text().toStdString(), "The new language shows when VideoMetricsLab is next started.");
    QTest::mouseClick(line, Qt::LeftButton);
    QCoreApplication::processEvents();
    EXPECT_FALSE(indicator.isVisible());  // dismissed
    // From the keyboard too: Esc, with the focus on it (reached with Tab).
    indicator.show_note("Could not write a.json", ExportIndicator::Note::failed);
    EXPECT_EQ(line->focusPolicy(), Qt::TabFocus);
    QTest::keyClick(line, Qt::Key_Escape);
    EXPECT_FALSE(indicator.isVisible());
    // Something done has its check; why nothing was done hasn't. A kept note
    // goes when what it said is no longer so (dismiss_note).
    indicator.show_note("Settings saved.");
    EXPECT_TRUE(indicator.text().contains("&#x2713;")) << indicator.text().toStdString();
    indicator.show_note("crf20.mkv is already in Metric Graphs.", ExportIndicator::Note::info);
    EXPECT_FALSE(indicator.text().contains("&#x2713;"));
    indicator.show_note("The new language shows when VideoMetricsLab is next started.", ExportIndicator::Note::kept);
    indicator.dismiss_note("another note");
    EXPECT_TRUE(indicator.isVisible());
    indicator.dismiss_note("The new language shows when VideoMetricsLab is next started.");
    EXPECT_FALSE(indicator.isVisible());
}

// A note from the sender of the failure shown is the latest word on it and
// replaces it: a notification service's test that works after one that
// failed, "Settings saved." after "Could not save settings", the run's
// "nothing to run" after its own failure. Another sender's note, and any
// note over an export's failure or the restart's kept note, still waits.
TEST(ExportIndicator, ASendersNewNoteReplacesItsOwnFailure) {
    ExportIndicator indicator;
    indicator.show();
    const QString discord = note_from::notification("Discord");
    indicator.show_note("Couldn't send the notification to Discord: HTTP 404", ExportIndicator::Note::failed, {},
                        discord);
    indicator.show_note("Settings saved.", ExportIndicator::Note::done, {}, note_from::settings_save);
    indicator.show_note("Notification sent to Slack.", ExportIndicator::Note::done, {},
                        note_from::notification("Slack"));
    EXPECT_TRUE(indicator.text().contains("HTTP 404"));  // others' notes wait
    indicator.show_note("Sending a test to Discord...", ExportIndicator::Note::info, {}, discord);
    EXPECT_EQ(indicator.text().toStdString(), "Sending a test to Discord...");
    EXPECT_FALSE(indicator.failed());
    indicator.show_note("Could not save settings: disk full", ExportIndicator::Note::failed, {},
                        note_from::settings_save);
    indicator.show_note("Settings saved.", ExportIndicator::Note::done, {}, note_from::settings_save);
    EXPECT_TRUE(indicator.text().contains("Settings saved."));
    indicator.show_note("Could not cache a.mkv: disk full", ExportIndicator::Note::failed, {}, note_from::run);
    indicator.show_note("All 2 checked videos already have all requested metrics -- nothing to run.",
                        ExportIndicator::Note::info, {}, note_from::run);
    EXPECT_TRUE(indicator.text().contains("nothing to run"));
    // A run's notification sent takes the service's earlier failure away.
    indicator.show_note("Couldn't send the notification to Discord: HTTP 404", ExportIndicator::Note::failed, {},
                        discord);
    indicator.dismiss_from(note_from::notification("Slack"));
    EXPECT_TRUE(indicator.isVisible());
    indicator.dismiss_from(discord);
    EXPECT_FALSE(indicator.isVisible());
    // An export's failure is no sender's: it stays.
    indicator.show_outcome({{}, "Could not write a.json", {}});
    indicator.show_note("Settings saved.", ExportIndicator::Note::done, {}, note_from::settings_save);
    EXPECT_TRUE(indicator.text().contains("Not saved:"));
    // Nor does the restart's kept note give way to another sender's.
    indicator.show_note("The new language shows when VideoMetricsLab is next started.", ExportIndicator::Note::kept);
    indicator.show_note("Settings saved.", ExportIndicator::Note::done, {}, note_from::settings_save);
    EXPECT_TRUE(indicator.text().contains("new language"));
}

// The restart's kept note isn't lost to an export: "Saving..." and the
// export's outcome take its place, and it comes back once they go (the
// save faded, cancelled, or its failure clicked away). Taken away while
// behind (the language changed back), it doesn't come back.
TEST(ExportIndicator, AKeptNoteComesBackAfterAnExport) {
    const QString restart = "The new language shows when VideoMetricsLab is next started.";
    ExportIndicator indicator;
    indicator.show();
    auto* line = indicator.findChild<QLabel*>();
    ASSERT_NE(line, nullptr);
    indicator.show_note(restart, ExportIndicator::Note::kept);
    indicator.show_saving();
    EXPECT_TRUE(indicator.text().contains("Saving..."));
    indicator.show_outcome({{"Y:/out/a.zip"}, {}, {}, "Graphs exported to a.zip, without a bitrate graph for b.mkv"});
    EXPECT_TRUE(indicator.text().contains("Saved a.zip"));
    EXPECT_TRUE(indicator.text().contains("without a bitrate graph"));  // said with the outcome
    auto* fading = indicator.findChild<QPropertyAnimation*>();
    ASSERT_NE(fading, nullptr);
    fading->start();
    fading->setCurrentTime(fading->duration());  // faded
    EXPECT_EQ(indicator.text().toStdString(), restart.toStdString());
    EXPECT_TRUE(indicator.isVisible());
    // Cancelled in its Save dialog.
    indicator.show_saving();
    indicator.show_outcome({});
    EXPECT_EQ(indicator.text().toStdString(), restart.toStdString());
    // Failed: back once the failure is clicked away.
    indicator.show_outcome({{}, "Could not write a.json", {}});
    QTest::mouseClick(line, Qt::LeftButton);
    QCoreApplication::processEvents();
    EXPECT_EQ(indicator.text().toStdString(), restart.toStdString());
    // Changed back while behind a save: gone for good.
    indicator.show_saving();
    indicator.dismiss_note(restart);
    indicator.show_outcome({});
    EXPECT_FALSE(indicator.isVisible());
}

// Two exports under way: the first one's "Saved" gives way to "Saving..."
// again, not to nothing; its failure stays until clicked, whatever becomes
// of the second, which is said after. An export begun since replaces it.
TEST(ExportIndicator, ExportsUnderWayTogetherAreEachSaid) {
    ExportIndicator indicator;
    indicator.show();
    bool second_drawn = false;
    indicator.still_saving = [&second_drawn] { return !second_drawn; };
    const auto dismiss = [&indicator] { QTest::keyClick(indicator.findChild<QLabel*>(), Qt::Key_Escape); };
    indicator.show_saving();
    indicator.show_outcome({{"Y:/out/a.zip"}, {}, {}}, true);
    EXPECT_TRUE(indicator.text().contains("Saved a.zip"));
    auto* fading = indicator.findChild<QPropertyAnimation*>();
    ASSERT_NE(fading, nullptr);
    fading->start();
    fading->setCurrentTime(fading->duration());  // faded
    EXPECT_TRUE(indicator.text().contains("Saving..."));

    indicator.show_outcome({{}, "Could not write a.zip", {}}, true);
    second_drawn = true;
    indicator.go_on_saving();
    EXPECT_TRUE(indicator.text().contains("Could not write a.zip"));
    indicator.show_outcome({{"Y:/out/b.zip"}, {}, {}}, true);
    EXPECT_TRUE(indicator.text().contains("Could not write a.zip"));
    dismiss();
    EXPECT_TRUE(indicator.text().contains("Saved b.zip"));

    indicator.show_outcome({{}, "Could not write a.zip", {}}, true);
    indicator.show_saving();
    EXPECT_TRUE(indicator.text().contains("Saving..."));
}

// A save that left something out (a video's weak segments, by rules with no
// condition) says so beside its files, plainly, not in the failure colour,
// and goes as a save does: it isn't kept, so a done note replaces it and Esc
// has nothing to dismiss.
TEST(ExportIndicator, ASavesNoteOfWhatItLeftOutFadesAsTheSaveDoes) {
    ExportIndicator indicator;
    indicator.show();
    indicator.show_outcome({{"Y:/out/a.zip"}, {}, {}, "a.mkv's weak segments weren't exported."});
    EXPECT_FALSE(indicator.failed());
    EXPECT_TRUE(indicator.text().contains("Saved a.zip"));
    EXPECT_TRUE(indicator.text().contains("weak segments weren't exported."));
    EXPECT_FALSE(indicator.text().contains(theme::color("failed").name()));
    QTest::keyClick(indicator.findChild<QLabel*>(), Qt::Key_Escape);
    EXPECT_TRUE(indicator.isVisible());  // not kept: nothing for Esc to dismiss
    indicator.show_note("Settings saved.");
    EXPECT_FALSE(indicator.text().contains("Saved a.zip"));
}

// A long line (a path, a long translation) is cut, all of it in the tooltip:
// the indicator shares the window's status line, which it must never widen
// (issue #262).
TEST(ExportIndicator, ALongLineIsCutRatherThanWidenTheWindow) {
    ExportIndicator indicator;
    indicator.show();
    auto* line = indicator.findChild<QLabel*>();
    ASSERT_NE(line, nullptr);
    const int widest = line->fontMetrics().averageCharWidth() * 130;  // 90 for the text, the rest its words
    const QString long_note = "Graphs exported to Y:/" + QString(400, 'x');
    indicator.show_note(long_note, ExportIndicator::Note::kept);
    EXPECT_LT(indicator.sizeHint().width(), widest);
    EXPECT_TRUE(line->toolTip().contains(long_note));
    EXPECT_EQ(indicator.accessibleName(), long_note);  // said whole to a screen reader
    indicator.show_outcome({{"Y:/" + QString(400, 'y') + ".json"}, {}, {}});
    EXPECT_LT(indicator.sizeHint().width(), widest);
    indicator.show_outcome({{}, "Could not write " + QString(400, 'z'), "all of it"});
    EXPECT_LT(indicator.sizeHint().width(), widest);
    // Gone, it keeps its height (the status line doesn't move) but gives its
    // width back to the line on the left, which a run's progress needs.
    indicator.show_note(long_note, ExportIndicator::Note::kept);
    const int height = indicator.sizeHint().height();
    indicator.dismiss_note(long_note);
    EXPECT_EQ(indicator.sizeHint().width(), 0);
    EXPECT_EQ(indicator.sizeHint().height(), height);
}

// A write queued with what to call when it is done calls it on the window's
// thread, with the error where it failed, and not write_failed then.
TEST(ExportIndicator, AWriteSaysHowItWent) {
    FileWrites writes(test_session().writes());
    int failed_signals = 0;
    QObject::connect(&writes, &FileWrites::write_failed, [&failed_signals] { ++failed_signals; });
    std::vector<QString> errors;
    writes.submit("ok", [] {}, [&errors](const QString& error) { errors.push_back(error); });
    writes.submit("fails", [] { throw std::runtime_error("disk full"); },
                  [&errors](const QString& error) { errors.push_back(error); });
    ASSERT_TRUE(writes.wait_until_idle(std::chrono::seconds(10)));
    QCoreApplication::sendPostedEvents();
    ASSERT_EQ(errors.size(), 2U);
    EXPECT_TRUE(errors[0].isEmpty());
    EXPECT_EQ(errors[1].toStdString(), "disk full");
    EXPECT_EQ(failed_signals, 0);
}

}  // namespace
}  // namespace vml::app
