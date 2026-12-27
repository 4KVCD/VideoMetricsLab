// The exports' writing side (exports.h): what it refuses before any dialog,
// said on the indicator, and an export with nothing to hold.
#include "exports.h"

#include <QCoreApplication>
#include <QDir>
#include <QFile>
#include <QTemporaryDir>
#include <QTest>
#include <QThread>
#include <QTimer>
#include <gtest/gtest.h>

#include <atomic>
#include <functional>
#include <memory>
#include <utility>
#include <vector>

#include "bitrate_panel.h"
#include "dialogs.h"
#include "export_queue.h"
#include "fake_hosts.h"
#include "graph_bundle.h"
#include "series_colors.h"
#include "window_helpers.h"
#include "file_writes.h"
#include "test_session.h"
#include "theme.h"
#include "vml/results.h"
#include "vml/settings.h"

namespace vml::app {
namespace {

// Exports over fake dialogs that count the Save dialogs asked, and a queue
// that counts the graph exports handed to it. With `reading`, what waits for
// the files' bitrate is held in `held` until the test runs it.
struct ExportsUnderTest {
    Settings settings;
    Dialogs dialogs;
    FileWrites writes{test_session().writes()};
    ExportIndicator indicator;
    int save_dialogs = 0;
    int queued = 0;
    bool reading = false;
    std::function<void()> held;
    Exports exports{{settings, dialogs, writes, indicator, [this](PendingBundle) { ++queued; }, {},
                     [this](std::vector<std::filesystem::path>, std::function<void()> then) {
                         if (!reading) {
                             then();
                             return false;
                         }
                         held = std::move(then);
                         return true;
                     }}};

    ExportsUnderTest() {
        dialogs.save_file = [this](const QString&, const QString&, const QString&) {
            ++save_dialogs;
            return QString();  // Cancel
        };
    }
};

// A test video of `reference`, as an Export menu's item: scored with PSNR
// (frame 1 below 35) where `scored`.
ExportItem item_of(const char* video, const char* reference, bool scored = false) {
    auto result = std::make_shared<ComparisonResult>();
    result->source = reference;
    result->distorted = video;
    result->fps = 24.0;
    if (scored) {
        result->metric_results.add(
            FrameMetricResult{"psnr", {0, 1, 2}, {0.0, 1 / 24.0, 2 / 24.0}, {40.0F, 30.0F, 40.0F}, {}});
    }
    return {{result, video, video}, reference};
}

// The note said with the files where the weak segments took the starting
// condition (KI-34), as the command line's --segments saved says it.
const char* const starting_note = "weak segments use psnr&lt;35, Worst Frames' default";

// A results document with nothing in it, as an export prepares it.
MakeDocument empty_document(SummaryReadings) {
    return [] { return nlohmann::ordered_json::object(); };
}

// Nothing scored: no metric to find weak segments by.
TEST(Exports, WeakSegmentsReportOfNothingScoredIsRefusedBeforeAnyDialog) {
    ExportsUnderTest test;
    test.exports.export_as(SavedResultsPanel::Export::segments, {{item_of("Y:/a.mkv", "Y:/ref.mkv")}, {}, {}});
    EXPECT_EQ(test.save_dialogs, 0);
    EXPECT_TRUE(test.indicator.failed());
    EXPECT_TRUE(test.indicator.text().contains("scored"));
}

// KI-34: the Export menu's weak segments report, by a profile with no
// condition (the default one has none), was refused; the command line's
// --segments saved takes the starting condition. Now the report takes it
// too, and says so plainly beside "Saved", fading.
TEST(Exports, WeakSegmentsReportWithoutConditionsTakesTheStartingCondition) {
    ExportsUnderTest test;
    test.indicator.show();
    QTemporaryDir folder;
    const QString path = folder.filePath(QStringLiteral("report.json"));
    test.dialogs.save_file = [&test, &path](const QString&, const QString&, const QString&) {
        ++test.save_dialogs;
        return path;
    };
    test.exports.export_as(SavedResultsPanel::Export::segments,
                           {{item_of("Y:/a.mkv", "Y:/ref.mkv", true)}, {}, SegmentRules{}});
    EXPECT_EQ(test.save_dialogs, 1);
    EXPECT_TRUE(QTest::qWaitFor([&test] { return test.indicator.text().contains("Saved"); }));
    EXPECT_FALSE(test.indicator.failed());
    EXPECT_TRUE(test.indicator.text().contains(starting_note)) << test.indicator.text().toStdString();
    EXPECT_FALSE(test.indicator.text().contains(theme::color("failed").name()));
    QFile file(path);
    ASSERT_TRUE(file.open(QIODevice::ReadOnly));
    const nlohmann::json report = nlohmann::json::parse(file.readAll().toStdString());
    EXPECT_EQ(report["conditions"], nlohmann::json::array({"psnr<35"}));
}

TEST(Exports, GraphsOfTwoReferencesAreRefusedBeforeAnyDialog) {
    ExportsUnderTest test;
    test.exports.export_as(SavedResultsPanel::Export::graphs,
                           {{item_of("Y:/a.mkv", "Y:/ref.mkv"), item_of("Y:/b.mkv", "Y:/other.mkv")}, {}, {}});
    EXPECT_EQ(test.save_dialogs, 0);
    EXPECT_EQ(test.queued, 0);
    EXPECT_TRUE(test.indicator.failed());
}

// An export with nothing to hold: the after-run export says nothing, the
// user's own says why.
TEST(Exports, NothingToExportIsSaidOnlyWhenTheUserAsked) {
    ExportsUnderTest test;
    test.exports.save({}, std::nullopt, /*automatic=*/true);
    EXPECT_FALSE(test.indicator.failed());
    EXPECT_EQ(test.save_dialogs, 0);
    test.exports.save({}, std::nullopt);
    EXPECT_TRUE(test.indicator.failed());
    EXPECT_TRUE(test.indicator.text().contains("Nothing"));
    EXPECT_EQ(test.save_dialogs, 0);
}

// KI-34: Weak segments alone ticked in Exports include, by a profile with
// no condition (the default one has none). The Export button was refused and
// the after-run export wrote nothing; now both write them by the starting
// condition, as the command line does, and say so plainly, fading; nothing
// in the failure colour.
TEST(Exports, WeakSegmentsWithoutConditionsTakeTheStartingConditionWithAPlainNote) {
    ExportsUnderTest test;
    test.settings.export_items = {"weak_segments"};
    test.settings.export_formats = {"json"};
    test.settings.export_zip = false;
    test.indicator.show();
    const ExportItem video = item_of("Y:/a.mkv", "Y:/ref.mkv", true);
    const auto plan = [&test, &video] {
        return test.exports.plan({video.video}, video.reference, empty_document, SegmentRules{}, false,
                                 QStringLiteral("a"));
    };
    Exports::Plan planned = plan();
    ASSERT_EQ(planned.files.size(), 1U);
    EXPECT_TRUE(planned.files[0].first.ends_with(".psnr.segments.json")) << planned.files[0].first;
    QTemporaryDir folder;
    test.exports.save(std::move(planned), path_of(folder.path()));
    EXPECT_TRUE(QTest::qWaitFor([&test] { return test.indicator.text().contains("Saved"); }));
    EXPECT_FALSE(test.indicator.failed());
    EXPECT_TRUE(test.indicator.text().contains(starting_note)) << test.indicator.text().toStdString();
    EXPECT_FALSE(test.indicator.text().contains(theme::color("failed").name()));

    test.exports.save(plan(), path_of(folder.path()), /*automatic=*/true);
    EXPECT_TRUE(QTest::qWaitFor([&folder] { return QDir(folder.path()).entryList(QDir::Files).size() == 2; }));
    EXPECT_TRUE(QTest::qWaitFor([&test] { return !test.indicator.text().contains("Saved"); }));
    EXPECT_FALSE(test.indicator.failed());
    EXPECT_TRUE(test.indicator.text().contains(starting_note)) << test.indicator.text().toStdString();
}

// PR #425: an export of results waiting for its files' bitrate was made at
// the click and again once it was read, seconds each for many saved results.
// It is prepared once the bitrate is read and made once, as it is written,
// off the window's thread.
TEST(Exports, ResultsWaitingForTheirBitrateAreMadeOnce) {
    ExportsUnderTest test;
    test.reading = true;
    test.settings.export_items = {"results"};
    test.settings.export_formats = {"json"};
    test.settings.export_zip = false;
    const ExportItem video = item_of("Y:/a.mkv", "Y:/ref.mkv", true);
    int prepared = 0;
    std::atomic<int> made = 0;
    std::atomic<bool> made_on_window = false;
    Exports::Plan planned = test.exports.plan(
        {video.video}, video.reference,
        [&](SummaryReadings) {
            ++prepared;
            return MakeDocument([&] {
                ++made;
                made_on_window = QThread::currentThread() == QCoreApplication::instance()->thread();
                return nlohmann::ordered_json::object();
            });
        },
        SegmentRules{}, false, QStringLiteral("a"));
    QTemporaryDir folder;
    test.exports.save(std::move(planned), path_of(folder.path()));
    ASSERT_TRUE(test.held);
    EXPECT_EQ(prepared, 0);
    std::exchange(test.held, {})();  // the bitrate is read
    EXPECT_TRUE(QTest::qWaitFor([&folder] { return QDir(folder.path()).entryList(QDir::Files).size() == 1; }));
    EXPECT_EQ(prepared, 1);
    EXPECT_EQ(made, 1);
    EXPECT_FALSE(made_on_window);
}

// A quick save that waited for its files' bitrate said "Saving..." meanwhile;
// with every Quick saves format unticked before the bitrate was read, it
// saves nothing, and "Saving..." goes rather than stays until the next export.
TEST(Exports, AQuickSaveLeftWithNothingToSaveSaysItIsOver) {
    ExportsUnderTest test;
    test.reading = true;
    test.settings.quick_save_formats = {"json"};
    test.dialogs.export_folder = [] { return QStringLiteral("Y:/exports"); };
    test.exports.quick_save_results(empty_document, {path_of("Y:/a.mkv")}, QStringLiteral("a"));
    ASSERT_TRUE(test.held);
    EXPECT_TRUE(test.indicator.isVisible());
    EXPECT_TRUE(test.indicator.text().contains("Saving"));
    test.settings.quick_save_formats.clear();
    std::exchange(test.held, {})();  // the bitrate is read
    EXPECT_FALSE(test.indicator.isVisible());
}

// A graph export that lacks a video's bitrate graph says so once written:
// beside "Saved" for an export the user asked for, fading with it; alone
// and kept until clicked after a run's (quiet) export, which nobody watches.
TEST(Exports, WhatAnExportLacksIsSaidWithItsOutcomeAndKeptAfterARun) {
    ExportsUnderTest test;
    test.indicator.show();
    const QString lacking =
        "Graphs exported to a.zip, without a bitrate graph for b.mkv: their bitrate couldn't be read.";
    const auto written = [] { return QStringList{"Y:/out/a.zip"}; };
    test.exports.submit("export a.zip", written, false, {}, lacking);
    EXPECT_TRUE(QTest::qWaitFor([&test] { return test.indicator.text().contains("Saved a.zip"); }));
    EXPECT_TRUE(test.indicator.text().contains("without a bitrate graph")) << test.indicator.text().toStdString();
    test.indicator.show_note("Settings saved.");
    EXPECT_FALSE(test.indicator.text().contains("without a bitrate graph"));  // went with "Saved"

    test.exports.submit("export a.zip", written, true, "a note", lacking);
    EXPECT_TRUE(QTest::qWaitFor([&test] { return test.indicator.text().contains("without a bitrate graph"); }));
    EXPECT_TRUE(test.indicator.text().contains("a note"));
    EXPECT_FALSE(test.indicator.text().contains("Saved"));
    test.indicator.show_note("Settings saved.");
    EXPECT_TRUE(test.indicator.text().contains("without a bitrate graph"));  // kept until clicked
    test.indicator.dismiss_note("a note " + QString(QChar(0x00B7)) + " " + lacking);
    EXPECT_FALSE(test.indicator.isVisible());
}

// The after-run export end to end, from the graph export's queue to the
// tab bar: a saved comparison whose bitrate was not saved (nothing to read)
// is exported with its graphs quietly, as after a run, and what its graphs
// lack is said alone once the archive is written, kept until clicked. Its
// results are prepared once, then made off the window's thread.
// (The window wires the queue's submit to Exports::submit as here.)
TEST(Exports, TheAfterRunExportKeepsWhatItsGraphsLackUntilClicked) {
    ExportsUnderTest test;
    test.indicator.show();
    VideoColors colors;
    FakeExports chart_exports;
    FakeBitrateHost bitrate_host;
    BitratePanel bitrate(&colors, test_session().work(), chart_exports, bitrate_host);
    bool quiet = false;
    ExportQueue queue({
        .parent = nullptr,
        .bitrate = bitrate,
        .style = [&colors] { return BundleStyle{&colors, theme::chart_colours(false), {320, 120}}; },
        .submit = [&test, &quiet](const QString& description, std::function<QStringList()> write, bool automatic,
                                  const QString& note, const QString& lacking) {
            quiet = automatic;
            test.exports.submit(description, std::move(write), automatic, note, lacking);
        },
        .show_saving = [](const QString&) {},
        .go_on_saving = [] {},
    });
    const ExportItem video = item_of("a.mkv", "ref.mkv", true);
    QTemporaryDir folder;
    ASSERT_TRUE(folder.isValid());
    PendingBundle bundle;
    bundle.videos = {video.video};
    bundle.reference = video.reference;
    bundle.output.destination = path_of(folder.path()) / "a - VideoMetricsLab.zip";
    bundle.automatic = true;
    bundle.output.numbered = true;
    bundle.saved_bitrate = {{video.reference, std::nullopt}, {video.video.path, std::nullopt}};
    int prepared = 0;
    std::atomic<bool> made_on_window = true;  // until made
    bundle.prepare = [&] {
        ++prepared;
        return MakeFiles([&made_on_window] {
            made_on_window = QThread::currentThread() == QCoreApplication::instance()->thread();
            return MadeFiles{{{"a - results.json", "{}"}}, {}};
        });
    };
    queue.queue(std::move(bundle));
    EXPECT_TRUE(QTest::qWaitFor([&test] { return test.indicator.text().contains("without a bitrate graph"); }));
    EXPECT_TRUE(quiet);
    // The whole note (the line shown is cut to a width of average characters, which some fonts reach first).
    EXPECT_TRUE(test.indicator.accessibleName().contains("ref.mkv, a.mkv"))
        << test.indicator.accessibleName().toStdString();
    EXPECT_FALSE(test.indicator.text().contains("Saved"));  // quiet: no "Saved"
    EXPECT_TRUE(QFile::exists(folder.filePath("a - VideoMetricsLab.zip")));
    EXPECT_EQ(prepared, 1);
    EXPECT_FALSE(made_on_window);
    test.indicator.show_note("Settings saved.");
    EXPECT_TRUE(test.indicator.text().contains("without a bitrate graph"));  // kept until clicked
}

// A graph export leaves the window its turns: its pictures are drawn one at
// each turn of the event loop, as the window closes too.
TEST(Exports, GraphsAreDrawnOneATurnAndFinishedAsTheWindowCloses) {
    VideoColors colors;
    FakeExports chart_exports;
    FakeBitrateHost bitrate_host;
    BitratePanel bitrate(&colors, test_session().work(), chart_exports, bitrate_host);
    int written = 0;
    ExportQueue queue({
        .parent = nullptr,
        .bitrate = bitrate,
        .style = [&colors] { return BundleStyle{&colors, theme::chart_colours(false), {200, 120}}; },
        .submit = [&written](const QString&, std::function<QStringList()>, bool, const QString&,
                             const QString&) { ++written; },
        .show_saving = [](const QString&) {},
        .go_on_saving = [] {},
    });
    const auto graphs_of = [](const std::vector<const char*>& videos) {
        PendingBundle bundle;
        for (const char* path : videos) {
            bundle.videos.push_back(item_of(path, "ref.mkv", true).video);
            bundle.saved_bitrate[path] = std::nullopt;
        }
        bundle.reference = "ref.mkv";
        bundle.saved_bitrate["ref.mkv"] = std::nullopt;
        bundle.together = false;
        return bundle;
    };
    queue.queue(graphs_of({"a.mkv", "b.mkv"}));
    EXPECT_EQ(written, 0);
    int turns = 0;  // of the window's own, until the export is written
    QTimer others;
    QObject::connect(&others, &QTimer::timeout, [&turns, &written] { turns += written == 0 ? 1 : 0; });
    others.start(0);
    EXPECT_TRUE(QTest::qWaitFor([&written] { return written == 1; }));
    EXPECT_GE(turns, 1);  // between the two

    queue.queue(graphs_of({"a.mkv"}));
    queue.write_ready(true);
    EXPECT_EQ(written, 1);  // nor drawn while the window starts to close
    EXPECT_TRUE(queue.drawing());
    EXPECT_TRUE(QTest::qWaitFor([&queue] { return !queue.drawing(); }));
    EXPECT_EQ(written, 2);
}

}  // namespace
}  // namespace vml::app
