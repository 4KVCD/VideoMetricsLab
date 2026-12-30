// The exports' writing side (exports.h): what it refuses before any dialog,
// said on the indicator, and an export with nothing to hold.
#include "exports.h"

#include <QCoreApplication>
#include <QDir>
#include <QFile>
#include <QImage>
#include <QTemporaryDir>
#include <QThread>
#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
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
#include "test_status_row.h"
#include "test_zip.h"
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
    test_widgets::StatusRow status;
    ExportIndicator& indicator = status.indicator;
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

    bool finish_writes() {
        // Completion is posted before the writer goes idle. The timeout only guards a deadlock.
        if (!writes.wait_until_idle(std::chrono::seconds(10))) return false;
        QCoreApplication::sendPostedEvents(&writes, QEvent::MetaCall);
        return true;
    }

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

TEST(Exports, InvalidSelectionsAreRefusedBeforeAnyDialog) {
    using Export = SavedResultsPanel::Export;
    const auto refused = [](Export kind, std::vector<ExportItem> items, const char* reason) {
        SCOPED_TRACE(reason);
        ExportsUnderTest test;
        test.exports.export_as(kind, {std::move(items), {}, {}});
        EXPECT_EQ(test.save_dialogs, 0);
        EXPECT_EQ(test.queued, 0);
        EXPECT_TRUE(test.indicator.failed());
        EXPECT_TRUE(test.indicator.accessibleName().contains(reason));
    };
    const auto a = item_of("a.mkv", "ref.mkv");
    refused(Export::segments, {a}, "scored");
    refused(Export::graphs, {a, item_of("b.mkv", "other.mkv")}, "one reference");
}

TEST(Exports, NothingToExportIsSaidOnlyWhenTheUserAsked) {
    ExportsUnderTest test;
    test.exports.save({}, std::nullopt, /*automatic=*/true);
    EXPECT_FALSE(test.indicator.failed());
    EXPECT_FALSE(test.indicator.isVisible());
    test.exports.save({}, std::nullopt);
    EXPECT_TRUE(test.indicator.failed());
    EXPECT_TRUE(test.indicator.text().contains("Nothing"));
    EXPECT_EQ(test.save_dialogs, 0);
}

// KI-34. The menu writes a report, the Export button and automatic save write individual files.
TEST(Exports, WeakSegmentsWithoutConditionsUseTheSameDipAndPlainNote) {
    QTemporaryDir folder;
    ASSERT_TRUE(folder.isValid());
    ExportsUnderTest test;
    test.settings.export_items = {"weak_segments"};
    test.settings.export_formats = {"json"};
    test.settings.export_zip = false;
    const auto video = item_of("a", "ref.mkv", true);
    test.dialogs.save_file = [&](const QString&, const QString& suggested, const QString&) {
        ++test.save_dialogs;
        EXPECT_EQ(suggested, "ref - weak segments.psnr.segments.json");
        return folder.filePath("report.json");
    };
    const auto check = [&](const QString& name, bool report, bool automatic) {
        SCOPED_TRACE(name.toStdString());
        ASSERT_TRUE(test.finish_writes());
        EXPECT_EQ(test.save_dialogs, 1);
        EXPECT_FALSE(test.indicator.failed());
        EXPECT_EQ(test.indicator.text().contains("Saved"), !automatic);
        EXPECT_TRUE(test.indicator.text().contains(starting_note)) << test.indicator.text().toStdString();
        EXPECT_FALSE(test.indicator.text().contains(theme::color("failed").name()));
        QFile file(folder.filePath(name));
        ASSERT_TRUE(file.open(QIODevice::ReadOnly));
        const auto json = nlohmann::json::parse(file.readAll().toStdString());
        EXPECT_EQ(json.at("conditions"), nlohmann::json::array({"psnr<35"}));
        const auto& segments = (report ? json.at("videos").at(0) : json).at("segments");
        ASSERT_EQ(segments.size(), 1U);
        EXPECT_EQ(segments.at(0).at("first_frame"), 1);
        EXPECT_EQ(segments.at(0).at("last_frame"), 1);
        EXPECT_EQ(segments.at(0).at("metrics").at("psnr").at("min"), 30);
    };
    test.exports.export_as(SavedResultsPanel::Export::segments, {{video}, {}, {}});
    check("report.json", true, false);
    for (bool automatic : {false, true}) {
        auto plan = test.exports.plan({video.video}, video.reference, empty_document, {}, false, "a");
        ASSERT_EQ(plan.files.size(), 1U);
        EXPECT_EQ(plan.files[0].first, "a.psnr.segments.json");
        test.exports.save(std::move(plan), path_of(folder.path()), automatic);
        check(automatic ? "a.psnr.segments_2.json" : "a.psnr.segments.json", false, automatic);
    }
}

// PR #425: an export of results waiting for its files' bitrate was made at
// the click and again once it was read, seconds each for many saved results.
// It is prepared once the bitrate is read and made once, as it is written,
// off the window's thread.
TEST(Exports, ResultsWaitingForTheirBitrateAreMadeOnce) {
    QTemporaryDir folder;
    ASSERT_TRUE(folder.isValid());
    int prepared = 0;
    std::atomic<int> made = 0;
    std::atomic<bool> made_on_window = false;
    ExportsUnderTest test;
    test.reading = true;
    test.settings.export_items = {"results"};
    test.settings.export_formats = {"json"};
    test.settings.export_zip = false;
    const ExportItem video = item_of("Y:/a.mkv", "Y:/ref.mkv", true);
    Exports::Plan planned = test.exports.plan(
        {video.video}, video.reference,
        [&](SummaryReadings) {
            ++prepared;
            return MakeDocument([&] {
                ++made;
                made_on_window = QThread::currentThread() == QCoreApplication::instance()->thread();
                return nlohmann::ordered_json{{"test", "a.mkv"}};
            });
        },
        SegmentRules{}, false, QStringLiteral("a"));
    test.exports.save(std::move(planned), path_of(folder.path()));
    ASSERT_TRUE(test.held);
    EXPECT_EQ(prepared, 0);
    std::exchange(test.held, {})();  // the bitrate is read
    ASSERT_TRUE(test.finish_writes());
    EXPECT_FALSE(test.indicator.failed());
    ASSERT_EQ(QDir(folder.path()).entryList(QDir::Files), QStringList{"a - results.json"});
    QFile file(folder.filePath("a - results.json"));
    ASSERT_TRUE(file.open(QIODevice::ReadOnly));
    EXPECT_EQ(nlohmann::json::parse(file.readAll().toStdString()).at("test"), "a.mkv");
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
    ASSERT_TRUE(test.finish_writes());
    EXPECT_TRUE(test.indicator.text().contains("Saved a.zip"));
    EXPECT_TRUE(test.indicator.text().contains("without a bitrate graph")) << test.indicator.text().toStdString();
    test.indicator.show_note("Settings saved.");
    EXPECT_FALSE(test.indicator.text().contains("without a bitrate graph"));  // went with "Saved"

    test.exports.submit("export a.zip", written, true, "a note", lacking);
    ASSERT_TRUE(test.finish_writes());
    EXPECT_TRUE(test.indicator.text().contains("without a bitrate graph"));
    EXPECT_TRUE(test.indicator.text().contains("a note"));
    EXPECT_FALSE(test.indicator.text().contains("Saved"));
    test.indicator.show_note("Settings saved.");
    EXPECT_TRUE(test.indicator.text().contains("without a bitrate graph"));  // kept until clicked
    test.indicator.dismiss_note("a note " + QString(QChar(0x00B7)) + " " + lacking);
    EXPECT_FALSE(test.indicator.isVisible());
}

struct QueueHost {
    VideoColors colors;
    FakeExports exports;
    FakeBitrateHost bitrate_host;
    BitratePanel bitrate{&colors, test_session().work(), exports, bitrate_host};
    int notices = 0;

    ExportQueue::Window window(QSize size, decltype(ExportQueue::Window::submit) submit) {
        return {.parent = nullptr,
                .bitrate = bitrate,
                .style = [this, size] { return BundleStyle{&colors, exports.export_colours(), size}; },
                .submit = std::move(submit),
                .show_saving = [this](const QString&) { ++notices; },
                .resume_saving = [] {}};
    }
};

TEST(Exports, AutomaticExportQueuedDuringPreparationDoesNotOvertakeTheManualOne) {
    QueueHost host;
    std::vector<std::pair<QString, bool>> written;
    ExportQueue queue(host.window({320, 120}, [&](const QString&, std::function<QStringList()>, bool quiet,
                                                  const QString& note, const QString&) {
        written.emplace_back(note, quiet);
    }));
    PendingBundle manual;
    manual.note = "manual";
    manual.prepare = [&] {
        PendingBundle next;
        next.automatic = true;
        next.note = "automatic";
        queue.queue(std::move(next));
        return MakeFiles{[] { return MadeFiles{}; }};
    };
    queue.queue(std::move(manual));
    EXPECT_EQ(written, (std::vector<std::pair<QString, bool>>{{"manual", false}, {"automatic", true}}));
    EXPECT_EQ(host.notices, 1);
    EXPECT_FALSE(queue.saving());
}

// The after-run export end to end, from the graph export's queue to the
// tab bar: a saved comparison whose bitrate was not saved (nothing to read)
// is exported with its graphs quietly, as after a run, and what its graphs
// lack is said alone once the archive is written, kept until clicked. Its
// results are prepared once, then made off the window's thread.
// (The window wires the queue's submit to Exports::submit as here.)
TEST(Exports, TheAfterRunExportKeepsWhatItsGraphsLackUntilClicked) {
    QTemporaryDir folder;
    ASSERT_TRUE(folder.isValid());
    int prepared = 0;
    std::atomic<bool> made_on_window = true;  // until made
    ExportsUnderTest test;
    test.indicator.show();
    QueueHost host;
    int submissions = 0;
    ExportQueue queue(host.window({320, 120}, [&](const QString& description, std::function<QStringList()> write,
                                                  bool automatic, const QString& note, const QString& lacking) {
        ++submissions;
        EXPECT_TRUE(automatic);
        test.exports.submit(description, std::move(write), automatic, note, lacking);
    }));
    const ExportItem video = item_of("a.mkv", "ref.mkv", true);
    PendingBundle bundle;
    bundle.videos = {video.video};
    bundle.reference = video.reference;
    bundle.output.destination = path_of(folder.path()) / "a - VideoMetricsLab.zip";
    bundle.automatic = true;
    bundle.output.numbered = true;
    bundle.saved_bitrate = {{video.reference, std::nullopt}, {video.video.path, std::nullopt}};
    bundle.prepare = [&] {
        ++prepared;
        return MakeFiles([&made_on_window] {
            made_on_window = QThread::currentThread() == QCoreApplication::instance()->thread();
            return MadeFiles{{{"a - results.json", R"({"video":"a.mkv","frames":3})"}}, {}};
        });
    };
    queue.queue(std::move(bundle));
    ASSERT_TRUE(queue.drawing());
    EXPECT_EQ(submissions, 0);
    QCoreApplication::sendPostedEvents(&queue, QEvent::MetaCall);
    EXPECT_FALSE(queue.drawing());
    ASSERT_EQ(submissions, 1);
    ASSERT_TRUE(test.finish_writes());
    EXPECT_TRUE(test.indicator.text().contains("without a bitrate graph"));
    // The whole note (the line shown is cut to a width of average characters, which some fonts reach first).
    EXPECT_TRUE(test.indicator.accessibleName().contains("ref.mkv, a.mkv"))
        << test.indicator.accessibleName().toStdString();
    EXPECT_FALSE(test.indicator.text().contains("Saved"));  // quiet: no "Saved"
    QFile archive(folder.filePath("a - VideoMetricsLab.zip"));
    ASSERT_TRUE(archive.open(QIODevice::ReadOnly));
    const auto files = test::read_zip(archive.readAll().toStdString());
    ASSERT_EQ(files.size(), 2U);
    EXPECT_EQ(files.at("a - results.json").bytes, R"({"video":"a.mkv","frames":3})");
    const auto& png = files.at("a.mkv - PSNR.png").bytes;
    const auto graph = QImage::fromData(QByteArray::fromStdString(png), "PNG");
    ASSERT_FALSE(graph.isNull());
    EXPECT_GE(graph.width(), 320);
    EXPECT_GE(graph.height(), 120);
    // Titles and margins depend on the active font. Reject a blank image at any scale.
    const auto background = graph.pixelColor(0, 0);
    const auto has_ink = [&] {
        for (int y = 0; y < graph.height(); ++y) {
            for (int x = 0; x < graph.width(); ++x) {
                const auto color = graph.pixelColor(x, y);
                if (color.alpha() && qAbs(qGray(color.rgb()) - qGray(background.rgb())) > 40) return true;
            }
        }
        return false;
    };
    EXPECT_TRUE(has_ink());
    EXPECT_EQ(prepared, 1);
    EXPECT_FALSE(made_on_window);
    test.indicator.show_note("Settings saved.");
    EXPECT_TRUE(test.indicator.text().contains("without a bitrate graph"));  // kept until clicked
}

// A graph export leaves the window its turns: its pictures are drawn one at
// each turn of the event loop, as the window closes too.
TEST(Exports, GraphsAreDrawnOneATurnAndFinishedAsTheWindowCloses) {
    QueueHost host;
    QStringList written;
    ExportQueue queue(host.window({200, 120}, [&](const QString&, std::function<QStringList()>, bool,
                                                  const QString& note, const QString&) {
        written.append(note);
    }));
    const auto graphs_of = [](const QString& note, const std::vector<const char*>& videos) {
        PendingBundle bundle;
        bundle.note = note;
        for (const char* path : videos) {
            bundle.videos.push_back(item_of(path, "ref.mkv", true).video);
            bundle.saved_bitrate[path] = std::nullopt;
        }
        bundle.reference = "ref.mkv";
        bundle.saved_bitrate["ref.mkv"] = std::nullopt;
        bundle.together = false;
        return bundle;
    };
    queue.queue(graphs_of("pair", {"a.mkv", "b.mkv"}));
    EXPECT_TRUE(written.isEmpty());
    // One PSNR graph per video. Deliver just the queued turn, leaving any
    // follow-up posted during the draw for the next turn.
    ASSERT_TRUE(queue.drawing());
    QCoreApplication::sendPostedEvents(&queue, QEvent::MetaCall);
    EXPECT_TRUE(written.isEmpty());
    ASSERT_TRUE(queue.drawing());
    QCoreApplication::sendPostedEvents(&queue, QEvent::MetaCall);
    EXPECT_FALSE(queue.drawing());
    EXPECT_EQ(written, QStringList{"pair"});

    queue.queue(graphs_of("closing", {"a.mkv"}));
    queue.write_ready(true);
    EXPECT_EQ(written, QStringList{"pair"});  // nor drawn while the window starts to close
    EXPECT_TRUE(queue.drawing());
    QCoreApplication::sendPostedEvents(&queue, QEvent::MetaCall);
    EXPECT_FALSE(queue.drawing());
    EXPECT_EQ(written, (QStringList{"pair", "closing"}));
}

}  // namespace
}  // namespace vml::app
