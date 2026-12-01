// The exports' writing side (exports.h): what it refuses before any dialog,
// said on the indicator, and an export with nothing to hold.
#include "exports.h"

#include <QDir>
#include <QFile>
#include <QTemporaryDir>
#include <QTest>
#include <gtest/gtest.h>

#include <memory>
#include <vector>

#include "dialogs.h"
#include "window_helpers.h"
#include "file_writes.h"
#include "test_session.h"
#include "theme.h"
#include "vml/results.h"
#include "vml/settings.h"

namespace vml::app {
namespace {

// Exports over fake dialogs that count the Save dialogs asked, and a queue
// that counts the graph exports handed to it.
struct ExportsUnderTest {
    Settings settings;
    Dialogs dialogs;
    FileWrites writes{test_session().writes()};
    ExportIndicator indicator;
    int save_dialogs = 0;
    int queued = 0;
    Exports exports{{settings, dialogs, writes, indicator, [this](PendingBundle) { ++queued; }}};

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
        return test.exports.plan({video.video}, video.reference, [] { return nlohmann::ordered_json::object(); },
                                 SegmentRules{}, false, QStringLiteral("a"));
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

}  // namespace
}  // namespace vml::app
