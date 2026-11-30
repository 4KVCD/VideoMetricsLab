// The exports' writing side (exports.h): what it refuses before any dialog,
// said on the indicator, and an export with nothing to hold.
#include "exports.h"

#include <QDir>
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

// A test video of `reference`, as an Export menu's item.
ExportItem item_of(const char* video, const char* reference) {
    auto result = std::make_shared<ComparisonResult>();
    result->source = reference;
    result->distorted = video;
    return {{result, video, video}, reference};
}

TEST(Exports, WeakSegmentsWithoutConditionsAreRefusedBeforeAnyDialog) {
    ExportsUnderTest test;
    test.exports.export_as(SavedResultsPanel::Export::segments, {{item_of("Y:/a.mkv", "Y:/ref.mkv")}, {}, {}});
    EXPECT_EQ(test.save_dialogs, 0);
    EXPECT_TRUE(test.indicator.failed());
    EXPECT_TRUE(test.indicator.text().contains("no conditions"));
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

// Weak segments ticked in Exports include, by a profile with no condition
// (the default one has none): the other files are written, and the note of
// the weak segments left out is said plainly, fading, by the Export button
// and after a run alike; nothing in the failure colour.
TEST(Exports, WeakSegmentsWithoutConditionsAreLeftOutWithAPlainNote) {
    ExportsUnderTest test;
    test.settings.export_items = {"results", "weak_segments"};
    test.settings.export_formats = {"json"};
    test.settings.export_zip = false;
    test.indicator.show();
    const ExportItem video = item_of("Y:/a.mkv", "Y:/ref.mkv");
    const auto plan = [&test, &video] {
        return test.exports.plan({video.video}, video.reference, [] { return nlohmann::ordered_json::object(); },
                                 SegmentRules{}, false, QStringLiteral("a"));
    };
    Exports::Plan planned = plan();
    ASSERT_EQ(planned.files.size(), 1U);
    EXPECT_EQ(planned.files[0].first, "a - results.json");
    QTemporaryDir folder;
    test.exports.save(std::move(planned), path_of(folder.path()));
    EXPECT_TRUE(QTest::qWaitFor([&test] { return test.indicator.text().contains("Saved"); }));
    EXPECT_FALSE(test.indicator.failed());
    EXPECT_TRUE(test.indicator.text().contains("weak segments weren't exported"));
    EXPECT_FALSE(test.indicator.text().contains(theme::color("failed").name()));

    test.exports.save(plan(), path_of(folder.path()), /*automatic=*/true);
    EXPECT_TRUE(QTest::qWaitFor([&folder] { return QDir(folder.path()).entryList(QDir::Files).size() == 2; }));
    EXPECT_TRUE(QTest::qWaitFor([&test] { return !test.indicator.text().contains("Saved"); }));
    EXPECT_FALSE(test.indicator.failed());
    EXPECT_TRUE(test.indicator.text().contains("weak segments weren't exported"));
}

// Weak segments alone ticked, with no condition: nothing to write. The
// user's Export is refused, saying why; after a run, the why is said plainly
// (not as a failure).
TEST(Exports, WeakSegmentsAloneWithoutConditionsSayWhyPlainlyAfterARun) {
    ExportsUnderTest test;
    test.settings.export_items = {"weak_segments"};
    test.indicator.show();
    const ExportItem video = item_of("Y:/a.mkv", "Y:/ref.mkv");
    const auto plan = [&test, &video] {
        return test.exports.plan({video.video}, video.reference, [] { return nlohmann::ordered_json::object(); },
                                 SegmentRules{}, false, QStringLiteral("a.mkv"));
    };
    test.exports.save(plan(), std::nullopt, /*automatic=*/true);
    EXPECT_FALSE(test.indicator.failed());
    EXPECT_TRUE(test.indicator.text().contains("weak segments weren't exported"));
    test.exports.save(plan(), std::nullopt);
    EXPECT_TRUE(test.indicator.failed());
    EXPECT_TRUE(test.indicator.text().contains("Nothing"));
    EXPECT_EQ(test.save_dialogs, 0);
}

}  // namespace
}  // namespace vml::app
