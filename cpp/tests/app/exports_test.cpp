// The exports' writing side (exports.h): what it refuses before any dialog,
// said on the indicator, and an export with nothing to hold.
#include "exports.h"

#include <gtest/gtest.h>

#include <memory>
#include <vector>

#include "dialogs.h"
#include "file_writes.h"
#include "test_session.h"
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

}  // namespace
}  // namespace vml::app
