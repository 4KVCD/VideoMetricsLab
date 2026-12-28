// Nested exports and repeated-file variants each retain their original order.
#include <gtest/gtest.h>

#include <optional>
#include <utility>
#include <vector>

#include "export_queue.h"
#include "fake_hosts.h"
#include "series_colors.h"
#include "test_data.h"
#include "test_session.h"
#include "video_compare_view.h"

namespace vml::app {
namespace {

TEST(Exports, AutomaticExportQueuedDuringPreparationDoesNotOvertakeTheManualOne) {
    VideoColors colors;
    FakeExports exports;
    FakeBitrateHost host;
    BitratePanel bitrate(&colors, test_session().work(), exports, host);
    std::vector<std::pair<QString, bool>> written;
    int notices = 0;
    ExportQueue queue({
        .parent = nullptr,
        .bitrate = bitrate,
        .style = [&] { return BundleStyle{&colors, exports.export_colours(), {320, 120}}; },
        .submit = [&](const QString&, std::function<QStringList()>, bool quiet, const QString& note,
                      const QString&) { written.emplace_back(note, quiet); },
        .show_saving = [&](const QString&) { ++notices; },
        .go_on_saving = [] {},
    });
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
    EXPECT_EQ(notices, 1);
    EXPECT_FALSE(queue.saving());
}

TEST(FrameCompare, ReorderingVariantsOfOneVideoCannotReuseOneDecoderTwice) {
    FrameComparison full;
    full.source_info = test::video(640, 360, "reference.mkv");
    full.distorted_info = test::video(640, 360, "encode.mkv");
    full.fps = 25;
    full.frame_count = 100;
    auto shorter = full;
    shorter.frame_count = 90;
    auto cropped = full;
    cropped.source_crop = CropBox{600, 360, 20, 0};
    // The presenter applies crops. A changed frame range requires its own decoder.
    const std::vector<FrameComparison> wanted{shorter, cropped, full, full};
    EXPECT_EQ(VideoCompareView::matched_pairs({full, shorter, full}, wanted),
              (std::vector<std::optional<int>>{1, 0, 2, std::nullopt}));
}

}  // namespace
}  // namespace vml::app
