// Repeated-file variants retain their original order.
#include <gtest/gtest.h>

#include <optional>
#include <vector>

#include "test_data.h"
#include "video_compare_view.h"

namespace vml::app {
namespace {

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
