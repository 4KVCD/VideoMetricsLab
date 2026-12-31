#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <utility>
#include <vector>

#include "structural_native.h"
#include "test_scopes.h"
#include "vml/bitrate.h"
#include "vml/weak_frames.h"

namespace vml {
namespace {

TEST(Structural, TenBitReferenceEdgesUseTheVisibleStudioRange) {
    // 3-SSIM gets its edge threshold from the reference. Compare a clipped
    // 8-bit reference with the same edges stored in padded 10-bit rows.
    constexpr int w = 72, h = 32, pitch = 79;
    std::vector<std::uint16_t> source(pitch * h, 1023);
    std::vector<std::uint8_t> clipped(w * h), shifted(w * h);
    for (int y = 0; y < h; ++y) {
        const auto level = [y](int x) {
            if (x < 13 + y / 3 || x > 66) return 0;
            if (x < 38) return 255;
            return 52 + (x + 3 * y) % 11;
        };
        for (int x = 0; x < w; ++x) {
            source[y * pitch + x] = static_cast<std::uint16_t>(4 * level(x));
            clipped[y * w + x] = static_cast<std::uint8_t>(std::clamp(level(x), 16, 235));
            shifted[y * w + x] = static_cast<std::uint8_t>(level(x - 2));
        }
    }
    const VideoColour colour{1, 1, 1, false};
    const std::vector<std::string> keys{"3ssim"};
    const auto options = structural_options(keys, colour, colour);
    std::array<StructuralYuv, 2> pair{};
    pair[0].data[0] = clipped.data();
    pair[1].data[0] = shifted.data();
    pair[0].pitch[0] = pair[1].pitch[0] = w;
    StructuralScratch scratch;
    const auto expected = structural_yuv420({true}, pair, w, h, scratch, true).three;
    EXPECT_LT(expected, .999);
    pair[0] = structural_picture(colour, true);
    FramePlanes planes{};
    planes[0] = {reinterpret_cast<const std::uint8_t*>(source.data()), 2 * pitch};
    point_at(pair[0], planes, options.luma_only());
    const auto field = structural_field(keys.front());
    ASSERT_NE(field, nullptr);
    EXPECT_NEAR(structural_yuv420(options, pair, w, h, scratch).*field, expected, 1e-5);
}

TEST(Structural, OnlyStandaloneThreeSsimCanDropChroma) {
    constexpr int w = 176, h = 176;  // Smallest picture for HDR MS-SSIM.
    const VideoColour pq{9, 16, 9, false};
    std::vector<std::uint8_t> y(w * h), u(w * h / 4, 80), v(w * h / 4, 176);
    for (int i = 0; i < w * h; ++i) y[i] = static_cast<std::uint8_t>(32 + i % 176);
    FramePlanes planes{};
    planes[0] = {y.data(), w};
    planes[1] = {u.data(), w / 2};
    planes[2] = {v.data(), w / 2};
    StructuralScratch scratch;
    const auto compare = [&](const StructuralOptions& options) {
        std::array pair{structural_picture(pq, false), structural_picture(pq, false)};
        auto test = planes;
        std::swap(test[1], test[2]);  // Same luma, visibly different colours.
        point_at(pair[0], planes, options.luma_only());
        point_at(pair[1], test, options.luma_only());
        return structural_yuv420(options, pair, w, h, scratch);
    };
    const auto alone = structural_options({"3ssim"}, pq, pq);
    ASSERT_TRUE(alone.luma_only());
    EXPECT_NEAR(compare(alone).three, 1., 1e-7);
    for (const char* other : {"hdr_psnr", "hdr_ssim", "hdr_ms_ssim"}) {
        SCOPED_TRACE(other);
        const auto both = structural_options({"3ssim", other}, pq, pq);
        ASSERT_FALSE(both.luma_only());
        const auto result = compare(both);
        EXPECT_NEAR(result.three, 1., 1e-7);
        const auto field = structural_field(other);
        ASSERT_NE(field, nullptr);
        const auto separate = structural_options({other}, pq, pq);
        ASSERT_FALSE(separate.luma_only());
        EXPECT_NEAR(result.*field, compare(separate).*field, 1e-7);
        EXPECT_LT(result.*field, both.psnr ? 60. : .999);
    }
}

TEST(Bitrate, Av2AccountsForSequenceHeadersAndTheLastPartialGroup) {
    // Delimiter, sequence header, key picture. Each following unit is delimiter + inter.
    const test::Folder folder;
    std::string units{1, 8, 1, 4, 1, 16};
    for (int i = 1; i <= 500; ++i) units.append({1, 8, 1, 24});
    VideoInfo info;
    info.path = folder.write("units.av2", units);
    info.codec_name = "av2";
    info.nb_frames = 501;
    info.fps = 4;
    std::vector<long long> counts;
    const auto data = analyze_video_bitrate("", info, {}, [&](long long n, long long total) {
        counts.push_back(n);
        EXPECT_EQ(total, 501);
    });
    EXPECT_EQ(counts, (std::vector<long long>{500, 501}));
    ASSERT_EQ(data.frame_count(), 501);
    EXPECT_EQ(data.total_bytes(), 2006);
    EXPECT_EQ(data.times.back(), 125);
    EXPECT_EQ(data.duration(), 125.25);
    EXPECT_TRUE(data.keyframes.front());
    EXPECT_EQ(std::count(data.keyframes.begin(), data.keyframes.end(), true), 1);
    info.fps = 0;
    EXPECT_THROW(analyze_video_bitrate("", info, {}), BitrateError);
}

TEST(WeakFrames, PercentUsesOnlyComparedPicturesInsideRequestedRanges) {
    ComparisonResult result;
    result.fps = 2;
    result.compared_frame_count = 6;
    result.metric_results.add(FrameMetricResult{"vmaf", {10, 11, 12, 13, 14, 15}, {5, 5.5, 6, 6.5, 7, 7.5},
                                               {70, 95, 70, 70, 95, 70}, {}});
    SegmentRules rules{{{"vmaf", '<', 80.}}};
    rules.ranges = {{0, 11}, {14, 40}};
    const auto report = evaluated_segments_json(result, evaluate_segments(result, rules), true);
    // Only frames 10, 11, 14 and 15 qualify. Preserve the original filter for export.
    EXPECT_EQ(report.at("weak_frames"), 2);
    EXPECT_EQ(report.at("weak_percent"), 50);
    EXPECT_EQ(report.at("ranges").at(1).at("last_frame"), 40);
}

}  // namespace
}  // namespace vml
