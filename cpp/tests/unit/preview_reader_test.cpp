#include <gtest/gtest.h>

#include <algorithm>
#include <stdexcept>

#include "reference.h"
#include "test_scopes.h"
#include "crop_detect_parts.h"
#include "crop_previews.h"
#include "crop_keyframes.h"
#include "vml/temp_files.h"

namespace vml::crop_parts {
namespace {

TEST(CropSamples, UnknownDurationUsesOnePreviewStreamAndReloadsOnlySuccessfulAnswers) {
    auto temp = TempFolder::make<std::runtime_error>("bars-", "Cannot create crop folder");
    struct Restore {
        ~Restore() {
            set_crop_store({});
            forget_crop_answers();
        }
    } restore;
    set_crop_store([&] { return temp.path() / black_bars_file; });
    VideoInfo info;
    info.path = temp.path() / "bars.avi";
    info.width = 160;
    info.height = 96;
    info.pix_fmt = "yuv420p";
    info.codec_name = "mjpeg";
    test::write_fixture(info.path, "file identity");
    ASSERT_FALSE(kept_crop_answer(info));
    const auto box = detect_crop(VML_REPLY_TOOL, info, {}, {}, "bicubic");
    EXPECT_EQ(box, (CropBox{160,72,0,12}));
    EXPECT_FALSE(detection_progress(info.path));
    forget_crop_answers();
    const auto restored = kept_crop_answer(info);
    ASSERT_TRUE(restored);
    EXPECT_EQ(restored->box, box);
    EXPECT_TRUE(restored->findings);
    EXPECT_EQ(detect_crop(VML_REPLY_TOOL ".absent", info, {}, {}, "bicubic"), box);
    forget_crop_answer(info);
    forget_crop_answers();
    EXPECT_FALSE(kept_crop_answer(info));
    info.path = temp.path() / "no-pictures.avi";
    test::write_verified_fixture(info.path, "unreadable");
    // picture_source exits with 2 for this input. A failure to start it must not pass.
    const auto failure = test::rejection<CropDetectError>(
        [&] { detect_crop(VML_REPLY_TOOL, info, {}, {}, "bicubic"); });
    EXPECT_NE(failure.find("no-pictures.avi"), std::string::npos) << failure;
    EXPECT_NE(failure.find("code 2"), std::string::npos) << failure;
    EXPECT_FALSE(kept_crop_answer(info));
    EXPECT_FALSE(detection_progress(info.path));
}

TEST(CropSamples, ParallelPreviewSlotsRetainTheirTimesAndExactRequestsSurviveEarlyStop) {
    VideoInfo info;
    info.path = "bars.avi";
    info.codec_name = "mjpeg";
    info.width = 160;
    info.height = 96;
    const BeforeSampling before{};
    CancelToken cancel;
    KeyframePrefetch jobs(VML_REPLY_TOOL, info, {1., 3.}, cancel, before);
    auto later = jobs.take(1);
    auto earlier = jobs.take(0);
    ASSERT_EQ(later.edges.size(), 1u);
    ASSERT_EQ(earlier.edges.size(), 1u);
    ASSERT_TRUE(earlier.edges.front() && later.edges.front());
    EXPECT_EQ(earlier.edges.front()->bars, (BarEdges{12, 12, 0, 0}));
    EXPECT_EQ(later.edges.front()->bars, (BarEdges{6, 6, 0, 0}));
    jobs.stop_after(1);
    jobs.queue_own_frames({{1.25, {}}, {3.25, preview_command(VML_REPLY_TOOL, "bars.avi", {}, 3.25, 1, {}, before)}});
    EXPECT_FALSE(jobs.own_frames(0));
    const auto precise = jobs.own_frames(1);
    ASSERT_TRUE(precise);
    EXPECT_EQ(precise->digests, later.digests);
}

TEST(CropSamples, CancelledPreviewWorkersReleaseTheCallerWithoutOpeningARealInput) {
    VideoInfo info;
    info.path = "never-opened.mov";
    info.codec_name = "h264";
    CancelToken cancel;
    cancel.cancel();
    BeforeSampling sampling{};
    sampling.own_depth = true;
    KeyframePrefetch jobs(VML_REPLY_TOOL, info, {0., 4.}, cancel, sampling);
    EXPECT_THROW(jobs.take(0), Cancelled);
    jobs.stop_after(0);
}

TEST(CropSamples, SequentialSamplingMapsDuplicateAndMissingPositionsBackToRequestOrder) {
    VideoInfo info;
    info.path = "short-bars.avi";
    info.fps = 25;
    info.codec_name = "mjpeg";
    std::optional<std::string> device;
    const auto [pictures, errors] = sample_raw_stream(
        VML_REPLY_TOOL, info, {.04, 0., .0401, 2.}, {}, device, {});
    EXPECT_TRUE(errors.empty());
    ASSERT_EQ(pictures.size(), 4u);
    EXPECT_EQ(decoded_previews(pictures), 3u);
    ASSERT_TRUE(pictures.back().edges.empty());
    for (int i : {0,1,2}) {
        ASSERT_EQ(pictures[i].edges.size(), 1u);
        ASSERT_TRUE(pictures[i].edges.front());
        const int bars = i == 1 ? 12 : 6;
        EXPECT_EQ(pictures[i].edges.front()->bars, (BarEdges{bars, bars, 0, 0}));
    }
}

}  // namespace
}  // namespace vml::crop_parts
