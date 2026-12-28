#include <gtest/gtest.h>

#include "test_scopes.h"
#include "vml/ffmpeg_run.h"
#include "vml/isolated.h"
#include "vml/metric_places.h"
#include "vml/run_errors.h"

namespace vml {
namespace {
class ScoredPipes : public ::testing::Test {
protected:
    RunEnvironment tools;
    VideoInfo original, copy;
    VmafOptions settings;
    test::ScopedVariable cpu_metrics{"VML_CPU_METRICS", ""};
    void SetUp() override {
        ASSERT_TRUE(cpu_metrics_in_app());
        ASSERT_FALSE(isolation_program());
        tools.ffmpeg = tools.ffprobe = VML_REPLY_TOOL;
        tools.ffmpeg_version = "9.0";
        original.path = "reference-pixels.avi";
        original.width = original.height = 176;
        original.scaled_to = std::pair(176, 176);
        original.fps = original.nominal_fps = original.average_fps = 25;
        original.nb_frames = 3;
        original.duration = .12;
        original.codec_name = "mjpeg";
        original.pix_fmt = "yuv420p";
        copy = original;
        copy.path = "encoded-pixels.avi";
        settings.n_threads = 1;
        settings = settings.with_only([](const auto&) { return false; });
        settings.set_metric_enabled("psnr", true);
        settings.set_metric_enabled("ssim", true);
        settings.devices.set_all(MetricDevice::cpu);
        settings.gpu_decode = false;
        settings.crop_mode = CropMode::none;
    }

    ComparisonResult compare(const CancelToken& cancel = {}) {
        return run_vmaf(tools, original, copy, settings, {}, {}, cancel, "shown.avi", EnginePlace{});
    }
};

TEST_F(ScoredPipes, TemporalScoringConsumesTheTailBesideSampledLightMetrics) {
    settings.set_metric_enabled("xpsnr", true);
    settings.n_subsample = 2;
    const auto result = compare();
    EXPECT_EQ(result.compared_frame_count, 3);
    for (const auto* key : {"psnr", "ssim", "xpsnr"}) {
        SCOPED_TRACE(key);
        const auto* column = result.metric_results.frame(key);
        ASSERT_NE(column, nullptr);
        const bool temporal = std::string_view(key) == "xpsnr";
        EXPECT_EQ(column->frame, temporal ? (std::vector<int>{0,1,2}) : (std::vector<int>{0,2}));
        ASSERT_EQ(column->values.size(), temporal ? 3u : 2u);
        ASSERT_EQ(column->time.size(), column->values.size());
        EXPECT_DOUBLE_EQ(column->time.back(), .08);
    }
    const auto& psnr = result.metric_results.frame("psnr")->values;
    EXPECT_FLOAT_EQ(psnr[0], 60.f);
    EXPECT_NEAR(psnr[1], 42.110204, .00001);
    const auto& ssim = result.metric_results.frame("ssim")->values;
    EXPECT_FLOAT_EQ(ssim[0], 1.f);
    EXPECT_LT(ssim[1], 1.f);
}

TEST_F(ScoredPipes, ModelsReportOnlySampledFramesIncludingTheFinalPicture) {
    settings.set_metric_enabled("vmaf", true);
    settings.set_metric_enabled("vmaf_neg", true);
    settings.n_subsample = 2;
    const auto result = compare();
    EXPECT_TRUE(result.metric_failures.empty());
    for (const auto* key : {"vmaf", "vmaf_neg", "psnr", "ssim"}) {
        SCOPED_TRACE(key);
        const auto* column = result.metric_results.frame(key);
        ASSERT_NE(column, nullptr);
        EXPECT_EQ(column->frame, (std::vector<int>{0, 2}));
        EXPECT_EQ(column->time, (std::vector<double>{0, .08}));
        ASSERT_EQ(column->values.size(), 2u);
        EXPECT_GT(column->values.front(), 0);
        EXPECT_LE(column->values.front(), 100);
    }
}

TEST_F(ScoredPipes, IncompleteChromaCannotBecomeASuccessfulComparison) {
    copy.path = "partial-pixels.avi";
    EXPECT_THROW(compare(), VmafRunError);
}
}  // namespace
}  // namespace vml
