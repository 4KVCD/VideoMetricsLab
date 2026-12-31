// Pair planning shared by the window and command line.
#include <gtest/gtest.h>

#include <string>
#include <vector>

#include "test_data.h"
#include "vml/pair_job.h"
#include "vml/run_errors.h"

namespace vml {
namespace {

TEST(PairJob, TheOptionsSwitchOnTheMetricsAskedFor) {
    VmafOptions options;
    options.set_metric_enabled("xpsnr", true);
    const VmafOptions run = options_for_metrics(options, {"ssim", "psnr", "vmaf_yuv", "vmaf"});
    EXPECT_EQ(run.libvmaf_features(), (std::vector<std::string>{"name=psnr", "name=float_ssim"}));
    EXPECT_FALSE(run.metric_enabled("xpsnr"));
    EXPECT_TRUE(run.switches.on("vmaf"));  // VMAF YUV's "vmaf", asked with it
    EXPECT_FALSE(options_for_metrics(options, {"psnr"}).switches.on("vmaf"));
}

TEST(PairJob, OnlySampledMetricsNeedAFrameOnTheGrid) {
    VideoInfo video = test::video(320, 180, "video.mp4");
    video.codec_name = "h264";
    video.pix_fmt = "yuv420p";
    video.fps = 24;
    video.duration = 10;
    using Keys = std::vector<std::string>;
    const auto setup = [&](const Keys& keys, ComparedRange range, Leads leads = {}) {
        VmafOptions options = options_for_metrics({}, keys);
        options.gpu_decode = false;
        options.n_subsample = 50;
        options.leads = leads;
        options.set_compared_range(range);
        const auto planned = pair_setup(video, video, options, keys, "ffmpeg");
        EXPECT_EQ(planned.options.n_subsample, 50);  // Full-rate metrics still record the requested step.
        return planned.options.compared_range();
    };

    // Out of 240 frames, the last sample is frame 200.
    const ComparedRange off_grid{101, 104, RangeUnit::frames};
    const ComparedRange on_grid{100, 104, RangeUnit::frames};
    for (const Keys& keys : {Keys{"psnr"}, Keys{"xpsnr", "psnr"}, Keys{"ssimulacra2"}}) {
        SCOPED_TRACE(testing::PrintToString(keys));
        EXPECT_THROW(setup(keys, off_grid), VmafRunError);
        EXPECT_EQ(setup(keys, on_grid), on_grid);
    }
    for (const Keys& keys : {Keys{"xpsnr"}, Keys{"cvvdp"}, Keys{"xpsnr", "cvvdp"}}) {
        SCOPED_TRACE(testing::PrintToString(keys));
        EXPECT_EQ(setup(keys, off_grid), off_grid);
    }
    EXPECT_THROW(setup({"psnr"}, {201, 0, RangeUnit::frames}), VmafRunError);
    EXPECT_EQ(setup({"psnr"}, {}), ComparedRange{});
    EXPECT_EQ(setup({"psnr"}, {}, {24, 0}), (ComparedRange{24, 240, RangeUnit::frames}));
}

TEST(PairJob, SharedSavedFactsLumaSpecsAndUncachedMetrics) {
    const VideoInfo source = test::video(320, 180, "ref.mkv");
    const VideoInfo distorted = test::video(320, 180, "test.mkv");
    ComparisonResult shown;
    shown.source_info = source;
    shown.distorted_info = distorted;
    shown.metric_results.add(FrameMetricResult{"vmaf", {0}, {0.0}, {95.0f}, {}});

    const std::vector<std::pair<std::string, MetricOutcome>> skipped{
        {"vmaf_hdr", MetricOutcome{metric_not_run, "SDR video", "sdr"}}};
    const RunFacts facts =
        saved_run_facts(source, distorted, {}, {"vmaf", "psnr"}, {}, {}, shown, skipped);
    ASSERT_EQ(facts.metrics.size(), 3u);
    EXPECT_EQ(facts.metrics[0].first, "vmaf");
    EXPECT_EQ(facts.metrics[0].second.status, metric_saved);
    EXPECT_EQ(facts.metrics[1].first, "psnr");
    EXPECT_EQ(facts.metrics[1].second.status, metric_not_run);
    EXPECT_EQ(facts.metrics[1].second.code, "no_saved_score");
    EXPECT_EQ(facts.metrics[2].first, "vmaf_hdr");
    EXPECT_EQ(facts.metrics[2].second.code, "sdr");

    const std::vector<MetricRequestSpec> specs =
        metric_specs({}, {"psnr_yuv_y", "psnr_yuv_u", "ssim_yuv_y", "vmaf_yuv_y"}, {});
    const std::vector<MetricRequestSpec> lumas = reusable_luma_specs(specs);
    ASSERT_EQ(lumas.size(), 2u);
    EXPECT_EQ(lumas[0].key, "psnr_yuv_y");
    EXPECT_EQ(lumas[1].key, "ssim_yuv_y");

    EXPECT_EQ(metrics_to_calculate({"vmaf", "psnr", "ssim"}, shown.metric_results),
              (std::vector<std::string>{"psnr", "ssim"}));
}

}  // namespace
}  // namespace vml
