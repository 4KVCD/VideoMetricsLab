// One pair's job, planned by one set of rules for the window and the command
// line (application/pair_job.h).

#include <gtest/gtest.h>

#include <string>
#include <vector>

#include "vml/pair_job.h"

namespace vml {
namespace {

// A run's options switch on exactly the FFmpeg-bound metrics asked for: one
// switched on before but not asked is off, and libvmaf's features follow the
// asked order, whatever order they were switched on in.
TEST(PairJob, TheOptionsSwitchOnTheMetricsAskedFor) {
    VmafOptions options;
    options.set_metric_enabled("ssim", true);
    options.set_metric_enabled("psnr", true);
    options.set_metric_enabled("xpsnr", true);
    const VmafOptions run = options_for_metrics(options, {"psnr", "ssim", "vmaf_yuv", "vmaf"});
    EXPECT_EQ(run.extra_features, (std::vector<std::string>{"name=psnr", "name=float_ssim"}));
    EXPECT_FALSE(run.metric_enabled("xpsnr"));
    EXPECT_TRUE(run.switches.on("vmaf"));  // VMAF YUV's "vmaf", asked with it
    EXPECT_FALSE(options_for_metrics(options, {"psnr"}).switches.on("vmaf"));
}

// A range that holds none of the frames subsampling scores is refused before
// the run, one to the end past the last such frame too (frames 201 to the end
// of 240 at a step of 50); one that holds a multiple of the step is not.
TEST(PairJob, ARangeWithNoSubsampledFrameIsRefusedBeforeTheRun) {
    VideoInfo video;
    video.path = "video.mp4";
    video.codec_name = "h264";
    video.pix_fmt = "yuv420p";
    video.width = 320;
    video.height = 180;
    video.fps = 24.0;
    video.duration = 10.0;
    VmafOptions options = options_for_metrics(VmafOptions(), {"psnr"});
    options.gpu_decode = false;
    options.n_subsample = 50;
    const auto setup = [&](ComparedRange range) {
        VmafOptions ranged = options;
        ranged.set_compared_range(range);
        return pair_setup(video, video, ranged, {"psnr"}, "ffmpeg");
    };
    EXPECT_THROW(setup(ComparedRange{101, 111, RangeUnit::frames}), std::exception);
    EXPECT_THROW(setup(ComparedRange{201, 0, RangeUnit::frames}), std::exception);
    EXPECT_NO_THROW(setup(ComparedRange{100, 111, RangeUnit::frames}));
    EXPECT_NO_THROW(setup(ComparedRange{}));
}

// A range off the subsampling's grid is scored where no metric asked follows the subsampling: XPSNR alone and CVVDP
// score every frame (both were refused, saved scores too). XPSNR beside a libvmaf metric follows it, and is refused.
TEST(PairJob, ARangeOffTheGridIsScoredByMetricsThatScoreEveryFrame) {
    VideoInfo video;
    video.path = "video.mp4";
    video.codec_name = "h264";
    video.pix_fmt = "yuv420p";
    video.width = 320;
    video.height = 180;
    video.fps = 24.0;
    video.duration = 10.0;
    const auto setup = [&video](const std::vector<std::string>& keys) {
        VmafOptions options = options_for_metrics(VmafOptions(), keys);
        options.gpu_decode = false;
        options.n_subsample = 7;
        options.set_compared_range(ComparedRange{101, 104, RangeUnit::frames});
        return pair_setup(video, video, options, keys, "ffmpeg");
    };
    EXPECT_NO_THROW(setup({"xpsnr"}));
    EXPECT_NO_THROW(setup({"cvvdp"}));
    EXPECT_NO_THROW(setup({"xpsnr", "cvvdp"}));
    EXPECT_THROW(setup({"xpsnr", "psnr"}), std::exception);
    EXPECT_THROW(setup({"ssimulacra2"}), std::exception);
}

}  // namespace
}  // namespace vml
