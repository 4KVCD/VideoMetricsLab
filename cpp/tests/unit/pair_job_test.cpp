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
    EXPECT_TRUE(run.compute_vmaf);  // VMAF YUV's "vmaf", asked with it
    EXPECT_FALSE(options_for_metrics(options, {"psnr"}).compute_vmaf);
}

}  // namespace
}  // namespace vml
