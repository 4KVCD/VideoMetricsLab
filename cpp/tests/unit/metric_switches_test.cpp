#include <gtest/gtest.h>

#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "vml/metrics.h"
#include "vml/options.h"
#include "vml/run_json.h"
#include "vml/settings.h"

namespace vml {
namespace {

TEST(MetricSwitches, DefaultsAndIndependentSwitches) {
    VmafOptions options;
    EXPECT_EQ(options.requested_metrics(), std::vector<std::string>{"vmaf"});
    std::vector<std::string> switches;  // switched_metrics() omits plane switches.
    for (const auto& metric : metrics()) {
        if (metric.has_switch()) switches.emplace_back(metric.key);
    }
    auto none = options;
    none.set_metric_enabled("vmaf", false);
    for (const auto& key : switches) {
        SCOPED_TRACE(key);
        auto single = none;
        single.set_metric_enabled(key, true);
        const auto copy = metric_definition(key);
        EXPECT_TRUE(single.switches.on(copy));
        single.switches.set(copy, false);
        EXPECT_EQ(single, none);
        single.switches.set(copy, true);
        EXPECT_TRUE(single.switches.on(key));
        for (const auto& other : switches) {
            EXPECT_EQ(single.metric_enabled(other), other == key) << other;
        }
        EXPECT_EQ(options_from(options_json(single)), single);
        EXPECT_NE(single, none);
        single.set_metric_enabled(key, false);
        EXPECT_FALSE(single.switches.on(copy));
        EXPECT_EQ(single, none);
    }

    // Defaults leave a plane that was requested explicitly alone.
    Settings settings;
    settings.set_default_compute("vmaf", false);
    settings.set_default_compute("ssim", false);
    settings.set_default_compute("ms_ssim_yuv", false);
    options.set_metric_enabled("psnr_yuv_v", true);
    settings.take_default_metrics(options);
    EXPECT_EQ(
        options.requested_metrics(),
        (std::vector<std::string>{"vmaf_neg", "vmaf_v1", "psnr", "xpsnr", "psnr_yuv", "psnr_yuv_v", "psnr_yuv_mse",
                                  "ssim_yuv", "ms_ssim", "psnr_hvs", "cambi", "ciede2000", "vmaf_yuv"}));
}

}  // namespace
}  // namespace vml
