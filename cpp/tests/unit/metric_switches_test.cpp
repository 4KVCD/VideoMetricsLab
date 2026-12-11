// The metrics a comparison's options switch on (VmafOptions' MetricSwitches), and the words they keep where they
// leave the program: the registry's option names and the child process's request.
#include <gtest/gtest.h>

#include <string>
#include <string_view>
#include <vector>

#include <nlohmann/json.hpp>

#include "vml/metrics.h"
#include "vml/options.h"
#include "vml/run_json.h"
#include "vml/settings.h"

namespace vml {
namespace {

// The keys of the metrics switched on by an option of their own (the registry's bool_option), planes included.
std::vector<std::string_view> switched_keys() {
    std::vector<std::string_view> keys;
    for (const MetricDefinition& metric : metrics()) {
        if (metric.has_switch()) {
            keys.push_back(metric.key);
        }
    }
    return keys;
}

TEST(MetricSwitches, DefaultOptionsAskForVmafAlone) {
    EXPECT_EQ(VmafOptions{}.requested_metrics(), std::vector<std::string>{"vmaf"});
}

// Each switch on its own is read and written as itself, and comes back through the child's request.
TEST(MetricSwitches, EachSwitchIsItsOwn) {
    for (const std::string_view key : switched_keys()) {
        SCOPED_TRACE(std::string(key));
        VmafOptions options;
        options.set_metric_enabled("vmaf", false);
        options.set_metric_enabled(key, true);
        for (const std::string_view other : switched_keys()) {
            EXPECT_EQ(options.metric_enabled(other), other == key) << other;
        }
        EXPECT_EQ(options_from(options_json(options)), options);
        VmafOptions without = options;
        without.set_metric_enabled(key, false);
        EXPECT_NE(without, options);
    }
}

// Settings' default ticks (their own default_compute_<key> fields) switch the same metrics on and off.
TEST(MetricSwitches, SettingsDefaultTicksSwitchTheirMetrics) {
    Settings settings;
    settings.default_compute_vmaf = false;
    settings.default_compute_ssim = false;
    settings.default_compute_ms_ssim_yuv = false;
    VmafOptions options;
    options.set_metric_enabled("psnr_yuv_v", true);  // a plane has no default of its own: left as it is
    settings.take_default_metrics(options);
    EXPECT_EQ(
        options.requested_metrics(),
        (std::vector<std::string>{"vmaf_neg", "vmaf_v1", "psnr", "xpsnr", "psnr_yuv", "psnr_yuv_v", "psnr_yuv_mse",
                                  "ssim_yuv", "ms_ssim", "psnr_hvs", "cambi", "ciede2000", "vmaf_yuv"}));
}

}  // namespace
}  // namespace vml
