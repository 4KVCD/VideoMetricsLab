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

// Every on/off metric's option is named "compute_" and its key: the child request's keys are those names.
TEST(MetricSwitches, EachOptionIsComputeAndTheMetricsKey) {
    ASSERT_EQ(switched_keys().size(), 29U);
    for (const std::string_view key : switched_keys()) {
        EXPECT_EQ(metric_definition(key).ffmpeg_binding->bool_option, "compute_" + std::string(key));
    }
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

// The child process's request keeps its words: every metric's option written, on or off, and a plane's only
// when it is on.
TEST(MetricSwitches, TheChildRequestKeepsItsKeys) {
    VmafOptions options;
    options.set_metric_enabled("vmaf", false);
    for (const std::string_view key : {"vmaf_v1", "xpsnr", "psnr_yuv", "psnr_yuv_u", "cambi", "vmaf_yuv_v"}) {
        options.set_metric_enabled(key, true);
    }
    options.set_metric_enabled("psnr", true);  // a libvmaf feature: in extra_features
    EXPECT_EQ(options_json(options).dump(),
              R"({"cambi_on_gpu":true,"ciede2000_on_gpu":true,"compute_cambi":true,"compute_ciede2000":false,)"
              R"("compute_ms_ssim":false,"compute_ms_ssim_yuv":false,"compute_psnr_hvs":false,)"
              R"("compute_psnr_yuv":true,"compute_psnr_yuv_mse":false,"compute_psnr_yuv_u":true,)"
              R"("compute_ssim_yuv":false,"compute_vmaf":false,"compute_vmaf_hdr":false,"compute_vmaf_neg":false,)"
              R"("compute_vmaf_v1":true,"compute_vmaf_yuv":false,"compute_vmaf_yuv_v":true,"compute_xpsnr":true,)"
              R"("crop_mode":0,"custom_model_path":"","extra_features":["name=psnr"],"gpu_decode":true,)"
              R"("gpu_vendor":0,"manual_source_crop":[0,0,0,0],"manual_test_crop":[0,0,0,0],)"
              R"("model":"version=vmaf_v0.6.1","model_choice":"__auto__","model_choice_hdr":"__auto__",)"
              R"("model_choice_v1":"__auto__","model_hdr":"","model_v1":"","ms_ssim_on_gpu":true,"n_subsample":1,)"
              R"("n_threads":0,"range_end":0,"range_in_frames":false,"range_in_milliseconds":false,"range_start":0,)"
              R"("scale_algorithm":"bicubic","scale_direction":0,"vmaf_on_gpu":true,"vship_build":0,)"
              R"("vvc_on_gpu":false})");
}

// VMAF's, NEG's, v1's and XPSNR's options are in every request; the others may be missing, as off.
TEST(MetricSwitches, TheChildRequestNeedsTheFirstFour) {
    VmafOptions options;
    for (const std::string_view key : switched_keys()) {
        options.set_metric_enabled(key, true);
    }
    const nlohmann::json request = options_json(options);
    for (const std::string_view key : switched_keys()) {
        SCOPED_TRACE(std::string(key));
        nlohmann::json without = request;
        const std::string name = "compute_" + std::string(key);
        ASSERT_EQ(without.erase(name), 1U);
        if (key == "vmaf" || key == "vmaf_neg" || key == "vmaf_v1" || key == "xpsnr") {
            EXPECT_THROW(options_from(without), nlohmann::json::exception);
        } else {
            VmafOptions expected = options;
            expected.set_metric_enabled(key, false);
            EXPECT_EQ(options_from(without), expected);
        }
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
