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

// The child process scores by the options asked for: each, set to a value of its own, comes back from the request as it
// went in. One the request has and this test leaves at its default is refused below; one that neither the request nor
// this test has is not seen.
TEST(MetricSwitches, TheChildsRequestGivesEveryOptionBack) {
    VmafOptions options;
    for (const std::string_view key : switched_keys()) {
        options.set_metric_enabled(key, !options.metric_enabled(key));
    }
    options.model = "version=vmaf_4k_v0.6.1";
    options.model_choice = "4k";
    options.custom_model_path = "C:/models/own.json";
    options.extra_features = {"name=psnr"};
    options.n_threads = 3;
    options.n_subsample = 2;
    options.scale_algorithm = "lanczos";
    options.scale_direction = ScaleDirection::distorted_to_source;
    options.model_choice_v1 = "v1 4k";
    options.model_v1 = "path=v1.json";
    options.model_choice_hdr = "hdr 4k";
    options.model_hdr = "path=hdr.json";
    options.range_start = 4;
    options.range_end = 9;
    options.range_unit = RangeUnit::frames;
    options.gpu_decode = !options.gpu_decode;
    options.vvc_on_gpu = !options.vvc_on_gpu;
    options.gpu_vendor = GpuVendor::intel;
    options.vmaf_on_gpu = !options.vmaf_on_gpu;
    options.cambi_on_gpu = !options.cambi_on_gpu;
    options.ciede2000_on_gpu = !options.ciede2000_on_gpu;
    options.ms_ssim_on_gpu = !options.ms_ssim_on_gpu;
    options.vship_build = VshipBuild::stock;
    options.crop_mode = CropMode::manual;
    options.manual_source_crop = {2, 4, 6, 8};
    options.manual_test_crop = {10, 12, 14, 16};
    options.leads = {5, 7};
    options.source_lead_near = 1.5;
    options.test_lead_near = 2.5;
    options.resample_test = resample_target_of_width(1002);
    const nlohmann::json request = options_json(options);
    EXPECT_EQ(options_from(request), options);
    // Every word of the request has another value than the defaults' request has.
    const nlohmann::json plain = options_json(VmafOptions{});
    for (const auto& [name, value] : request.items()) {
        EXPECT_TRUE(!plain.contains(name) || plain[name] != value || name == "range_in_milliseconds") << name;
    }
    options.range_unit = RangeUnit::milliseconds;
    EXPECT_EQ(options_from(options_json(options)), options);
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
