// Compare the current metric rules, plans and export policy with the checked-in
// answers from 22561ceb. Only the test inputs simulate GPU availability.
#include <gtest/gtest.h>

#include <map>
#include <optional>
#include <set>
#include <string>
#include <vector>

#include "ffmpeg_run_parts.h"
#include "plan_text.h"
#include "reference.h"
#include "../device_groups.h"
#include "vml/gpu_cpu_metrics.h"
#include "vml/gpu_share.h"
#include "vml/job_runner.h"
#include "vml/libvmaf_cpu.h"
#include "vml/memory_fit.h"
#include "vml/metrics.h"
#include "vml/direct_metrics.h"
#include "vml/settings.h"
#include "vml/settings_transfer.h"
#include "vml/vship_run.h"
#include "vml/weak_frames.h"

namespace vml {
namespace {

using Json = nlohmann::json;
using Keys = std::vector<std::string>;

const Json& frozen() {
    static const Json answers = test::load_reference("../frozen/frozen_answers.json");
    return answers;
}

VideoInfo reference_video() {
    VideoInfo info;
    info.path = "reference.mkv";
    info.width = 1920;
    info.height = 1080;
    info.fps = 24.0;
    info.duration = 10.0;
    info.nb_frames = 240;
    info.codec_name = "hevc";
    info.pix_fmt = "yuv420p10le";
    return info;
}

GpuAnswers engine_scores() {
    return {EnginePlace{true, 0}, {}, GpuVmafBackend{GpuApi::vulkan, 0, "Vulkan (test)", false}};
}
GpuAnswers cuda_scores() {
    return {EnginePlace{}, {}, GpuVmafBackend{GpuApi::cuda, std::nullopt, "CUDA (test)", false}};
}
GpuAnswers no_gpu() {
    return {EnginePlace{}, {VshipBuild::fast}, GpuVmafBackend{GpuApi::none, std::nullopt, "none", false}};
}
GpuAnswers check_crashed() {
    return {EnginePlace{}, {}, GpuVmafBackend{GpuApi::none, std::nullopt, "the check crashed", true}};
}

std::string planned(const VideoInfo& source, const VmafOptions& options, const Keys& keys,
                    const MetricBackends& backends, bool share_decode, const GpuAnswers& gpu) {
    VideoInfo test = source;
    test.path = "test.mkv";
    return frozen::plan_text(plan_tasks({.source = source,
                                         .test = test,
                                         .options = options,
                                         .metric_keys = keys,
                                         .metric_backends = backends,
                                         .saved = {},
                                         .share_decode = share_decode,
                                         .gpu = gpu}));
}

Json metric_answers(const std::string& key) {
    const auto& definition = metric_definition(key);
    const bool direct = is_direct_metric(key);
    const GpuCost cost = gpu_task_cost(direct, {key}, 3840, 2160, false);
    Keys together;
    for (const MetricDefinition& other : metrics()) {
        if (other.key != key && memory_groups({key, std::string(other.key)}).size() == 1) {
            together.emplace_back(other.key);
        }
    }
    const auto refusal = [&](int width, int height, int bits) {
        const auto unfit = cpu_metrics_unfit({key}, width, height, bits, {width, height, bits, false});
        return unfit.empty() ? "" : unfit.begin()->second;
    };

    const VideoInfo source = reference_video();
    Json ffmpeg = "not asked";
    Json decoded = "not asked";
    if (!direct) {
        VmafOptions options;
        options.set_metric_enabled("vmaf", false);
        options.set_metric_enabled(key, true);
        options.set_compared_range({48, 96, RangeUnit::frames});
        ffmpeg = {run_parts::app_only_metrics(options, 8).contains(key),
                  run_parts::app_only_metrics(options, 10).contains(key)};
        const FrameRange range = run_range(options, source);
        decoded = {range.decode_start, range.decode_end.value_or(-1)};
    }

    VmafOptions cpu;
    cpu.devices.set_all(MetricDevice::cpu);
    const MetricBackends backends{{"ssimulacra2", Device::cpu}, {"butteraugli", Device::cpu}};
    // VMAF v1 probes the actual GPU unless forced to the CPU. Its other plans live in routes.cpp.
    const auto automatic = [&](const GpuAnswers& gpu) {
        return key == "vmaf_v1" ? "not asked" : planned(source, {}, {key}, {}, false, gpu);
    };
    return {
        {"smallest side", definition.smallest_side},
        {"scored by", Json(scored_by(key))},
        {"saved as", Json(saved_as(key))},
        {"with VMAF's chosen model", uses_vmaf_model(key)},
        {"a VMAF model's score", is_vmaf_model_key(key)},
        {"by the app only", scored_in_app(key)},
        {"a CPU metric", is_cpu_metric(key)},
        {"perceptual", direct},
        {"the engine can take it", vulkan_engine_supports(key)},
        {"goes where the engine is", follows_vulkan_engine(key)},
        {"kept as calculated", keeps_exact(key)},
        {"made of its planes", made_of_exact_planes(key)},
        {"reads chroma", cpu_metrics_read_chroma({key})},
        {"CPU cost", static_cast<int>(cpu_metrics_cost({key}))},
        {"keeps GPU memory", group_uses_gpu_memory({key})},
        {"GPU weight and MB at 4K", {cost.weight, cost.memory_mb}},
        {"never in another pass than", frozen::joined(together)},
        {"asked for, brings", frozen::joined(with_planes(with_metric_inputs({key})))},
        {"weak where", default_weak_condition(definition).text()},
        // Historical direct-metric helper answers for every key, including non-direct
        // XPSNR. Its answer here is 3. PassSampling::output_step controls exported
        // coverage and keeps XPSNR at step 1 (see pair_transport_test.cpp).
        {"step of every 3rd frame", metric_subsample_step(key, 3)},
        {"why not at 8x8", refusal(8, 8, 8)},
        {"why not at 14 bits", refusal(1920, 1080, 14)},
        {"FFmpeg cannot score it at 8, 10 bits", ffmpeg},
        {"frames decoded of 48-95", decoded},
        {"alone, GPU", automatic(engine_scores())},
        {"alone, set to the CPU", planned(source, cpu, {key}, backends, false, engine_scores())},
        {"alone, no GPU", automatic(no_gpu())},
    };
}

TEST(FrozenAnswers, EveryRuleOfEveryMetric) {
    const Json& rules = frozen().at("metrics");
    ASSERT_EQ(rules.size(), metrics().size());
    std::set<std::string> seen;
    for (const MetricDefinition& metric : metrics()) {
        const std::string key(metric.key);
        SCOPED_TRACE(key);
        ASSERT_TRUE(seen.insert(key).second);
        ASSERT_TRUE(rules.contains(key));
        const Json& expected = rules.at(key);
        const Json actual = metric_answers(key);
        ASSERT_EQ(actual.size(), expected.size());
        for (const auto& [field, value] : actual.items()) {
            ASSERT_TRUE(expected.contains(field)) << field;
            EXPECT_EQ(value, expected.at(field)) << field;
        }
    }
}

TEST(FrozenAnswers, WhereEveryMetricIsPlanned) {
    Keys keys;
    for (const MetricDefinition& metric : metrics()) {
        if (metric.key != "vmaf_v1") {
            keys.emplace_back(metric.key);
        }
    }
    struct Choice {
        const char* name;
        void (*apply)(VmafOptions&, VideoInfo&);
    };
    const Choice choices[]{
        {"nothing chosen", [](VmafOptions&, VideoInfo&) {}},
        {"VMAF on the CPU",
         [](VmafOptions& options, VideoInfo&) {
             test::put(options.devices, "vmaf", MetricDevice::cpu);
         }},
        {"CAMBI, CIEDE2000 and MS-SSIM on the CPU",
         [](VmafOptions& options, VideoInfo&) {
             for (const char* const key : {"cambi", "ciede2000", "ms_ssim"}) {
                 test::put(options.devices, key, MetricDevice::cpu);
             }
         }},
        {"a model file", [](VmafOptions& options, VideoInfo&) { options.model = "path=C\\:/own.json"; }},
        {"12 bits", [](VmafOptions&, VideoInfo& info) { info.pix_fmt = "yuv420p12le"; }},
        {"an odd size", [](VmafOptions&, VideoInfo& info) { info.width = 1919; }},
        {"every 3rd frame", [](VmafOptions& options, VideoInfo&) { options.n_subsample = 3; }},
    };
    const std::map<std::string, GpuAnswers> gpus{{"Vulkan", engine_scores()},
                                                 {"CUDA", cuda_scores()},
                                                 {"no GPU", no_gpu()},
                                                 {"check crashed", check_crashed()}};
    const Json& plans = frozen().at("plans");
    const Json& rows = plans.at("rows");
    std::set<std::string> checked;
    for (const auto& [choice, apply] : choices) {
        VmafOptions options;
        options.crop_mode = CropMode::none;
        VideoInfo source = reference_video();
        apply(options, source);
        for (const auto& [gpu, answers] : gpus) {
            for (const bool share : {false, true}) {
                const std::string row = gpu + ", " + choice + (share ? ", decoded once" : "");
                SCOPED_TRACE(row);
                ASSERT_TRUE(checked.insert(row).second);
                ASSERT_TRUE(rows.contains(row));
                // Several rows point to the same stored plan.
                const auto index = rows.at(row).get<std::size_t>();
                EXPECT_EQ(Json(planned(source, options, keys, {}, share, answers)), plans.at("plans").at(index));
            }
        }
    }
    EXPECT_EQ(checked.size(), rows.size());
}

TEST(FrozenAnswers, WhichSettingsAnExportLeavesOut) {
    Keys never;
    Keys this_pcs;
    const Json settings = Json::parse(Settings().text());
    for (const auto& [key, value] : settings.items()) {
        if (never_exported(key)) {
            never.push_back(key);
        }
        if (this_pcs_setting(key)) {
            this_pcs.push_back(key);
        }
    }
    EXPECT_EQ(Json(never), frozen().at("settings never exported"));
    EXPECT_EQ(Json(this_pcs), frozen().at("settings of this PC"));
}

}  // namespace
}  // namespace vml
