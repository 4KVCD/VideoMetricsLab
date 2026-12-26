// Temporary: what the code at 22561ceb answers about every metric, about where a video's metrics are planned and about
// which settings an export leaves out, held while the code behind those answers is moved and rewritten. A wrong one
// would give wrong scores, or scores made in the wrong place, with no error.
//
// The answers are in frozen_answers.json, and no change of the code edits them. A function that moves or goes has its
// line here changed to ask the new one. The whole folder (tests/frozen) goes when the refactor ends.
#include <gtest/gtest.h>

#include <functional>
#include <map>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "ffmpeg_run_parts.h"
#include "plan_text.h"
#include "reference.h"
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

VideoInfo video(const char* path) {
    VideoInfo info;
    info.path = path;
    info.width = 1920;
    info.height = 1080;
    info.fps = 24.0;
    info.duration = 10.0;
    info.nb_frames = 240;
    info.codec_name = "hevc";
    info.pix_fmt = "yuv420p10le";
    return info;
}

// What the GPU's checks answer, said rather than asked: a check would take seconds, and ask this PC's GPU.
GpuAnswers engine_scores() {
    return {EnginePlace{true, 0}, true, GpuVmafBackend{GpuApi::vulkan, 0, "Vulkan (test)", false}};
}
GpuAnswers cuda_scores() {
    return {EnginePlace{}, true, GpuVmafBackend{GpuApi::cuda, std::nullopt, "CUDA (test)", false}};
}
GpuAnswers no_gpu() { return {EnginePlace{}, false, GpuVmafBackend{GpuApi::none, std::nullopt, "none", false}}; }
GpuAnswers check_crashed() {
    return {EnginePlace{}, true, GpuVmafBackend{GpuApi::none, std::nullopt, "the check crashed", true}};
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

void all_on_cpu(VmafOptions& options) {
    for (const GpuRoute& route : gpu_routes) {
        options.on_gpu[route.choice] = false;
    }
}

// The GPU switch metric `key` follows: the one that moves it when turned off.
std::string gpu_switch(const std::string& key) {
    std::string found;
    for (const auto& [name, choice] : {std::pair{"VMAF's", RouteChoice::vmaf},
                                       std::pair{"CAMBI's", RouteChoice::cambi},
                                       std::pair{"CIEDE2000's", RouteChoice::ciede2000},
                                       std::pair{"MS-SSIM's", RouteChoice::ms_ssim},
                                       std::pair{"Structural", RouteChoice::structural},
                                       std::pair{"PSNR's", RouteChoice::psnr},
                                       std::pair{"SSIM's", RouteChoice::ssim},
                                       std::pair{"XPSNR's", RouteChoice::xpsnr},
                                       std::pair{"PSNR-HVS-M's", RouteChoice::psnr_hvs},
                                       std::pair{"SSIMULACRA2's", RouteChoice::ssimulacra2},
                                       std::pair{"Butteraugli's", RouteChoice::butteraugli}}) {
        VmafOptions options;
        options.on_gpu[choice] = false;
        if (!options.on_gpu_chosen(key)) {
            found += name;
        }
    }
    return found;
}

// `options` asking for metric `key` alone, over frames 48 to 95.
VmafOptions alone_in_a_range(const std::string& key) {
    VmafOptions options;
    options.set_metric_enabled("vmaf", false);
    options.set_metric_enabled(key, true);
    options.set_compared_range({48, 96, RangeUnit::frames});
    return options;
}

// Each question about a metric, by what it asks, and who answers it today.
const std::map<std::string, std::function<Json(const std::string& key)>>& questions() {
    static const std::map<std::string, std::function<Json(const std::string& key)>> asked{
        {"smallest side", [](const std::string& key) { return Json(metric_definition(key).smallest_side); }},
        {"scored by", [](const std::string& key) { return Json(scored_by(key)); }},
        {"saved as", [](const std::string& key) { return Json(saved_as(key)); }},
        {"with VMAF's chosen model", [](const std::string& key) { return Json(uses_vmaf_model(key)); }},
        {"a VMAF model's score", [](const std::string& key) { return Json(is_vmaf_model_key(key)); }},
        {"by the app only", [](const std::string& key) { return Json(scored_in_app(key)); }},
        {"a CPU metric", [](const std::string& key) { return Json(is_cpu_metric(key)); }},
        {"perceptual", [](const std::string& key) { return Json(is_direct_metric(key)); }},
        {"the engine can take it", [](const std::string& key) { return Json(vulkan_engine_supports(key)); }},
        {"goes where the engine is", [](const std::string& key) { return Json(follows_vulkan_engine(key)); }},
        {"GPU switch", [](const std::string& key) { return Json(gpu_switch(key)); }},
        {"kept as calculated", [](const std::string& key) { return Json(keeps_exact(key)); }},
        {"made of its planes", [](const std::string& key) { return Json(made_of_exact_planes(key)); }},
        {"reads chroma", [](const std::string& key) { return Json(cpu_metrics_read_chroma({key})); }},
        {"CPU cost", [](const std::string& key) { return Json(static_cast<int>(cpu_metrics_cost({key}))); }},
        {"keeps GPU memory", [](const std::string& key) { return Json(group_uses_gpu_memory({key})); }},
        {"GPU weight and MB at 4K",
         [](const std::string& key) {
             const GpuCost cost = gpu_task_cost(is_direct_metric(key), {key}, 3840, 2160, false);
             return Json{cost.weight, cost.memory_mb};
         }},
        {"never in another pass than",
         [](const std::string& key) {
             Keys others;
             for (const MetricDefinition& other : metrics()) {
                 if (other.key != key && memory_groups({key, std::string(other.key)}).size() == 1) {
                     others.emplace_back(other.key);
                 }
             }
             return Json(frozen::joined(others));
         }},
        {"asked for, brings",
         [](const std::string& key) { return Json(frozen::joined(with_planes(with_metric_inputs({key})))); }},
        {"weak where",
         [](const std::string& key) { return Json(default_weak_condition(metric_definition(key)).text()); }},
        {"step of every 3rd frame", [](const std::string& key) { return Json(metric_subsample_step(key, 3)); }},
        {"why not at 8x8",
         [](const std::string& key) {
             const auto unfit = cpu_metrics_unfit({key}, 8, 8, 8, {8, 8, 8, false});
             return Json(unfit.empty() ? "" : unfit.begin()->second);
         }},
        {"why not at 14 bits",
         [](const std::string& key) {
             const auto unfit = cpu_metrics_unfit({key}, 1920, 1080, 14, {1920, 1080, 14, false});
             return Json(unfit.empty() ? "" : unfit.begin()->second);
         }},
        {"FFmpeg cannot score it at 8, 10 bits",
         [](const std::string& key) {
             if (is_direct_metric(key)) {
                 return Json("not asked");
             }
             const VmafOptions options = alone_in_a_range(key);
             return Json{run_parts::app_only_metrics(options, 8).contains(key),
                         run_parts::app_only_metrics(options, 10).contains(key)};
         }},
        {"frames decoded of 48-95",
         [](const std::string& key) {
             if (is_direct_metric(key)) {
                 return Json("not asked");
             }
             const FrameRange range = run_range(alone_in_a_range(key), video("reference.mkv"));
             return Json{range.decode_start, range.decode_end.value_or(-1)};
         }},
        // VMAF v1's GPU check cannot be answered here: routes.cpp has its plans.
        {"alone, GPU",
         [](const std::string& key) {
             return key == "vmaf_v1" ? Json("not asked")
                                     : Json(planned(video("reference.mkv"), {}, {key}, {}, false, engine_scores()));
         }},
        {"alone, set to the CPU",
         [](const std::string& key) {
             VmafOptions options;
             all_on_cpu(options);
             return Json(planned(video("reference.mkv"), options, {key},
                                 {{"ssimulacra2", Device::cpu}, {"butteraugli", Device::cpu}}, false, engine_scores()));
         }},
        {"alone, no GPU",
         [](const std::string& key) {
             return key == "vmaf_v1" ? Json("not asked")
                                     : Json(planned(video("reference.mkv"), {}, {key}, {}, false, no_gpu()));
         }},
    };
    return asked;
}

TEST(FrozenAnswers, EveryRuleOfEveryMetric) {
    const Json& rules = frozen().at("metrics");
    ASSERT_EQ(rules.size(), metrics().size());
    for (const MetricDefinition& metric : metrics()) {
        const std::string key(metric.key);
        ASSERT_TRUE(rules.contains(key)) << key;
        ASSERT_EQ(rules.at(key).size(), questions().size()) << key;
        for (const auto& [question, answer] : questions()) {
            EXPECT_EQ(answer(key), rules.at(key).at(question)) << key << ", " << question;
        }
    }
}

// Where every metric, asked for at once, is planned, by what the GPU's checks answer, the options and the videos, each
// video decoded once for the GPU's pass and the CPU's metrics or not. Without VMAF v1: routes.cpp has it.
std::map<std::string, std::string> plans_today() {
    Keys keys;
    for (const MetricDefinition& metric : metrics()) {
        if (metric.key != "vmaf_v1") {
            keys.emplace_back(metric.key);
        }
    }
    const std::map<std::string, std::function<void(VmafOptions&, VideoInfo&)>> choices{
        {"nothing chosen", [](VmafOptions&, VideoInfo&) {}},
        {"VMAF on the CPU", [](VmafOptions& options, VideoInfo&) { options.on_gpu[RouteChoice::vmaf] = false; }},
        {"CAMBI, CIEDE2000 and MS-SSIM on the CPU",
         [](VmafOptions& options, VideoInfo&) {
             for (const RouteChoice choice : {RouteChoice::cambi, RouteChoice::ciede2000, RouteChoice::ms_ssim}) {
                 options.on_gpu[choice] = false;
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
    std::map<std::string, std::string> plans;
    for (const auto& [gpu, answers] : gpus) {
        for (const auto& [choice, choose] : choices) {
            for (const bool share_decode : {false, true}) {
                VmafOptions options;
                options.crop_mode = CropMode::none;
                VideoInfo source = video("reference.mkv");
                choose(options, source);
                plans[gpu + ", " + choice + (share_decode ? ", decoded once" : "")] =
                    planned(source, options, keys, {}, share_decode, answers);
            }
        }
    }
    return plans;
}

TEST(FrozenAnswers, WhereEveryMetricIsPlanned) {
    // Each plan is kept once, by number: many rows have the same.
    const Json& rows = frozen().at("plans").at("rows");
    const Json& kept = frozen().at("plans").at("plans");
    const std::map<std::string, std::string> today = plans_today();
    EXPECT_EQ(today.size(), rows.size());
    for (const auto& [row, plan] : today) {
        ASSERT_TRUE(rows.contains(row)) << row;
        EXPECT_EQ(Json(plan), kept.at(rows.at(row).get<std::size_t>())) << row;
    }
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
