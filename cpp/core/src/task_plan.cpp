#include "vml/task_plan.h"

#include <algorithm>
#include <cstddef>
#include <iterator>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "job_parts.h"
#include "task_plan_parts.h"
#include "vml/append.h"
#include "vml/chroma_vmaf.h"
#include "vml/compared_range.h"
#include "vml/crop_detect.h"
#include "vml/device.h"
#include "vml/ffmpeg_run.h"
#include "vml/geometry.h"
#include "vml/gpu_cpu_metrics.h"
#include "vml/gpu_decoders.h"
#include "vml/gpu_share.h"
#include "vml/gpu_vmaf.h"
#include "vml/hardware_decoding.h"
#include "vml/isolated.h"
#include "vml/libvmaf_cpu.h"
#include "vml/metrics.h"
#include "vml/options.h"
#include "vml/python_text.h"
#include "vml/task_kinds.h"
#include "vml/video.h"
#include "vml/vship.h"
#include "vml/vship_run.h"
#include "yuv_scores.h"

namespace vml {

namespace job_parts {

// The size frames are compared at, where it is known before the run: with
// black bars kept, or cut as entered by hand. Pictures with their black bars
// cut are always even-sized.
std::optional<std::pair<int, int>> planned_size(const VideoInfo& source, const VideoInfo& test,
                                                const VmafOptions& options) {
    if (options.crop_mode == CropMode::none) {
        return analysis_dimensions(source, test, options);
    }
    if (options.crop_mode == CropMode::manual && !options.resample_test) {
        try {
            return analysis_dimensions(source, test, options,
                                       box_from_edges(options.manual_source_crop, source, "the source"),
                                       box_from_edges(options.manual_test_crop, test, "the test video"));
        } catch (const CropEntryError&) {
            // Not known: the run says why it cannot cut the crop.
        }
    }
    return std::nullopt;
}

// Whether `metric_keys` has SSIMULACRA2 or Butteraugli set to the GPU (the GPU where not given), which run on the
// CPU when their Vship build has none.
bool perceptual_on_vship(const std::vector<std::string>& metric_keys, const PerceptualBackends& perceptual_backends) {
    return std::any_of(metric_keys.begin(), metric_keys.end(), [&](const std::string& key) {
        const auto chosen = perceptual_backends.find(key);
        return is_vship_or_cpu(key) &&
               (chosen == perceptual_backends.end() || chosen->second != Device::cpu);
    });
}

}  // namespace job_parts

using namespace job_parts;

namespace {

// Which of a task's metrics that have a GPU route go to the Vulkan engine (cpu_plan, hdr_plan): CAMBI, CIEDE2000
// and MS-SSIM where `options` set them to the GPU, VMAF YUV's U and V and HDR VMAF's features where VMAF's place
// for the task is the GPU (`vmaf_on_vulkan`), each only where the engine scores VMAF here (`engine`: or its
// check has not answered yet). `chroma_on_gpu`: the engine takes the U and V too. `engine_refused`: those of
// CAMBI, CIEDE2000 and MS-SSIM set to the GPU that the engine will not take (gpu_metrics_of: CAMBI of an encode of
// fewer bits or scaled up), which libvmaf calculates on the CPU.
struct TaskRoutes {
    const VmafOptions& options;
    bool engine = false;
    bool vmaf_on_vulkan = false;
    bool chroma_on_gpu = false;
    const std::vector<std::string>& engine_refused;

    bool on_vulkan(std::string_view key) const {
        if (engine_takes_cpu_metric(key)) {
            return engine && options.on_gpu_chosen(key) && !contains(engine_refused, key);
        }
        return vmaf_on_vulkan;
    }
};

// CAMBI's options as the run will start it (cambi_options), from what is known before the run (plan_tasks): the
// test video's crop where it is entered by hand, and the compared size `at` where it is known. Where it is not (black
// bars found in the run), its bit depth alone: the scorer then decides the rest as it starts (CpuScorer).
std::vector<std::pair<std::string, std::string>> planned_cambi_options(const VideoInfo& source, const VideoInfo& test,
                                                                       const VmafOptions& options,
                                                                       std::optional<std::pair<int, int>> at,
                                                                       int depth) {
    std::optional<CropBox> crop;
    if (options.crop_mode == CropMode::manual && !options.resample_test) {
        try {
            crop = box_from_edges(options.manual_test_crop, test, "the test video");
        } catch (const CropEntryError&) {
            // Not known: the run says why it cannot cut the crop (planned_size).
        }
    }
    const CambiInput cambi = cambi_input(source, test, crop);
    const auto [width, height] = at.value_or(std::pair(cambi.width, cambi.height));
    return cambi_options(cambi, width, height, depth);
}

// The metric `key` is part of when it is one that has a GPU route but runs on
// the CPU (`routes`), or "" for any other. Those are heavy in CPU time and memory there:
// alone at 4K on the Core Ultra 9 285K, VMAF took 5,603 MB on the CPU, CAMBI
// 2,233 MB and CIEDE2000 1,250 MB, the CPU-only metrics 92 to 1,684 MB. VMAF YUV's U
// and V make one metric.
std::string heavy_cpu_unit(const std::string& key, const TaskRoutes& routes) {
    if (is_vmaf_model_key(key)) {
        return key;  // in a CPU task's keys only: the GPU's task scores them on the GPU
    }
    if (is_chroma_vmaf(key)) {
        return routes.on_vulkan(key) && routes.chroma_on_gpu ? "" : "vmaf_yuv";
    }
    // MS-SSIM on the CPU stays with the other metrics of the CPU's task, as before its GPU route: libvmaf's helper
    // threads split its pairs (cpu_threads), and a task of its own would decode the videos again.
    if (helpers_share_pairs(key)) {
        return "";
    }
    if (follows_vulkan_engine(key)) {
        return routes.on_vulkan(key) ? "" : key;
    }
    return "";
}

// `keys` (in the registry's order) with the heavy metrics (heavy_cpu_unit)
// after the first taken out: the keys left, whether they hold one, and the
// keys of each other one.
struct HeavySplit {
    std::vector<std::string> kept;
    bool kept_heavy = false;
    std::vector<std::vector<std::string>> apart;
};

HeavySplit split_heavy_units(const std::vector<std::string>& keys, const TaskRoutes& routes) {
    HeavySplit split;
    std::vector<std::string> units;  // in the order they first come
    for (const std::string& key : keys) {
        const std::string unit = heavy_cpu_unit(key, routes);
        if (unit.empty()) {
            split.kept.push_back(key);
            continue;
        }
        auto at = std::find(units.begin(), units.end(), unit);
        if (at == units.end()) {
            units.push_back(unit);
            at = units.end() - 1;
            if (units.size() > 1) {
                split.apart.emplace_back();
            }
        }
        if (at == units.begin()) {
            split.kept.push_back(key);
            split.kept_heavy = true;
        } else {
            split.apart[static_cast<std::size_t>(at - units.begin()) - 1].push_back(key);
        }
    }
    return split;
}

}  // namespace

bool plan_asks_vulkan_engine(const VmafOptions& options, const std::vector<std::string>& metric_keys) {
    return std::any_of(metric_keys.begin(), metric_keys.end(), [&options](const std::string& key) {
        return follows_vulkan_engine(key) && options.on_gpu_chosen(key);
    });
}

namespace {

// Whether VMAF's engine and Vship score in one process on `device`, as far as its maker says
// (GpuDecoder::feeds_two_libraries). Apple's has no GpuVendor: its GPUs' names say it ("Apple M1 Pro"). A maker the
// table does not know has not been tested.
bool takes_two_libraries(const VshipDevice& device) {
    if (device.build != VshipBuild::fast) {
        return false;
    }
    if (device.name.starts_with("Apple ")) {
        return gpu_decoder(apple_decoder).feeds_two_libraries;
    }
    const GpuDecoder* maker = decoder_of_vendor(device.vendor.value_or(GpuVendor::none));
    return maker != nullptr && maker->feeds_two_libraries;
}

}  // namespace

GpuAnswers plan_gpu_answers(const VmafOptions& options, const std::vector<std::string>& metric_keys,
                            const PerceptualBackends& perceptual_backends) {
    GpuAnswers answers;
    if (plan_asks_vulkan_engine(options, metric_keys)) {
        answers.engine = engine_place(gpu_probes_token());
    }
    if (perceptual_on_vship(metric_keys, perceptual_backends)) {
        const std::optional<VshipDevice> device =
            detect_vship_device(options.vship_build, gpu_probes_token()).first;
        answers.vship = device.has_value();
        if (device && takes_two_libraries(*device) && options.vmaf_on_gpu && has_vmaf_model_key(metric_keys)) {
            answers.vship_beside = engine_place(gpu_probes_token()).on_engine;
        }
    }
    return answers;
}

std::vector<FallbackNote> fallback_notes(const std::vector<std::pair<std::string, std::string>>& failures,
                                         const std::vector<std::string>& calculated) {
    std::vector<std::pair<std::string, std::vector<std::string>>> by_reason;
    for (const auto& [key, why] : failures) {
        if (!contains(calculated, key)) {
            continue;  // a saved score: nothing moved to the CPU
        }
        const auto same = std::find_if(by_reason.begin(), by_reason.end(),
                                       [&why](const auto& reason) { return reason.first == why; });
        (same != by_reason.end() ? same->second : by_reason.emplace_back(why, std::vector<std::string>{}).second)
            .push_back(key);
    }
    std::vector<FallbackNote> notes;
    for (const auto& [why, keys] : by_reason) {
        const std::string reason(without_full_stop(why));
        notes.push_back({.code = "gpu_fallback",
                         .text = "The GPU check failed (" + reason + "); calculating " + metric_labels(keys, " and ") +
                                 " on the CPU",
                         .backup = BackupUsed{Backup::cpu_without_gpu, keys, reason}});
    }
    return notes;
}

namespace {

// What plan_tasks decides once, for its steps.
struct PlanContext {
    int depth = 8;  // the bit depth the videos are compared at
    // The size compared at, where VMAF's family is calculated and it is known before the run.
    std::optional<std::pair<int, int>> size;
    bool engine = true;         // the Vulkan engine scores here, or its check has not answered yet
    bool chroma_on_gpu = true;  // the engine takes VMAF YUV's U and V (chroma_vmaf_fits_gpu)
};

// The metrics to calculate, in the registry's order: those asked for that have no saved score, with their
// planes.
//
// A metric of three planes calculated here calculates its planes too,
// asked for or not: they come from the same pass at no extra cost, and
// saved (with_planes) they need no run when they are shown. VMAF YUV and
// its Y are made from VMAF and its U and V (JobRun::merged), VMAF asked
// for with them (with_metric_inputs): the U and V are calculated in their
// place.
std::vector<std::string> keys_to_calculate(const PlanInputs& inputs) {
    const auto calculated = [&inputs](std::string_view key) {
        return contains(inputs.metric_keys, key) && !inputs.saved.has(std::string(key));
    };
    std::vector<std::string> keys;
    for (const MetricDefinition& metric : metrics()) {  // the registry's order
        const std::string key(metric.key);
        const bool asked = contains(inputs.metric_keys, key) || (metric.is_plane() && calculated(metric.plane_of));
        if (asked && !inputs.saved.has(key) && key != "vmaf_yuv" && key != "vmaf_yuv_y") {
            keys.push_back(key);
        }
    }
    // PSNR YUV, PSNR YUV (MSE) and SSIM YUV whose Y is saved with its scores
    // as calculated (PSNR's or SSIM's, or their Y's: the same scores) are
    // made of it and their U and V, calculated alone (make_611): their
    // scores are the same, without a pass over the luma. Only where the U
    // and V are calculated here (saved, they are rounded).
    for (const PlanesMetric& metric : planes_metrics) {
        if (contains(keys, metric.key) && exact_luma(inputs.saved, metric.y) != nullptr && contains(keys, metric.u) &&
            contains(keys, metric.v)) {
            std::erase(keys, metric.key);
            std::erase(keys, metric.y);
        }
    }
    return keys;
}

PlanContext context_of(const PlanInputs& inputs, const std::vector<std::string>& keys) {
    PlanContext context;
    context.depth = bit_depth(analysis_pix_fmt({inputs.source.pix_fmt, inputs.test.pix_fmt}));
    if (has_vmaf_model_key(keys)) {
        context.size = planned_size(inputs.source, inputs.test, inputs.options);
    }
    context.engine = !inputs.gpu.engine || inputs.gpu.engine->on_engine;
    context.chroma_on_gpu = chroma_vmaf_fits_gpu(context.depth, inputs.options.model);
    return context;
}

// SSIMULACRA2 and Butteraugli chosen for the CPU make a task of their own,
// in the CPU's queue: in Vship's task they would be calculated after its
// GPU passes, holding the GPU meanwhile. CVVDP runs on the GPU only.
// Returns Vship's task and the CPU's.
std::pair<MetricTask, MetricTask> place_perceptual(const PlanInputs& inputs, const std::vector<std::string>& keys) {
    MetricTask vship{TaskKind::perceptual, {}};
    MetricTask perceptual_cpu{TaskKind::perceptual_cpu, {}};
    for (const std::string& key : keys) {
        if (is_perceptual_metric(key)) {
            const auto chosen = inputs.perceptual_backends.find(key);
            const bool cpu =
                is_vship_or_cpu(key) && chosen != inputs.perceptual_backends.end() && chosen->second == Device::cpu;
            (cpu ? perceptual_cpu : vship).metric_keys.push_back(key);
        }
    }
    // SSIMULACRA2 and Butteraugli on the CPU, set there or by Vship finding no GPU: one at a time in their task
    // (MetricRouting::run_on_cpu).
    perceptual_cpu.heavy_cpu = true;
    vship.heavy_cpu =
        !inputs.gpu.vship && std::any_of(vship.metric_keys.begin(), vship.metric_keys.end(), is_vship_or_cpu);
    return {std::move(vship), std::move(perceptual_cpu)};
}

// FFmpeg's task and the GPU's: VMAF, NEG and v1 where scores_on_gpu places them, the rest of the metrics that are
// not perceptual in FFmpeg's. FFmpeg's task notes the metrics the GPU's check moved to the CPU.
std::pair<MetricTask, MetricTask> place_vmaf_family(const PlanInputs& inputs, const std::vector<std::string>& keys,
                                                    const PlanContext& context) {
    const VmafOptions& options = inputs.options;
    GpuModels on_gpu;
    std::vector<std::pair<std::string, std::string>> check_failures;  // (key, why) of scores_on_gpu
    if (has_vmaf_model_key(keys)) {
        // Planned before the run, whose checks of the GPU have answered (the
        // window waits for them, the command line asks as it starts): none
        // of the run's to cancel.
        on_gpu = scores_on_gpu(contains(inputs.metric_keys, "vmaf"), contains(inputs.metric_keys, "vmaf_neg"),
                               options.model, options.vmaf_on_gpu, context.depth, context.size, gpu_probes_token(),
                               contains(inputs.metric_keys, "vmaf_v1"), options.model_v1, &check_failures,
                               inputs.gpu.vmaf ? &*inputs.gpu.vmaf : nullptr);
    }
    MetricTask ffmpeg{TaskKind::ffmpeg, {}};
    ffmpeg.fallbacks = fallback_notes(check_failures, keys);
    MetricTask gpu{TaskKind::gpu_vmaf, {}};
    for (const std::string& key : keys) {
        if (is_perceptual_metric(key)) {
            continue;  // place_perceptual's
        }
        const bool scored_on_gpu = std::any_of(on_gpu.begin(), on_gpu.end(),
                                               [&key](const auto& model) { return model.first == key; });
        (scored_on_gpu ? gpu : ffmpeg).metric_keys.push_back(key);
    }
    return {std::move(ffmpeg), std::move(gpu)};
}

// CIEDE2000, CAMBI, MS-SSIM and MS-SSIM YUV set to the GPU, where the Vulkan engine takes them, make a GPU pass
// of their own (MetricTask::engine_lane), in the GPU's queue: on the GPU beside VMAF's or Vship's tasks only
// where their weights and memory fit one pass (gpu_share.h), and the CPU-only metrics do not wait for them.
// Each pass decodes the videos itself. One it cannot take as
// known before the run (gpu_metrics_of: CAMBI with options it does not take, planned_cambi_options) stays with the
// CPU-only metrics, counted as heavy there (engine_refused): in the lane libvmaf would calculate it on the CPU
// while holding the GPU's queue. With VMAF on the CPU too: in its
// task, in the CPU's queue, they would be on the GPU beside another video's or Vship's pass.
// Returns the engine's task, its metrics taken from FFmpeg's, and the metrics the engine refused.
std::pair<MetricTask, std::vector<std::string>> take_engine_lane(const PlanInputs& inputs, const PlanContext& context,
                                                                 MetricTask& ffmpeg) {
    MetricTask engines{TaskKind::ffmpeg, {}};
    engines.engine_lane = true;
    std::vector<std::string> engine_refused;
    if (context.engine) {
        const VmafOptions& options = inputs.options;
        std::vector<std::string> candidates;
        std::copy_if(
            ffmpeg.metric_keys.begin(), ffmpeg.metric_keys.end(), std::back_inserter(candidates),
            [&options](const std::string& key) { return engine_takes_cpu_metric(key) && options.on_gpu_chosen(key); });
        if (!candidates.empty()) {
            const std::optional<std::pair<int, int>> at =
                context.size ? context.size : planned_size(inputs.source, inputs.test, options);
            const std::vector<std::string> taken = gpu_metrics_of(
                candidates, planned_cambi_options(inputs.source, inputs.test, options, at, context.depth));
            for (const std::string& key : candidates) {  // in the registry's order
                if (contains(taken, key)) {
                    engines.metric_keys.push_back(key);
                    std::erase(ffmpeg.metric_keys, key);
                } else {
                    engine_refused.push_back(key);
                }
            }
        }
    }
    // The metrics the plan sends to the GPU (MetricTask::gpu_planned): the engine lane's, and VMAF YUV's U and V
    // where the engine scores them (plan_chroma).
    engines.gpu_planned = engines.metric_keys;
    return {std::move(engines), std::move(engine_refused)};
}

// Whether a pass that scores `key` on the CPU goes at its pace, far below VMAF's on the GPU, so that it never joins
// VMAF's pass (share_decode_beside): the metrics with a GPU route that run on the CPU. Each alone at 4K on a Core
// i7-10700, in frames a second: MS-SSIM 20, CIEDE2000 41, CAMBI 148; VMAF on that PC's RTX 3070 at least 298, and the
// CPU-only metrics that do join it (PSNR, SSIM, XPSNR, PSNR-HVS) at least 312: its decoder sets their pace.
bool slow_on_cpu(const std::string& key, const TaskRoutes& routes) {
    return !heavy_cpu_unit(key, routes).empty() || (helpers_share_pairs(key) && !routes.on_vulkan(key));
}

// PSNR, SSIM, XPSNR and HDR VMAF beside VMAF on the GPU, from the GPU's decode, when both parts still run
// (score_hdr_beside, score_gpu_and_cpu). The slow ones (slow_on_cpu) stay in FFmpeg's task: the one more decode of
// the videos is little beside them, and the GPU's passes go at their own pace. Not metrics that cannot share its
// pass: in the GPU's task they would decode the videos again while holding the GPU's queue. HDR VMAF does not change
// which those are.
void share_decode_beside(const PlanInputs& inputs, const std::vector<std::string>& keys, const TaskRoutes& routes,
                         MetricTask& ffmpeg, MetricTask& gpu) {
    if (!inputs.share_decode || gpu.metric_keys.empty() ||
        !std::all_of(ffmpeg.metric_keys.begin(), ffmpeg.metric_keys.end(),
                     [](const std::string& key) { return is_cpu_metric(key) || key == "vmaf_hdr"; })) {
        return;
    }
    std::vector<std::string> slow;
    std::vector<std::string> beside;
    for (const std::string& key : ffmpeg.metric_keys) {
        (slow_on_cpu(key, routes) ? slow : beside).push_back(key);
    }
    std::vector<std::string> cpu_keys = beside;
    std::erase(cpu_keys, "vmaf_hdr");
    if (cpu_metrics_need_every_frame(cpu_keys, inputs.options.n_subsample)) {
        return;
    }
    std::vector<std::string> scored;
    for (const std::string& key : keys) {  // in the registry's order
        if (contains(gpu.metric_keys, key) || contains(beside, key)) {
            scored.push_back(key);
        }
    }
    gpu.metric_keys = std::move(scored);
    gpu.cpu_beside = std::move(beside);
    ffmpeg.metric_keys = std::move(slow);
}

// A task's metrics that have a GPU route but run on the CPU (heavy_cpu_unit), but the first, each in a task of
// FFmpeg's own (heavy_cpu, and vmaf_on_cpu as `vmaf_on_cpu` says), taken from `task_keys`; and whether
// `task_keys` kept one.
struct HeavyTasks {
    bool kept_heavy = false;
    std::vector<MetricTask> apart;
};

HeavyTasks split_heavy(std::vector<std::string>& task_keys, const TaskRoutes& routes, bool vmaf_on_cpu) {
    HeavySplit parts = split_heavy_units(task_keys, routes);
    task_keys = std::move(parts.kept);
    HeavyTasks split{parts.kept_heavy, {}};
    for (std::vector<std::string>& part : parts.apart) {
        MetricTask task{TaskKind::ffmpeg, std::move(part)};
        task.vmaf_on_cpu = vmaf_on_cpu;
        task.heavy_cpu = true;
        split.apart.push_back(std::move(task));
    }
    return split;
}

// VMAF YUV's U and V among `task_keys` are sent to the GPU (MetricTask::gpu_planned) where the engine scores
// them (heavy_cpu_unit's routes: VMAF's place is the engine, with a model and at a depth it takes).
void plan_chroma(MetricTask& task, const std::vector<std::string>& task_keys, bool vmaf_on_vulkan, bool chroma_on_gpu) {
    for (const char* key : {vmaf_u_key, vmaf_v_key}) {
        if (vmaf_on_vulkan && chroma_on_gpu && contains(task_keys, key)) {
            task.gpu_planned.emplace_back(key);
        }
    }
}

// The video's tasks, those with metrics, in the order the queues take them. The GPU's queue takes a video's
// tasks in this order: VMAF's, Vship's, then the engine's (the maintainer's choice), one that fits the pass before one
// that does not (Scheduler::take_next).
std::vector<MetricTask> assemble(MetricTask ffmpeg, std::vector<MetricTask> from_ffmpeg, MetricTask gpu,
                                 MetricTask vship, MetricTask engines, MetricTask perceptual_cpu) {
    std::vector<MetricTask> tasks;
    const auto add = [&tasks](MetricTask& task) {
        if (!task.metric_keys.empty()) {
            tasks.push_back(std::move(task));
        }
    };
    add(ffmpeg);
    std::for_each(from_ffmpeg.begin(), from_ffmpeg.end(), add);
    add(gpu);
    add(vship);
    add(engines);
    add(perceptual_cpu);
    return tasks;
}

}  // namespace

std::vector<MetricTask> plan_tasks(const PlanInputs& inputs) {
    // Each metric with a saved score is left out (the run's result takes the
    // saved one). Where the others are calculated is decided from every
    // metric asked for, saved or not, so that one calculated alone is
    // calculated where it would be with the rest, and its score is the same:
    // VMAF, NEG and v1 are placed together, on the GPU or not, as the run of
    // the whole family would place them, and the CPU's task keeps its place
    // (JobRun::execute_task).
    const std::vector<std::string> keys = keys_to_calculate(inputs);
    const PlanContext context = context_of(inputs, keys);
    auto [vship, perceptual_cpu] = place_perceptual(inputs, keys);
    auto [ffmpeg, gpu] = place_vmaf_family(inputs, keys, context);
    // The CPU's task keeps VMAF, NEG or v1 (a model file, say), and with it VMAF YUV's U and V and HDR VMAF.
    const bool vmaf_on_cpu = has_vmaf_model_key(ffmpeg.metric_keys);
    auto [engines, engine_refused] = take_engine_lane(inputs, context, ffmpeg);
    // At most one metric that has a GPU route but runs on the CPU in a task (heavy_cpu_unit): FFmpeg's task keeps
    // the first with the CPU-only metrics, and each other one is calculated in a task of FFmpeg's own. The CPU's
    // task with VMAF, NEG or v1 keeps VMAF YUV's U and V and HDR VMAF on the CPU (JobRun::execute_task), and so do
    // the tasks split from it; CAMBI, CIEDE2000 and MS-SSIM go where they are set (TaskRoutes).
    const bool vmaf_on_vulkan = inputs.options.vmaf_on_gpu && context.engine && !vmaf_on_cpu;
    const TaskRoutes routes{inputs.options, context.engine, vmaf_on_vulkan, context.chroma_on_gpu, engine_refused};
    share_decode_beside(inputs, keys, routes, ffmpeg, gpu);
    ffmpeg.vmaf_on_cpu = vmaf_on_cpu;
    HeavyTasks from_ffmpeg = split_heavy(ffmpeg.metric_keys, routes, vmaf_on_cpu);
    ffmpeg.heavy_cpu = from_ffmpeg.kept_heavy;
    plan_chroma(ffmpeg, ffmpeg.metric_keys, vmaf_on_vulkan, context.chroma_on_gpu);
    plan_chroma(gpu, gpu.cpu_beside, vmaf_on_vulkan, context.chroma_on_gpu);
    gpu.feeds_vship = inputs.share_vship && inputs.gpu.vship_beside;
    return assemble(std::move(ffmpeg), std::move(from_ffmpeg.apart), std::move(gpu), std::move(vship),
                    std::move(engines), std::move(perceptual_cpu));
}

std::vector<MetricTask> arrange_gpu_tasks(std::vector<MetricTask> tasks, bool together, int width, int height,
                                          double fps, bool deep) {
    std::vector<MetricTask> arranged;
    arranged.reserve(tasks.size() + 2);
    const auto add = [&](MetricTask task) {
        if (task.on_gpu() || task.engine_lane) {
            task.gpu_cost = gpu_task_cost(task.kind == TaskKind::perceptual, task.metric_keys, width, height,
                                          task.heavy_cpu, fps, deep);
        }
        arranged.push_back(std::move(task));
    };
    for (MetricTask& task : tasks) {
        if (task.kind != TaskKind::perceptual || together) {
            add(std::move(task));
            continue;
        }
        for (const std::string& key : task.metric_keys) {
            MetricTask one = task;
            one.metric_keys = {key};
            add(std::move(one));
        }
    }
    return arranged;
}

std::vector<MetricTask> share_vmafs_pass(std::vector<MetricTask> tasks, int capacity, bool cvvdp_joins, int width,
                                         int height, bool deep) {
    const auto vmaf = std::ranges::find_if(tasks, [](const MetricTask& task) { return task.feeds_vship; });
    if (vmaf == tasks.end() || capacity == gpu_pass_alone || vmaf->gpu_cost.weight >= gpu_runs_alone_weight) {
        return tasks;
    }
    // One process: its decoders and its device are there once.
    const int process_mb = gpu_task_cost(true, {}, width, height, false, 0, deep).memory_mb;
    GpuCost& cost = vmaf->gpu_cost;
    int heaviest = cost.weight;
    for (MetricTask& vship : tasks) {
        if (vship.kind != TaskKind::perceptual || (contains(vship.metric_keys, "cvvdp") && !cvvdp_joins)) {
            continue;
        }
        vship.memory_beside_mb = vship.gpu_cost.memory_mb - process_mb;
        vship.stands_by_for = std::exchange(vship.metric_keys, {});
        append(vmaf->vship_beside, vship.stands_by_for);
        append(vmaf->metric_keys, vship.stands_by_for);
        heaviest = std::max(heaviest, vship.gpu_cost.weight);
        cost.weight += vship.gpu_cost.weight;
        cost.memory_mb += vship.memory_beside_mb;
        cost.beside = cost.weight - heaviest;
    }
    return tasks;
}

bool vmafs_pass_has_cvvdps_frames(const VmafOptions& options) {
    const ComparedRange range = options.compared_range();
    return options.n_subsample == 1 && (range.whole() || range.in_seconds());
}

}  // namespace vml
