#include "vml/pass_sampling.h"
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
#include "vml/metric_places.h"
#include "vml/metrics.h"
#include "vml/options.h"
#include "vml/python_text.h"
#include "vml/run_checks.h"
#include "vml/task_kinds.h"
#include "vml/video.h"
#include "vml/vship.h"
#include "vml/vship_run.h"
#include "yuv_scores.h"

namespace vml {

namespace job_parts {

// Returns the comparison dimensions when known before the run (no crop or manual crop);
// auto-cropped dimensions are only known after black-bar detection.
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
            // Unknown; the run itself will report the invalid crop error.
        }
    }
    return std::nullopt;
}

// The Vship versions that `metric_keys` need: those of the metrics Vship scores, but where the CPU was chosen (the GPU
// when unspecified).
std::set<VshipBuild> vship_builds_for(const VmafOptions& options, const std::vector<std::string>& metric_keys,
                                      const MetricBackends& metric_backends) {
    std::set<VshipBuild> builds;
    for (const std::string& key : metric_keys) {
        const auto chosen = metric_backends.find(key);
        if (is_vship_metric(key) && (chosen == metric_backends.end() || chosen->second != Device::cpu)) {
            builds.insert(options.devices.vship_build(key));
        }
    }
    return builds;
}

}  // namespace job_parts

using namespace job_parts;

namespace {

// Routing predicate for metrics that can run on the Vulkan engine (cpu_plan, hdr_plan):
// CAMBI, CIEDE2000, and MS-SSIM when enabled on GPU and not refused by the engine
// (e.g., CAMBI on lower-bit-depth or upscaled encodes), plus VMAF YUV chroma and HDR VMAF
// features unless VMAF fell back to the CPU (`vmaf_fell_back`), and where `chroma_on_gpu` allows it.
struct TaskRoutes {
    const VmafOptions& options;
    bool engine = false;
    bool vmaf_fell_back = false;
    bool chroma_on_gpu = false;
    const std::vector<std::string>& engine_refused;

    bool on_vulkan(std::string_view key) const {
        const bool refused = vulkan_engine_supports(key) ? contains(engine_refused, key)
                             : is_chroma_vmaf(key)       ? vmaf_fell_back || !chroma_on_gpu
                                                         : vmaf_fell_back;
        return engine && options.devices.on_gpu(key) && !refused;
    }

    // Whether HDR VMAF or VMAF YUV's U and V, which a CPU task can hold, are on the GPU among `keys`.
    bool vmaf_features_on_vulkan(const std::vector<std::string>& keys) const {
        return std::ranges::any_of(keys, [this](const std::string& key) {
            return (key == "vmaf_hdr" || is_chroma_vmaf(key)) && on_vulkan(key);
        });
    }
};

// Computes planned CAMBI options before the run using manual crop and known dimensions
// (or bit depth alone when auto-crop is pending, leaving the rest to CpuScorer).
std::vector<std::pair<std::string, std::string>> planned_cambi_options(const VideoInfo& source, const VideoInfo& test,
                                                                       const VmafOptions& options,
                                                                       std::optional<std::pair<int, int>> at,
                                                                       int depth) {
    std::optional<CropBox> crop;
    if (options.crop_mode == CropMode::manual && !options.resample_test) {
        try {
            crop = box_from_edges(options.manual_test_crop, test, "the test video");
        } catch (const CropEntryError&) {
            // Unknown; the run itself will report the invalid crop error (see planned_size).
        }
    }
    const CambiInput cambi = cambi_input(source, test, crop);
    const auto [width, height] = at.value_or(std::pair(cambi.width, cambi.height));
    return cambi_options(cambi, width, height, depth);
}

// Returns a grouping unit ID if `key` is a heavy GPU-capable metric running on CPU, or ""
// otherwise. At 4K on a Core Ultra 9 285K, VMAF took 5,603 MB, CAMBI 2,233 MB, and CIEDE2000
// 1,250 MB vs 92-1,684 MB for CPU-only metrics. VMAF YUV U and V share one unit ("vmaf_yuv").
std::string heavy_cpu_unit(const std::string& key, const TaskRoutes& routes) {
    if (is_vmaf_model_key(key)) {
        return key;  // Only called for CPU task keys; GPU tasks score VMAF on GPU.
    }
    if (is_chroma_vmaf(key)) {
        return routes.on_vulkan(key) ? "" : "vmaf_yuv";
    }
    // Keep CPU MS-SSIM in the main CPU task: libvmaf's helper threads parallelize pairs
    // (cpu_threads), and splitting it out would require an extra decode pass.
    if (helpers_share_pairs(key)) {
        return "";
    }
    if (key == "vmaf_hdr" || key == "cambi" || key == "ciede2000") {
        return routes.on_vulkan(key) ? "" : key;
    }
    return "";
}

// Result of separating heavy CPU metric units beyond the first into their own tasks.
struct HeavySplit {
    std::vector<std::string> kept;
    bool kept_heavy = false;
    std::vector<std::vector<std::string>> apart;
};

HeavySplit split_heavy_units(const std::vector<std::string>& keys, const TaskRoutes& routes) {
    HeavySplit split;
    std::vector<std::string> units;  // Encountered heavy units in order of first appearance.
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
        return follows_vulkan_engine(key) && options.devices.on_gpu(key);
    });
}

namespace {

// Returns whether VMAF and Vship can share one process on `device` (GpuDecoder::feeds_two_libraries).
// Apple GPUs lack a GpuVendor enum value and are identified by their "Apple " name prefix.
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
                            const MetricBackends& metric_backends) {
    GpuAnswers answers;
    if (plan_asks_vulkan_engine(options, metric_keys)) {
        answers.engine = engine_place(gpu_probes_token());
    }
    const bool vulkan_host = plan_asks_vulkan_engine(options, metric_keys) ||
                             std::ranges::any_of(metric_keys, [&options](const std::string& key) {
                                 return is_vmaf_model_key(key) && options.devices.on_gpu(key);
                             });
    for (const VshipBuild build : vship_builds_for(options, metric_keys, metric_backends)) {
        const std::optional<VshipDevice> device = detect_vship_device(build, gpu_probes_token()).first;
        if (!device) {
            answers.vship_missing.insert(build);
        } else if (build == VshipBuild::fast && takes_two_libraries(*device) && vulkan_host) {
            answers.vship_beside = engine_place(gpu_probes_token()).on_engine;
            const GpuDecoder* maker = decoder_of_vendor(device->vendor.value_or(GpuVendor::none));
            answers.shares_when_serial = maker && maker->shares_when_serial;
        }
    }
    return answers;
}

std::vector<FallbackNote> fallback_notes(const std::vector<std::pair<std::string, std::string>>& failures,
                                         const std::vector<std::string>& calculated) {
    std::vector<std::pair<std::string, std::vector<std::string>>> by_reason;
    for (const auto& [key, why] : failures) {
        if (!contains(calculated, key)) {
            continue;  // Already saved; not actually moved to CPU.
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

// Precomputed planning inputs shared across plan_tasks() stages.
struct PlanContext {
    int depth = 8;  // Comparison bit depth
    // Comparison dimensions when VMAF-family metrics are requested and size is known upfront.
    std::optional<std::pair<int, int>> size;
    bool engine = true;         // True if Vulkan engine is available (or probe not yet complete)
    bool chroma_on_gpu = true;  // True if Vulkan engine supports VMAF YUV U/V (chroma_vmaf_fits_gpu)
};

// Returns uncached metrics to compute, in registry order, including dependent planes.
// Multi-plane metrics compute all planes together at no extra cost so they are cached
// together. VMAF YUV and its Y plane are assembled from VMAF + U/V (JobRun::merged),
// so only U and V are scheduled directly.
std::vector<std::string> keys_to_calculate(const PlanInputs& inputs) {
    const auto calculated = [&inputs](std::string_view key) {
        return contains(inputs.metric_keys, key) && !inputs.saved.has(std::string(key));
    };
    std::vector<std::string> keys;
    for (const MetricDefinition& metric : metrics()) {  // Preserve registry order.
        const std::string key(metric.key);
        const bool asked = contains(inputs.metric_keys, key) || (metric.is_plane() && calculated(metric.plane_of));
        if (asked && !inputs.saved.has(key) && key != "vmaf_yuv" && key != "vmaf_yuv_y") {
            keys.push_back(key);
        }
    }
    // If exact (unrounded) luma scores are already saved for PSNR/SSIM YUV and U/V still
    // need computing, skip re-running luma and combine via make_611 later.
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

struct DirectTasks {
    std::vector<MetricTask> vship;  // one for each version, as one process loads one Vship
    MetricTask direct_cpu{TaskKind::direct_builtin, {}};
    std::vector<MetricTask> structural;  // those on the GPU, then those on the CPU
};

// Splits perceptual metrics into GPU Vship, slow CPU perceptual (SSIMULACRA2/Butteraugli, kept
// separate), and structural metrics (3-SSIM/HDR PU21, eligible to share a decode pass).
DirectTasks place_direct_metrics(const PlanInputs& inputs, const std::vector<std::string>& keys,
                                 const PlanContext& context) {
    DirectTasks out;
    MetricTask structural_gpu{TaskKind::direct_builtin, {}};
    MetricTask structural_cpu{TaskKind::direct_builtin, {}};
    const auto vship_task = [&out](VshipBuild build) -> MetricTask& {
        const auto same = std::ranges::find(out.vship, build, &MetricTask::vship_build);
        if (same != out.vship.end()) {
            return *same;
        }
        MetricTask& task = out.vship.emplace_back(TaskKind::vship_gpu);
        task.vship_build = build;
        return task;
    };
    for (const std::string& key : keys) {
        if (!is_direct_metric(key)) {
            continue;
        }
        if (is_structural(key)) {
            const bool on_gpu = context.engine && inputs.options.devices.on_gpu(key);
            (on_gpu ? structural_gpu : structural_cpu).metric_keys.push_back(key);
            continue;
        }
        const auto chosen = inputs.metric_backends.find(key);
        const bool cpu = is_vship_or_cpu(key) && chosen != inputs.metric_backends.end() &&
                         chosen->second == Device::cpu;
        (cpu ? out.direct_cpu : vship_task(inputs.options.devices.vship_build(key))).metric_keys.push_back(key);
    }
    out.direct_cpu.heavy_cpu = true;
    structural_gpu.gpu_planned = structural_gpu.metric_keys;
    structural_cpu.heavy_cpu = true;
    for (MetricTask* task : {&structural_gpu, &structural_cpu}) {
        if (!task->metric_keys.empty()) {
            out.structural.push_back(std::move(*task));
        }
    }
    for (MetricTask& task : out.vship) {
        task.heavy_cpu = inputs.gpu.vship_missing.contains(task.vship_build) &&
                         std::ranges::any_of(task.metric_keys, is_vship_or_cpu);
    }
    return out;
}

struct VmafTasks {
    MetricTask ffmpeg{TaskKind::ffmpeg, {}};
    MetricTask gpu{TaskKind::gpu_vmaf, {}};
    // The VMAF models set to the CPU. They are in no task yet, so that where the other metrics go does not depend on
    // them (add_cpu_models).
    std::vector<std::string> cpu_models;
};

// Partitions non-perceptual metrics into an FFmpeg/CPU task and a GPU VMAF task using
// scores_on_gpu(), recording fallback notes for any GPU checks that failed.
VmafTasks place_vmaf_family(const PlanInputs& inputs, const std::vector<std::string>& keys,
                            const PlanContext& context) {
    const VmafOptions& options = inputs.options;
    const auto offered = [&](const char* key) {
        return contains(inputs.metric_keys, key) && options.devices.on_gpu(key);
    };
    GpuModels on_gpu;
    std::vector<std::pair<std::string, std::string>> check_failures;  // (metric key, failure reason)
    if (has_vmaf_model_key(keys)) {
        // GPU probes have already completed before planning; use the non-run probe token.
        on_gpu = scores_on_gpu(offered("vmaf"), offered("vmaf_neg"), options.model, context.depth, context.size,
                               gpu_probes_token(), offered("vmaf_v1"), options.model_v1, &check_failures,
                               inputs.gpu.vmaf ? &*inputs.gpu.vmaf : nullptr);
    }
    VmafTasks tasks;
    tasks.ffmpeg.fallbacks = fallback_notes(check_failures, keys);
    for (const std::string& key : keys) {
        if (is_direct_metric(key)) {
            continue;  // Handled by place_direct_metrics().
        }
        const bool scored_on_gpu = std::any_of(on_gpu.begin(), on_gpu.end(),
                                               [&key](const auto& model) { return model.first == key; });
        const bool set_to_cpu = is_vmaf_model_key(key) && !options.devices.on_gpu(key);
        (scored_on_gpu ? tasks.gpu.metric_keys
         : set_to_cpu  ? tasks.cpu_models
                       : tasks.ffmpeg.metric_keys)
            .push_back(key);
    }
    return tasks;
}

// Extracts GPU-eligible CPU-family metrics (CIEDE2000, CAMBI, MS-SSIM, MS-SSIM YUV) from
// `ffmpeg` into a dedicated GPU engine lane (`MetricTask::engine_lane`) so they share the
// GPU queue properly without blocking CPU-only metrics. Metrics the engine cannot accept
// (e.g., CAMBI with unsupported options) stay in `ffmpeg` and are returned in `engine_refused`.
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
            [&options](const std::string& key) { return vulkan_engine_supports(key) && options.devices.on_gpu(key); });
        if (!candidates.empty()) {
            const std::optional<std::pair<int, int>> at =
                context.size ? context.size : planned_size(inputs.source, inputs.test, options);
            const std::vector<std::string> taken = gpu_metrics_of(
                candidates, planned_cambi_options(inputs.source, inputs.test, options, at, context.depth));
            for (const std::string& key : candidates) {  // Preserve registry order.
                if (contains(taken, key)) {
                    engines.metric_keys.push_back(key);
                    std::erase(ffmpeg.metric_keys, key);
                } else {
                    engine_refused.push_back(key);
                }
            }
        }
    }
    // Record metrics planned for GPU execution (VMAF YUV U/V are added separately in plan_chroma).
    engines.gpu_planned = engines.metric_keys;
    return {std::move(engines), std::move(engine_refused)};
}

// Returns true if `key` runs on CPU slowly enough to bottleneck GPU VMAF if paired in a
// shared decode pass (4K i7-10700: MS-SSIM 20 fps, CIEDE2000 41, CAMBI 148 vs RTX 3070
// VMAF >=298 and fast CPU metrics PSNR/SSIM/XPSNR/PSNR-HVS >=312).
bool slow_on_cpu(const std::string& key, const TaskRoutes& routes) {
    return !heavy_cpu_unit(key, routes).empty() || (helpers_share_pairs(key) && !routes.on_vulkan(key));
}

// Moves fast CPU metrics (PSNR, SSIM, XPSNR, PSNR-HVS) and HDR VMAF into the GPU VMAF
// task to share its decoded frames, leaving slow CPU metrics in `ffmpeg` so they don't
// stall the GPU queue. HDR and resolution tests keep their independent XPSNR pass.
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
    if (cpu_metrics_need_every_frame(cpu_keys, inputs.options.n_subsample) &&
        (inputs.options.resample_test || contains(beside, "vmaf_hdr"))) {
        return;
    }
    std::vector<std::string> scored;
    for (const std::string& key : keys) {  // Preserve registry order.
        if (contains(gpu.metric_keys, key) || contains(beside, key)) {
            scored.push_back(key);
        }
    }
    gpu.metric_keys = std::move(scored);
    gpu.beside_vmaf = std::move(beside);
    ffmpeg.metric_keys = std::move(slow);
}

// Splits additional heavy CPU metric units (beyond the first) out of `task_keys` into
// standalone FFmpeg tasks marked `heavy_cpu`.
struct HeavyTasks {
    bool kept_heavy = false;
    std::vector<MetricTask> apart;
};

HeavyTasks split_heavy(std::vector<std::string>& task_keys, const TaskRoutes& routes) {
    HeavySplit parts = split_heavy_units(task_keys, routes);
    task_keys = std::move(parts.kept);
    HeavyTasks split{parts.kept_heavy, {}};
    for (std::vector<std::string>& part : parts.apart) {
        MetricTask task{TaskKind::ffmpeg, std::move(part)};
        task.heavy_cpu = true;
        split.apart.push_back(std::move(task));
    }
    return split;
}

// Marks VMAF YUV U and V in `task.gpu_planned` when the Vulkan engine will score them.
void plan_chroma(MetricTask& task, const std::vector<std::string>& task_keys, const TaskRoutes& routes) {
    for (const char* key : {vmaf_u_key, vmaf_v_key}) {
        if (contains(task_keys, key) && routes.on_vulkan(key)) {
            task.gpu_planned.emplace_back(key);
        }
    }
}

// Assembles non-empty tasks in queue priority order. On the GPU queue, tasks are ordered:
// VMAF, Vship, then engine lane (Scheduler::take_next still prefers tasks that fit capacity).
std::vector<MetricTask> assemble(MetricTask ffmpeg, std::vector<MetricTask> from_ffmpeg, MetricTask gpu,
                                 MetricTask engines, DirectTasks direct) {
    std::vector<MetricTask> tasks;
    const auto add = [&tasks](MetricTask& task) {
        if (!task.metric_keys.empty()) {
            tasks.push_back(std::move(task));
        }
    };
    add(ffmpeg);
    std::for_each(from_ffmpeg.begin(), from_ffmpeg.end(), add);
    add(gpu);
    std::ranges::for_each(direct.vship, add);
    add(engines);
    add(direct.direct_cpu);
    std::ranges::for_each(direct.structural, add);
    return tasks;
}

// Adds the VMAF models set to the CPU to the CPU's task, or, where that task has metrics on the GPU, plans each as a
// task of its own: in it, they would hold the GPU for as long as they take.
void add_cpu_models(const std::vector<std::string>& models, const std::vector<std::string>& keys,
                    const TaskRoutes& routes, MetricTask& ffmpeg, std::vector<MetricTask>& apart) {
    if (routes.vmaf_features_on_vulkan(ffmpeg.metric_keys)) {
        for (const std::string& model : models) {
            MetricTask task{TaskKind::ffmpeg, {model}};
            task.heavy_cpu = true;
            apart.push_back(std::move(task));
        }
        return;
    }
    std::vector<std::string> all;
    std::ranges::copy_if(keys, std::back_inserter(all), [&](const std::string& key) {  // Preserve registry order.
        return contains(ffmpeg.metric_keys, key) || contains(models, key);
    });
    ffmpeg.metric_keys = std::move(all);
}

}  // namespace

std::vector<MetricTask> plan_tasks(const PlanInputs& inputs) {
    // Exclude already-saved metrics from execution, but decide device placement from the full
    // requested set so partial re-runs route identically and produce matching scores.
    const std::vector<std::string> keys = keys_to_calculate(inputs);
    const PlanContext context = context_of(inputs, keys);
    DirectTasks direct = place_direct_metrics(inputs, keys, context);
    auto [ffmpeg, gpu, cpu_models] = place_vmaf_family(inputs, keys, context);
    // Keep VMAF YUV U/V and HDR VMAF on the CPU too where a VMAF model set to the GPU fell back to it.
    const bool vmaf_fell_back = has_vmaf_model_key(ffmpeg.metric_keys);
    auto [engines, engine_refused] = take_engine_lane(inputs, context, ffmpeg);
    const TaskRoutes routes{inputs.options, context.engine, vmaf_fell_back, context.chroma_on_gpu, engine_refused};
    // When HDR VMAF runs without main VMAF, keep Vulkan engine metrics in the same pass
    // (score_hdr_beside) so both videos are decoded once. Not if the CPU's VMAF models are to join that pass.
    if (gpu.metric_keys.empty() && !vmaf_fell_back && contains(ffmpeg.metric_keys, "vmaf_hdr") &&
        (cpu_models.empty() || routes.vmaf_features_on_vulkan(ffmpeg.metric_keys)) &&
        !engines.metric_keys.empty() && inputs.share_decode &&
        !PassSampling(engines.metric_keys, inputs.options.n_subsample).changes_lane_step()) {
        std::vector<std::string> merged;
        for (const std::string& key : keys) {
            if (contains(ffmpeg.metric_keys, key) || contains(engines.metric_keys, key)) {
                merged.push_back(key);
            }
        }
        ffmpeg.metric_keys = std::move(merged);
        append(ffmpeg.gpu_planned, engines.gpu_planned);
        engines.metric_keys.clear();
        engines.gpu_planned.clear();
    }
    // Beside GPU VMAF, the CPU's models come in only once its pass has taken the fast metrics along.
    std::vector<MetricTask> models_apart;
    if (gpu.metric_keys.empty()) {
        add_cpu_models(std::exchange(cpu_models, {}), keys, routes, ffmpeg, models_apart);
    }
    // PSNR reuses XPSNR's squared errors. Only combine light luma metrics at
    // full rate. Expensive CPU metrics must keep their original sample step.
    bool separate_xpsnr = false;
    if (inputs.options.n_subsample > 1 && ffmpeg.metric_keys.size() > 1 && contains(ffmpeg.metric_keys, "xpsnr")) {
        const bool light = std::ranges::all_of(ffmpeg.metric_keys, [](const std::string& key) {
            return key == "psnr" || key == "ssim" || key == "xpsnr";
        });
        separate_xpsnr = !light || !inputs.share_decode || inputs.options.resample_test.has_value();
        if (separate_xpsnr) {
            std::erase(ffmpeg.metric_keys, "xpsnr");
        }
    }
    share_decode_beside(inputs, keys, routes, ffmpeg, gpu);
    if (!cpu_models.empty()) {
        if (inputs.options.n_subsample > 1 && std::erase(ffmpeg.metric_keys, "xpsnr") > 0) {
            separate_xpsnr = true;  // It scores every frame, and the models would with it.
        }
        add_cpu_models(cpu_models, keys, routes, ffmpeg, models_apart);
    }
    // Keep at most one heavy CPU-routed metric per FFmpeg task, splitting any additional ones into their own tasks.
    HeavyTasks from_ffmpeg = split_heavy(ffmpeg.metric_keys, routes);
    append(from_ffmpeg.apart, models_apart);
    if (separate_xpsnr) {
        from_ffmpeg.apart.push_back(MetricTask{TaskKind::ffmpeg, {"xpsnr"}});
    }
    ffmpeg.heavy_cpu = from_ffmpeg.kept_heavy;
    ffmpeg.reserve_hdr = contains(ffmpeg.metric_keys, "vmaf_hdr") && routes.on_vulkan("vmaf_hdr");
    plan_chroma(ffmpeg, ffmpeg.metric_keys, routes);
    plan_chroma(gpu, gpu.beside_vmaf, routes);
    // Allow GPU VMAF, Vulkan engine lane, HDR VMAF, or a light CPU pass to host Vship, Vulkan
    // engine, and structural metrics in one decode pass (governed by MetricDefinition::decode_sharing).
    const auto all_share = [depth = context.depth](const std::vector<std::string>& metric_keys) {
        return !metric_keys.empty() &&
               std::ranges::all_of(metric_keys, [depth](const std::string& key) { return can_share_decode(key, depth); });
    };
    const auto fast_vship = std::ranges::find(direct.vship, VshipBuild::fast, &MetricTask::vship_build);
    const bool vship_fits =
        inputs.gpu.vship_beside && fast_vship != direct.vship.end() && all_share(fast_vship->metric_keys);
    const bool structural_fits =
        std::ranges::any_of(direct.structural, all_share, &MetricTask::metric_keys) &&
        structural_can_share(inputs.metric_keys, inputs.source, inputs.test, inputs.options);
    // HDR VMAF's features or VMAF YUV's U and V: a pass of the CPU's that decodes for the GPU as well.
    const bool ffmpeg_feeds_vulkan = ffmpeg.reserve_hdr || (!ffmpeg.gpu_planned.empty() && !ffmpeg.heavy_cpu);
    // XPSNR scores every frame, and with it its whole pass: one that skips frames for the others hosts none of them.
    // GPU VMAF's pass skips frames for each metric by itself.
    const auto scores_every_frame = [&inputs](const MetricTask& task) {
        return PassSampling(task.metric_keys, inputs.options.n_subsample).changes_lane_step();
    };
    if (!gpu.metric_keys.empty()) {
        gpu.hosts_side_scorers = inputs.share_side_scorers && (vship_fits || structural_fits);
        gpu.hosts_engine_lane = !engines.metric_keys.empty() && inputs.share_decode && !inputs.options.resample_test &&
                                !decodes_on_vvdec_vulkan(inputs.source, inputs.options) &&
                                !decodes_on_vvdec_vulkan(inputs.test, inputs.options);
    } else if (!engines.metric_keys.empty()) {
        engines.hosts_side_scorers =
            inputs.share_side_scorers && !scores_every_frame(engines) && (vship_fits || structural_fits);
    } else if (scores_every_frame(ffmpeg)) {
        ffmpeg.hosts_side_scorers = false;
    } else if (ffmpeg_feeds_vulkan && inputs.share_side_scorers && (vship_fits || structural_fits)) {
        ffmpeg.hosts_side_scorers = true;
    } else if (!ffmpeg.metric_keys.empty() && !ffmpeg.heavy_cpu && structural_fits && inputs.share_decode) {
        ffmpeg.hosts_side_scorers = true;
    }
    return assemble(std::move(ffmpeg), std::move(from_ffmpeg.apart), std::move(gpu), std::move(engines),
                    std::move(direct));
}

DeviceChoices devices_in(const MetricTask& task, DeviceChoices chosen) {
    for (const std::string& key : task.metric_keys) {
        const bool left_to_cpu =
            is_vmaf_model_key(key)                       ? task.kind != TaskKind::gpu_vmaf
            : key == "vmaf_hdr"                          ? task.kind != TaskKind::gpu_vmaf && !task.reserve_hdr
            : is_chroma_vmaf(key) || is_structural(key) ? !contains(task.gpu_planned, key)
                                                         : false;
        if (left_to_cpu) {
            chosen.set(key, MetricDevice::cpu);
        }
    }
    return chosen;
}

std::vector<MetricTask> arrange_gpu_tasks(std::vector<MetricTask> tasks, bool together, int width, int height,
                                          double fps, bool deep) {
    std::vector<MetricTask> arranged;
    arranged.reserve(tasks.size() + 2);
    const auto add = [&](MetricTask task) {
        if (task.reserves_gpu()) {
            auto keys = (task.kind == TaskKind::ffmpeg && !task.engine_lane) || task.kind == TaskKind::direct_builtin
                            ? task.gpu_planned
                            : task.metric_keys;
            if (task.reserve_hdr) {
                keys.emplace_back("vmaf_hdr");
            }
            task.gpu_cost = gpu_task_cost(task.kind == TaskKind::vship_gpu, keys, width, height,
                                          task.heavy_cpu, fps, deep);
        }
        arranged.push_back(std::move(task));
    };
    for (MetricTask& task : tasks) {
        if (task.kind != TaskKind::vship_gpu || together) {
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

std::vector<MetricTask> merge_shared_passes(std::vector<MetricTask> tasks, bool can_share, bool cvvdp_joins, int width,
                                         int height, bool deep, bool share_engine, int bit_depth,
                                         bool share_structural) {
    const auto host = std::ranges::find_if(tasks, &MetricTask::hosts_others);
    if ((!can_share && !share_engine && !share_structural) || host == tasks.end() ||
        host->gpu_cost.weight >= gpu_runs_alone_weight) {
        return tasks;
    }
    // Subtract shared per-process overhead (decoders + GPU context) since both run in one process.
    const int process_mb = gpu_task_cost(true, {}, width, height, false, 0, deep).memory_mb;
    const int base_mb = gpu_task_cost(false, {}, width, height, false, 0, deep).memory_mb;
    GpuCost& cost = host->gpu_cost;
    int heaviest = cost.weight;
    const auto task_shares = [bit_depth](const MetricTask& task) {
        return !task.metric_keys.empty() &&
               std::ranges::all_of(task.metric_keys, [bit_depth](const std::string& key) {
                   return can_share_decode(key, bit_depth);
               });
    };
    // Only Vship-fast: a pass loads no other Vship.
    if (can_share && host->hosts_side_scorers && (host->kind == TaskKind::gpu_vmaf || host->reserves_gpu())) {
        for (MetricTask& vship : tasks) {
            if (vship.kind != TaskKind::vship_gpu || vship.vship_build != VshipBuild::fast || !task_shares(vship) ||
                (contains(vship.metric_keys, "cvvdp") && !cvvdp_joins)) {
                continue;
            }
            vship.memory_beside_mb = vship.gpu_cost.memory_mb - process_mb;
            vship.stands_by_for = std::exchange(vship.metric_keys, {});
            append(host->vship_beside, vship.stands_by_for);
            append(host->metric_keys, vship.stands_by_for);
            heaviest = std::max(heaviest, vship.gpu_cost.weight);
            cost.weight += vship.gpu_cost.weight;
            cost.memory_mb += vship.memory_beside_mb;
            cost.beside = cost.weight - heaviest;
        }
    }
    // The side scorer can also feed a Vulkan metric lane from the same pictures (including 12-bit).
    // Keep its original task for a low-memory hand-off at dispatch.
    if (share_engine && host->hosts_engine_lane) {
        const auto lane = std::ranges::find_if(tasks, &MetricTask::engine_lane);
        if (lane != tasks.end()) {
            lane->memory_beside_mb = lane->gpu_cost.memory_mb - base_mb;
            lane->stands_by_for = std::exchange(lane->metric_keys, {});
            append(host->metric_keys, lane->stands_by_for);
            append(host->gpu_planned, lane->gpu_planned);
            heaviest = std::max(heaviest, lane->gpu_cost.weight);
            cost.memory_mb += lane->memory_beside_mb;
            cost.weight += lane->gpu_cost.weight;
            cost.beside = cost.weight - heaviest;
        }
    }
    // Structural metrics (3-SSIM, HDR PU21) share decoded frames whenever their sharing policy allows.
    if (share_structural && host->hosts_side_scorers) {
        const auto is_structural_task = [&task_shares](const MetricTask& task) {
            return task.kind == TaskKind::direct_builtin && task_shares(task) &&
                   std::ranges::all_of(task.metric_keys, [](const std::string& key) {
                       return scorer_of(key) == MetricScorer::structural;
                   });
        };
        for (MetricTask& structural : tasks) {
            if (!is_structural_task(structural)) {
                continue;
            }
            // A pass of CPU metrics alone counts no GPU memory yet, so the first GPU metrics bring the base with them.
            const int counted_mb = cost.memory_mb > 0 ? base_mb : 0;
            structural.memory_beside_mb = std::max(0, structural.gpu_cost.memory_mb - counted_mb);
            structural.stands_by_for = std::exchange(structural.metric_keys, {});
            append(host->structural_beside, structural.stands_by_for);
            append(host->metric_keys, structural.stands_by_for);
            append(host->gpu_planned, structural.gpu_planned);
            if (structural.gpu_cost.weight > 0) {
                heaviest = std::max(heaviest, structural.gpu_cost.weight);
                cost.memory_mb += structural.memory_beside_mb;
                cost.weight += structural.gpu_cost.weight;
                cost.beside = cost.weight - heaviest;
            }
        }
    }
    return tasks;
}

bool vmafs_pass_has_cvvdps_frames(const VmafOptions& options, const VideoInfo& source, const VideoInfo& test) {
    if (options.n_subsample != 1) {
        return false;
    }
    const ComparedRange range = options.compared_range();
    if (range.whole() || range.in_seconds()) {
        return true;
    }
    if (!(source.fps > 0)) {
        return false;
    }
    const FrameRange available = run_range(options, source, true);
    const FrameRange needed = vship_ranges(options, source, test, 1, {"cvvdp"}).pass;
    return available.decode_start <= needed.decode_start &&
           (!available.decode_end || (needed.decode_end && *available.decode_end >= *needed.decode_end));
}

}  // namespace vml
