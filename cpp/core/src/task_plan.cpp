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
#include "vml/chroma_vmaf.h"
#include "vml/crop_detect.h"
#include "vml/device.h"
#include "vml/ffmpeg_run.h"
#include "vml/geometry.h"
#include "vml/gpu_cpu_metrics.h"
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

namespace {

// Whether `key` is SSIMULACRA2 or Butteraugli: Vship's on the GPU, the app's own engines' on the CPU.
bool vship_or_cpu(const std::string& key) { return scorer_of(key) == MetricScorer::vship_or_cpu; }

}  // namespace

// Whether `metric_keys` has SSIMULACRA2 or Butteraugli set to the GPU (the GPU where not given), which run on the
// CPU when their Vship build has none.
bool perceptual_on_vship(const std::vector<std::string>& metric_keys, const PerceptualBackends& perceptual_backends) {
    return std::any_of(metric_keys.begin(), metric_keys.end(), [&](const std::string& key) {
        const auto chosen = perceptual_backends.find(key);
        return vship_or_cpu(key) &&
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
// CAMBI, CIEDE2000 and MS-SSIM set to the GPU that the engine will not take (gpu_metrics_of: CIEDE2000 at an odd
// size, CAMBI of an encode of fewer bits or scaled up), which libvmaf calculates on the CPU.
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
    if (key == vmaf_u_key || key == vmaf_v_key) {
        return routes.on_vulkan(key) && routes.chroma_on_gpu ? "" : "vmaf_yuv";
    }
    // MS-SSIM on the CPU stays with the CPU-only metrics, as before its GPU route: libvmaf's helper threads split
    // its pairs (cpu_threads), and a task of its own would decode the videos again.
    if (metric_definition(key).route_choice == RouteChoice::ms_ssim) {  // MS-SSIM, MS-SSIM YUV and its planes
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

GpuAnswers plan_gpu_answers(const VmafOptions& options, const std::vector<std::string>& metric_keys,
                            const PerceptualBackends& perceptual_backends) {
    GpuAnswers answers;
    if (plan_asks_vulkan_engine(options, metric_keys)) {
        answers.engine = engine_place(gpu_probes_token());
    }
    if (perceptual_on_vship(metric_keys, perceptual_backends)) {
        answers.vship = detect_vship_device(options.vship_build, gpu_probes_token()).first.has_value();
    }
    return answers;
}

std::vector<std::string> fallback_notes(const std::vector<std::pair<std::string, std::string>>& failures,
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
    std::vector<std::string> notes;
    for (const auto& [why, keys] : by_reason) {
        notes.push_back("The GPU check failed (" + std::string(without_full_stop(why)) + "); calculating " +
                        metric_labels(keys, " and ") +
                        " on the CPU\xE2\x80\xA6");
    }
    return notes;
}

namespace {

// What plan_tasks decides once, for its steps.
struct PlanContext {
    int depth = 8;  // the bit depth the videos are compared at
    // The size compared at, where VMAF's family or VMAF YUV's U and V are calculated and it is known before the run.
    std::optional<std::pair<int, int>> size;
    bool engine = true;         // the Vulkan engine scores here, or its check has not answered yet
    bool chroma_on_gpu = true;  // VMAF YUV's U and V fit the engine at `size` (or the size is not known)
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
    if (has_vmaf_model_key(keys) || contains(keys, vmaf_u_key) || contains(keys, vmaf_v_key)) {
        context.size = planned_size(inputs.source, inputs.test, inputs.options);
    }
    context.engine = !inputs.gpu.engine || inputs.gpu.engine->on_engine;
    // A size not known before the run is taken for one whose U and V the engine takes (the black bars cut leave
    // an even size).
    context.chroma_on_gpu = !context.size || chroma_vmaf_fits_gpu(context.size->first, context.size->second,
                                                                  context.depth, inputs.options.model);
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
                vship_or_cpu(key) && chosen != inputs.perceptual_backends.end() && chosen->second == Device::cpu;
            (cpu ? perceptual_cpu : vship).metric_keys.push_back(key);
        }
    }
    // SSIMULACRA2 and Butteraugli on the CPU, set there or by Vship finding no GPU: one at a time in their task
    // (MetricRouting::run_on_cpu).
    perceptual_cpu.heavy_cpu = true;
    vship.heavy_cpu =
        !inputs.gpu.vship && std::any_of(vship.metric_keys.begin(), vship.metric_keys.end(), vship_or_cpu);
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
// Each pass decodes the videos itself. Those it cannot take as
// known before the run (gpu_metrics_of: CIEDE2000 and MS-SSIM YUV at an odd size, CAMBI with options it does not
// take, planned_cambi_options) stay with the CPU-only metrics, counted as heavy there (engine_refused): in the
// lane libvmaf would calculate them on the CPU while holding the GPU's queue. With VMAF on the CPU too: in its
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
            const bool odd = at && (at->first % 2 != 0 || at->second % 2 != 0);
            const std::vector<std::string> taken = gpu_metrics_of(
                candidates, odd, planned_cambi_options(inputs.source, inputs.test, options, at, context.depth));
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

// PSNR, SSIM, XPSNR and HDR VMAF beside VMAF on the GPU, from the GPU's decode, when both parts still run
// (score_hdr_beside, score_gpu_and_cpu). Not metrics that cannot share its pass: in the GPU's task they would
// decode the videos again while holding the GPU's queue. HDR VMAF does not change which those are.
void share_decode_beside(const PlanInputs& inputs, const std::vector<std::string>& keys, const MetricTask& engines,
                         MetricTask& ffmpeg, MetricTask& gpu) {
    std::vector<std::string> cpu_keys = ffmpeg.metric_keys;
    std::erase(cpu_keys, "vmaf_hdr");
    if (inputs.share_decode && !cpu_metrics_need_every_frame(cpu_keys, inputs.options.n_subsample) &&
        !gpu.metric_keys.empty() && !ffmpeg.metric_keys.empty() &&
        std::all_of(ffmpeg.metric_keys.begin(), ffmpeg.metric_keys.end(),
                    [](const std::string& key) { return is_cpu_metric(key) || key == "vmaf_hdr"; })) {
        gpu.cpu_beside = std::move(ffmpeg.metric_keys);
        ffmpeg.metric_keys.clear();
        gpu.metric_keys.clear();
        for (const std::string& key : keys) {  // in the registry's order
            if (!is_perceptual_metric(key) && !contains(engines.metric_keys, key)) {
                gpu.metric_keys.push_back(key);
            }
        }
    }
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
// them (heavy_cpu_unit's routes: VMAF's place is the engine, at a size it takes).
void plan_chroma(MetricTask& task, const std::vector<std::string>& task_keys, bool vmaf_on_vulkan, bool chroma_on_gpu) {
    for (const char* key : {vmaf_u_key, vmaf_v_key}) {
        if (vmaf_on_vulkan && chroma_on_gpu && contains(task_keys, key)) {
            task.gpu_planned.emplace_back(key);
        }
    }
}

// The video's tasks, those with metrics, in the order the queues take them. The GPU's queue takes a video's
// tasks in this order: VMAF's, Vship's, then the engine's (the maintainer's choice), those that run alone last
// (arrange_gpu_tasks).
std::vector<MetricTask> assemble(MetricTask ffmpeg, std::vector<MetricTask> from_ffmpeg, MetricTask gpu,
                                 std::vector<MetricTask> from_gpu, MetricTask vship, MetricTask engines,
                                 MetricTask perceptual_cpu) {
    std::vector<MetricTask> tasks;
    const auto add = [&tasks](MetricTask& task) {
        if (!task.metric_keys.empty()) {
            tasks.push_back(std::move(task));
        }
    };
    add(ffmpeg);
    std::for_each(from_ffmpeg.begin(), from_ffmpeg.end(), add);
    add(gpu);
    std::for_each(from_gpu.begin(), from_gpu.end(), add);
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
    share_decode_beside(inputs, keys, engines, ffmpeg, gpu);
    // At most one metric that has a GPU route but runs on the CPU in a task (heavy_cpu_unit): FFmpeg's task keeps
    // the first with the CPU-only metrics, the GPU's task the first beside VMAF, and each other one is calculated
    // in a task of FFmpeg's own. The CPU's task with VMAF, NEG or v1 keeps VMAF YUV's U and V and HDR VMAF on the
    // CPU (JobRun::execute_task), and so do the tasks split from it; CAMBI, CIEDE2000 and MS-SSIM go where they are
    // set (TaskRoutes).
    const VmafOptions& options = inputs.options;
    const bool ffmpeg_vmaf_on_vulkan = options.vmaf_on_gpu && context.engine && !vmaf_on_cpu;
    const bool gpu_vmaf_on_vulkan = options.vmaf_on_gpu && context.engine;
    ffmpeg.vmaf_on_cpu = vmaf_on_cpu;
    HeavyTasks from_ffmpeg = split_heavy(
        ffmpeg.metric_keys,
        TaskRoutes{options, context.engine, ffmpeg_vmaf_on_vulkan, context.chroma_on_gpu, engine_refused}, vmaf_on_cpu);
    ffmpeg.heavy_cpu = from_ffmpeg.kept_heavy;
    HeavyTasks from_gpu = split_heavy(
        gpu.cpu_beside, TaskRoutes{options, context.engine, gpu_vmaf_on_vulkan, context.chroma_on_gpu, engine_refused},
        false);
    gpu.heavy_cpu = from_gpu.kept_heavy;
    for (const MetricTask& task : from_gpu.apart) {
        for (const std::string& key : task.metric_keys) {
            std::erase(gpu.metric_keys, key);  // no longer beside VMAF
        }
    }
    plan_chroma(ffmpeg, ffmpeg.metric_keys, ffmpeg_vmaf_on_vulkan, context.chroma_on_gpu);
    plan_chroma(gpu, gpu.cpu_beside, gpu_vmaf_on_vulkan, context.chroma_on_gpu);
    return assemble(std::move(ffmpeg), std::move(from_ffmpeg.apart), std::move(gpu), std::move(from_gpu.apart),
                    std::move(vship), std::move(engines), std::move(perceptual_cpu));
}

std::vector<MetricTask> arrange_gpu_tasks(std::vector<MetricTask> tasks, bool together, int capacity, int width,
                                          int height) {
    const auto cost_of = [width, height](const MetricTask& task) {
        std::vector<std::string> keys = task.metric_keys;
        keys.insert(keys.end(), task.cpu_beside.begin(), task.cpu_beside.end());
        return gpu_task_cost(task.kind == TaskKind::perceptual, keys, width, height, task.heavy_cpu);
    };
    // The lightest of the video's other GPU tasks (VMAF's, the engine's), which a Vship metric could share a pass with.
    int lightest_other = capacity + 1;
    for (const MetricTask& task : tasks) {
        if ((task.on_gpu() || task.engine_lane) && task.kind != TaskKind::perceptual) {
            lightest_other = std::min(lightest_other, cost_of(task).weight);
        }
    }
    std::vector<MetricTask> arranged;
    arranged.reserve(tasks.size() + 2);
    for (MetricTask& task : tasks) {
        if (task.kind != TaskKind::perceptual || together || capacity == gpu_pass_alone ||
            task.metric_keys.size() < 2) {
            arranged.push_back(std::move(task));
            continue;
        }
        // A Vship metric that fits a pass beside another of the video's GPU tasks (SSIMULACRA2 beside VMAF, say)
        // is a task of its own, to run beside it. The others stay one task, a pass each in one process as before:
        // they run alone either way, and a task of its own would cost its process's start (1.2 to 1.7 s at 4K on
        // an RTX 5090, against 0.35 s between passes). On the CPU (no GPU for Vship) every metric is heavy, and
        // the task stays whole.
        MetricTask rest = task;
        rest.metric_keys.clear();
        for (const std::string& key : task.metric_keys) {
            MetricTask one = task;
            one.metric_keys = {key};
            if (cost_of(one).weight + lightest_other <= capacity) {
                arranged.push_back(std::move(one));
            } else {
                rest.metric_keys.push_back(key);
            }
        }
        if (!rest.metric_keys.empty()) {
            arranged.push_back(std::move(rest));
        }
    }
    std::vector<std::size_t> gpu_slots;  // the GPU queue's tasks' places
    std::vector<MetricTask> gpu_tasks;
    for (std::size_t slot = 0; slot < arranged.size(); ++slot) {
        MetricTask& task = arranged[slot];
        if (task.on_gpu() || task.engine_lane) {
            task.gpu_cost = cost_of(task);
            gpu_slots.push_back(slot);
            gpu_tasks.push_back(std::move(task));
        }
    }
    // Among the GPU's tasks (the CPU's keep their places, and with them the order of the video's metrics), one that
    // runs alone goes after those that can share a pass, which then share it rather than wait for it. Where every
    // task runs alone (gpu_pass_alone), they keep their order.
    if (capacity != gpu_pass_alone) {
        std::stable_partition(gpu_tasks.begin(), gpu_tasks.end(),
                              [capacity](const MetricTask& task) { return task.gpu_cost.weight <= capacity; });
    }
    for (std::size_t at = 0; at < gpu_slots.size(); ++at) {
        arranged[gpu_slots[at]] = std::move(gpu_tasks[at]);
    }
    return arranged;
}

}  // namespace vml
