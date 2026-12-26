// Metric routing for ffmpeg_run.h: dispatches metrics across GPU passes, in-app
// CPU extractors, and FFmpeg filters, sharing decodes where possible and splitting
// into smaller passes if memory runs short.

#include "vml/ffmpeg_run.h"

#include <algorithm>
#include <functional>
#include <iterator>
#include <limits>
#include <map>
#include <mutex>
#include <set>
#include <span>
#include <thread>
#include <variant>

#include "ffmpeg_run_parts.h"
#include "slower_progress.h"
#include "vml/app_log.h"
#include "vml/chroma_vmaf.h"
#include "vml/gpu_cpu_metrics.h"
#include "vml/gpu_vmaf.h"
#include "vml/libvmaf_cpu.h"
#include "vml/memory_fit.h"
#include "vml/metrics.h"
#include "vml/model_select.h"
#include "vml/platform/system.h"
#include "vml/python_text.h"
#include "vml/run_errors.h"
#include "vml/vmaf_hdr.h"
#include "vml/vmaf_v1_gpu.h"

namespace vml {

using namespace run_parts;

namespace {

// Shares the "vml.vmaf_runner" logger name with ffmpeg_run.cpp.
const app_log::Logger logger("vml.vmaf_runner");

// Runs a companion scoring pass on a background thread (e.g. FFmpeg XPSNR or
// app CPU metrics alongside a GPU pass) with a child CancelToken so it can be
// cancelled independently if the primary pass fails.
class ScoresBeside {
public:
    ScoresBeside(std::function<ParsedScores(const CancelToken&)> run, const CancelToken& cancel)
        : stop_(cancel.child()) {
        run_ = std::thread([this, run = std::move(run)] {
            try {
                ParsedScores found = run(stop_);
                const std::lock_guard lock(mutex_);
                scores_ = std::move(found);
            } catch (...) {
                const std::lock_guard lock(mutex_);
                error_ = std::current_exception();
            }
        });
    }
    ~ScoresBeside() {
        stop();
        join();
    }
    ScoresBeside(const ScoresBeside&) = delete;
    ScoresBeside& operator=(const ScoresBeside&) = delete;

    void stop() { stop_.cancel(); }
    // Waits for the background thread to finish.
    void join() {
        if (run_.joinable()) {
            run_.join();
        }
    }
    // Returns collected scores after join(). Non-fatal errors are recorded under
    // `keys` in `failed` so peer scores survive; run-ending errors are rethrown.
    ParsedScores scores_or_failed(const std::vector<std::string>& keys) {
        try {
            if (error_) {
                std::rethrow_exception(error_);
            }
        } catch (const std::exception& error) {
            if (ends_the_run(error)) {
                throw;
            }
            logger.error(std::string("A part of the run failed, the others' scores stand: ") + error.what());
            ParsedScores none;
            for (const std::string& key : keys) {
                none.failed[key] = error.what();
            }
            return none;
        }
        return std::move(scores_).value_or(ParsedScores{});
    }

private:
    CancelToken stop_;
    std::mutex mutex_;
    std::optional<ParsedScores> scores_;
    std::exception_ptr error_;
    std::thread run_;
};

// Merges XPSNR scores (from a separate FFmpeg pass) onto `frames`, using NaN for missing frames.
void merge_xpsnr(ParsedScores& frames, const ParsedScores& xpsnr) {
    std::map<int, float> by_frame;
    const std::vector<float>& values = xpsnr.metrics.at("xpsnr");
    for (std::size_t i = 0; i < xpsnr.frame.size(); ++i) {
        by_frame[xpsnr.frame[i]] = values[i];
    }
    std::vector<float>& column = frames.metrics["xpsnr"];
    column.clear();
    for (const int frame : frames.frame) {
        const auto found = by_frame.find(frame);
        column.push_back(found == by_frame.end() ? std::numeric_limits<float>::quiet_NaN() : found->second);
    }
    frames.order = in_column_order(frames.metrics);
}

// Formats the startup log line for an in-app CPU plan (library build, thread count,
// and any metrics eligible for GPU offload).
std::string cpu_run_text(const GpuPlan& plan) {
    const std::string library = cpu_library_build() + ", " + std::to_string(plan.cpu.threads) + " threads";
    const std::vector<std::string> keys = plan_keys(plan);
    const std::vector<std::string> maybe_gpu =
        may_run_on_gpu(keys, plan.cpu.gpu.has_value(), plan.cpu.vmaf_on_vulkan, plan.cpu.kept_on_cpu);
    if (maybe_gpu.empty()) {
        return metric_names(plan) + " in the app: " + library;
    }
    return "In the app: " + cpu_metrics_text(keys, maybe_gpu) + "; " + library + ", for any the GPU does not take";
}

// Scores CPU-planned metrics via bundled libvmaf (isolated when configured). If XPSNR
// was left to FFmpeg, runs it concurrently via FFmpeg (8-bit only; >8-bit fails cleanly)
// and merges its scores; solo XPSNR forces n_subsample = 1 to match FFmpeg's filter.
// Returns nullopt on non-fatal failure so the caller can fall back to FFmpeg.
std::optional<ParsedScores> run_cpu_metrics(const RunFrames& run, const VmafOptions& options, const GpuPlan& plan,
                                            const ProgressCallback& on_progress, const StatusCallback& on_status,
                                            std::string* failure = nullptr) {
    logger.info(cpu_run_text(plan));
    const std::vector<std::string> keys = plan_keys(plan);
    const bool left_to_ffmpeg =
        options.switches.on("xpsnr") && std::find(keys.begin(), keys.end(), "xpsnr") == keys.end();
    const bool beside = left_to_ffmpeg && ffmpeg_scores_xpsnr(plan.bit_depth);
    SlowerProgress progress(on_progress, beside ? 2 : 1);
    std::optional<ScoresBeside> xpsnr;
    if (beside) {
        // Restrict the side FFmpeg run to XPSNR only so other metrics aren't duplicated.
        const VmafOptions xpsnr_options = options.with_only([](const std::string& key) { return key == "xpsnr"; });
        xpsnr.emplace(
            progress.ending(1,
                            [&, xpsnr_options, xpsnr_progress = progress.part(1),
                             xpsnr_status = progress.restarts(1, {"xpsnr"}, on_status)](const CancelToken& stop) {
                                return execute_run(run.with_cancel(stop), xpsnr_options, "", xpsnr_progress,
                                                   xpsnr_status);
                            }),
            run.cancel);
    }
    VmafOptions scored = options;
    if (left_to_ffmpeg) {
        scored.switches.set("xpsnr", false);
    } else if (keys == std::vector<std::string>{"xpsnr"}) {  // solo XPSNR scores every frame
        scored.n_subsample = 1;
    }
    std::optional<ParsedScores> frames;
    try {
        frames = score_cpu_plan(run, scored, plan, progress.part(0),
                                beside ? progress.statuses(0, keys, on_status) : on_status);
    } catch (const std::exception& error) {
        xpsnr.reset();  // cancel and join companion XPSNR thread
        if (ends_the_run(error)) {
            throw;
        }
        logger.error(metric_names(plan) + " in the app failed; FFmpeg calculates them: " + error.what());
        if (failure != nullptr) {
            *failure = error.what();  // caller handles fallback/reporting directly
        } else if (on_status) {
            on_status({metric_names(plan) + " in VideoMetricsLab failed (" +
                           std::string(without_full_stop(error.what())) + "); calculating them with FFmpeg…",
                       StatusKind::step, Activity::none, Restart::error});
        }
        return std::nullopt;
    }
    if (xpsnr) {
        xpsnr->join();
    }
    run.cancel.throw_if_cancelled();
    if (xpsnr) {
        const ParsedScores found = xpsnr->scores_or_failed({"xpsnr"});
        if (found.has("xpsnr") && !frames->frame.empty() && found.frame.back() < frames->frame.back()) {
            frames->failed["xpsnr"] = "XPSNR's FFmpeg stopped at frame " + std::to_string(found.frame.back()) +
                                      " of " + std::to_string(frames->frame.back());
        } else if (found.has("xpsnr")) {
            merge_xpsnr(*frames, found);
        } else {
            frames->failed.insert(found.failed.begin(), found.failed.end());
        }
    } else if (left_to_ffmpeg) {
        frames->failed["xpsnr"] = xpsnr_refusal;
    }
    return frames;
}

void insert_keys(std::set<std::string, std::less<>>& keys, const GpuPlan& plan) {
    for (const auto& [key, model] : plan.models) {
        keys.insert(key);
    }
}

}  // namespace

namespace run_parts {

// Moves CPU metrics that actually ran on the Vulkan GPU (features_on_gpu) from cpu_keys to gpu_keys.
void file_gpu_metrics(RunScores& scores) {
    for (const ParsedScores& part : scores.parts) {
        for (const std::string& key : part.features_on_gpu) {
            if (vulkan_engine_supports(key) || is_chroma_vmaf(key)) {
                scores.cpu_keys.erase(key);
                scores.gpu_keys.insert(key);
            }
        }
    }
}

}  // namespace run_parts

namespace {

// Records "vmaf_hdr" under gpu_keys or cpu_keys depending on whether HdrScorer used the GPU.
void insert_hdr_key(RunScores& scores, const ParsedScores& scored) {
    const bool on_gpu = std::find(scored.features_on_gpu.begin(), scored.features_on_gpu.end(), "vmaf_hdr") !=
                        scored.features_on_gpu.end();
    (on_gpu ? scores.gpu_keys : scores.cpu_keys).insert("vmaf_hdr");
}

// Whether a pass is still to score `wish`: something was asked, and no part of the run has answered it.
bool still_wanted(const SideWish* wish) { return wish != nullptr && !wish->keys.empty() && !wish->answered(); }

// Builds the Vship side-pass attachment for a Vulkan GPU plan, or records why `wish` was refused.
std::optional<VshipPart> vship_part(VshipWish& wish, const GpuPlan& plan, const CancelToken& cancel) {
    const auto [device, why] = detect_vship_device(VshipBuild::fast, cancel);
    if (plan.backend != PlanRoute::vulkan) {
        wish.refuse("libvmaf's CUDA code scores VMAF");
    } else if (!device || device->build != VshipBuild::fast) {
        wish.refuse("Vship-fast found no GPU" + (why.empty() ? "" : " (" + why + ")"));
    } else if (const std::optional<std::string> small = too_small_problem(wish.keys, plan.width, plan.height)) {
        wish.refuse(*small);
    } else {
        return VshipPart{wish.keys, *device, wish.cvvdp};
    }
    return std::nullopt;
}

// The parts that score `wish` beside a pass: those chosen for the GPU, and those for the CPU.
std::vector<StructuralPart> structural_parts(const SideWish& wish, const DeviceChoices& devices) {
    StructuralPart gpu{{}, true};
    StructuralPart cpu{{}, false};
    for (const std::string& key : wish.keys) {
        (devices.on_gpu(key) ? gpu : cpu).keys.push_back(key);
    }
    std::vector<StructuralPart> parts;
    for (StructuralPart* part : {&gpu, &cpu}) {
        if (!part->keys.empty()) {
            parts.push_back(std::move(*part));
        }
    }
    return parts;
}

// Plans a GPU pass for VMAF, NEG, and/or VMAF v1 (Vulkan or CUDA), or returns nullopt
// if all requested models run on CPU. Attaches Vship when requested and compatible.
std::optional<GpuPlan> gpu_plan(const RunFrames& run, const VmafOptions& options, const std::string& model) {
    const GpuModels gpu = models_on_gpu(options, model, run.depth, run.width, run.height, run.cancel);
    if (gpu.empty()) {
        return std::nullopt;
    }
    const GpuVmafBackend backend = gpu_vmaf_backend(run.cancel);
    GpuPlan plan;
    plan.models = gpu;
    plan.width = run.width;
    plan.height = run.height;
    plan.bit_depth = run.depth;
    plan.asked_threads = options.n_threads;
    if (run.depth == 12) {
        plan.cpu.threads = options.n_threads > 0 ? options.n_threads : static_cast<int>(run.environment.cores);
    }
    plan.backend = backend.backend == GpuApi::vulkan ? PlanRoute::vulkan : PlanRoute::cuda;
    plan.device = backend.backend == GpuApi::vulkan && backend.device ? *backend.device : -1;
    if (std::any_of(gpu.begin(), gpu.end(), [](const auto& entry) { return entry.first == "vmaf_v1"; })) {
        plan.speed_on_cpu = !speed_on_gpu(run.cancel);
    }
    if (still_wanted(run.vship)) {
        plan.vship = vship_part(*run.vship, plan, run.cancel);
    }
    if (still_wanted(run.structural) && plan.backend == PlanRoute::vulkan && plan.bit_depth <= 10) {
        plan.structural = structural_parts(*run.structural, options.devices);
    }
    return plan;
}

// Returns the cached Vulkan engine placement for `run`, or probes it on demand.
EnginePlace run_engine_place(const RunFrames& run) {
    return run.engine ? *run.engine : engine_place(run.cancel);
}

// Plans in-app CPU metrics (cpu_metrics_plan), attaching the Vulkan GPU device for
// VMAF U/V and GPU-selected CIEDE2000/CAMBI/MS-SSIM when the Vulkan VMAF engine is
// available (skipped on CUDA-only GPUs where the Vulkan engine is unprobed).
std::optional<GpuPlan> cpu_plan(const RunFrames& run, const VmafOptions& options) {
    std::optional<GpuPlan> plan =
        cpu_metrics_plan(options, std::pair(run.width, run.height), run.source, run.distorted, run.decoding,
                         run.source_crop, run.distorted_crop, run.environment);
    if (!plan) {
        return plan;
    }
    const bool chroma_vmaf = options.metric_enabled(vmaf_u_key) || options.metric_enabled(vmaf_v_key);
    if (chroma_vmaf) {
        plan->cpu.vmaf_model = run_vmaf_model(options, run.width, run.height);
    }
    // Route VMAF U/V and GPU-selected CPU metrics (CIEDE2000, CAMBI, MS-SSIM) to the Vulkan engine.
    const std::vector<std::string> keys = plan_keys(*plan);
    plan->cpu.kept_on_cpu = kept_on_cpu_of(keys, options);
    const bool engine_metrics = std::any_of(keys.begin(), keys.end(), [&options](const std::string& key) {
        return vulkan_engine_supports(key) && options.devices.on_gpu(key);
    });
    const bool chroma_on_engine = chroma_vmaf && options.devices.on_gpu("vmaf_yuv");
    if (chroma_on_engine || engine_metrics) {
        if (const EnginePlace place = run_engine_place(run); place.on_engine) {
            plan->cpu.vmaf_on_vulkan = chroma_on_engine;
            plan->cpu.gpu = place.device;
        }
    }
    if (still_wanted(run.vship) && plan->cpu.gpu && plan->bit_depth <= 10) {
        GpuPlan vship_host = *plan;
        vship_host.backend = PlanRoute::vulkan;
        vship_host.device = *plan->cpu.gpu;
        plan->vship = vship_part(*run.vship, vship_host, run.cancel);
    }
    if (still_wanted(run.structural) && plan->bit_depth <= 10) {
        plan->structural = structural_parts(*run.structural, options.devices);
    }
    return plan;
}

// Filters `options` to either only CPU metrics (`cpu_metrics == true`) or only non-CPU metrics.
VmafOptions part_of(const VmafOptions& options, bool cpu_metrics) {
    return options.with_only([cpu_metrics](const std::string& key) { return is_cpu_metric(key) == cpu_metrics; });
}

// When a fallback FFmpeg run includes metrics FFmpeg cannot compute (PSNR/SSIM YUV,
// >8-bit XPSNR), runs those app-only metrics concurrently in-app alongside FFmpeg.
// Returns nullopt if no split is needed or the app cannot plan them.
std::optional<RunScores> score_app_only_beside(const RunFrames& run, const VmafOptions& options,
                                               const std::string& model, const ProgressCallback& on_progress,
                                               const StatusCallback& on_status) {
    const std::map<std::string, std::string> refused = app_only_metrics(options, run.depth);
    if (refused.empty()) {
        return std::nullopt;
    }
    const VmafOptions others = without_metrics(options, refused);
    const VmafOptions app_only =
        options.with_only([&refused](const std::string& key) { return refused.contains(key); });
    const std::optional<GpuPlan> plan = cpu_plan(run, app_only);
    if (others.requested_metrics().empty() || !plan) {
        return std::nullopt;
    }
    SlowerProgress progress(on_progress, 2);
    bool in_app = false;  // written on companion thread, read after join()
    ScoresBeside app_part(
        progress.ending(
            1,
            [&, app_progress = progress.part(1),
             app_status = progress.restarts(1, app_only.requested_metrics(), on_status)](const CancelToken& stop) {
                std::string failure;
                std::optional<ParsedScores> scored =
                    run_cpu_metrics(run.with_cancel(stop), app_only, *plan, app_progress, app_status, &failure);
                if (!scored) {
                    scored.emplace();  // in-app pass failed and FFmpeg cannot compute these metrics
                    for (const auto& [key, reason] : refused) {
                        scored->failed[key] = std::string(metric_definition(key).label) +
                                              " in VideoMetricsLab failed (" + std::string(without_full_stop(failure)) +
                                              "). " + reason;
                    }
                }
                in_app = !scored->frame.empty();
                return std::move(*scored);
            }),
        run.cancel);
    RunScores scores;
    scores.parts.push_back(
        execute_run(run, others, model, progress.part(0), progress.statuses(0, others.requested_metrics(), on_status)));
    app_part.join();
    run.cancel.throw_if_cancelled();
    scores.parts.push_back(app_part.scores_or_failed(app_only.requested_metrics()));
    if (in_app) {
        insert_keys(scores.cpu_keys, *plan);
    }
    return scores;
}

// Scores a homogeneous run via GPU -> in-app CPU -> FFmpeg (splitting app-only metrics
// alongside FFmpeg when necessary).
RunScores score_alone(const RunFrames& run, const VmafOptions& options, const std::string& model,
                      const ProgressCallback& on_progress, const StatusCallback& on_status) {
    RunScores scores;
    std::optional<ParsedScores> scored;
    if (const std::optional<GpuPlan> plan = gpu_plan(run, options, model)) {
        scores.gpu_backend = plan->backend;
        scored = run_on_gpu(run, options, *plan, on_progress, on_status);
        if (scored) {
            insert_keys(scores.gpu_keys, *plan);
        }
    }
    if (!scored) {
        if (const std::optional<GpuPlan> cpu = cpu_plan(run, options)) {
            scored = run_cpu_metrics(run, options, *cpu, on_progress, on_status);
            if (scored) {
                insert_keys(scores.cpu_keys, *cpu);
            }
        }
    }
    if (!scored) {
        if (std::optional<RunScores> apart = score_app_only_beside(run, options, model, on_progress, on_status)) {
            return std::move(*apart);
        }
        scored = execute_run(run, options, model, on_progress, on_status);
    }
    scores.parts.push_back(std::move(*scored));
    return scores;
}

// Returns true if `cpu` metrics can share the decoded frames of `gpu`'s pass:
// requires compatible frame delivery, non-CUDA-only pass (CUDA without vmaf_v1),
// no XPSNR delegated to FFmpeg, and matching subsampling cadence.
bool shares_pass(const RunFrames& run, const GpuPlan& gpu, const GpuPlan& cpu, const VmafOptions& cpu_options) {
    if (!pass_feeds_cpu_metrics(run.source, run.distorted, run.decoding)) {
        return false;
    }
    const std::vector<std::string> gpu_keys = plan_keys(gpu);
    if (gpu.backend == PlanRoute::cuda && std::find(gpu_keys.begin(), gpu_keys.end(), "vmaf_v1") == gpu_keys.end()) {
        return false;
    }
    const std::vector<std::string> keys = plan_keys(cpu);
    if (cpu_options.switches.on("xpsnr") && std::find(keys.begin(), keys.end(), "xpsnr") == keys.end()) {
        return false;
    }
    return !cpu_metrics_need_every_frame(keys, cpu_options.n_subsample);
}

// Extracts `keys` (and their metadata) out of `scores` into a separate ParsedScores.
ParsedScores take_metrics(ParsedScores& scores, const std::vector<std::string>& keys) {
    ParsedScores taken;
    taken.frame = scores.frame;
    taken.time = scores.time;
    std::vector<std::string> kept;
    for (const std::string& key : scores.order) {
        if (std::find(keys.begin(), keys.end(), key) == keys.end()) {
            kept.push_back(key);
            continue;
        }
        taken.metrics[key] = std::move(scores.metrics.at(key));
        scores.metrics.erase(key);
        if (auto exact = scores.exact.extract(key)) {
            taken.exact.insert(std::move(exact));
        }
        taken.order.push_back(key);
        if (const auto on_gpu = std::find(scores.features_on_gpu.begin(), scores.features_on_gpu.end(), key);
            on_gpu != scores.features_on_gpu.end()) {
            taken.features_on_gpu.push_back(key);
            scores.features_on_gpu.erase(on_gpu);
        }
    }
    scores.order = std::move(kept);
    return taken;
}

// Picks the Vulkan device for side CPU metrics (CIEDE2000/CAMBI/MS-SSIM), preferring `pass`'s GPU.
std::optional<int> beside_gpu(const GpuPlan& cpu, const GpuPlan& pass) {
    if (cpu.cpu.gpu && pass.backend == PlanRoute::vulkan && pass.device >= 0) {
        return pass.device;
    }
    return cpu.cpu.gpu;
}

// Attaches `cpu`'s metrics and CpuPart settings to run alongside `pass`.
void put_beside(GpuPlan& pass, const GpuPlan& cpu) {
    pass.beside = plan_keys(cpu);
    pass.cpu = cpu.cpu;
    pass.cpu.gpu = beside_gpu(cpu, pass);
}

// Runs `gpu` and `cpu` metrics together in a single GPU pass sharing one decode per video.
RunScores score_shared(const RunFrames& run, const VmafOptions& options, const GpuPlan& gpu, const GpuPlan& cpu,
                       const ProgressCallback& on_progress, const StatusCallback& on_status) {
    GpuPlan plan = gpu;
    put_beside(plan, cpu);
    ParsedScores scored = score_on_gpu(run, options, plan, on_progress, on_status);
    RunScores scores;
    scores.parts.push_back(take_metrics(scored, plan.beside));
    scores.parts.push_back(std::move(scored));
    insert_keys(scores.cpu_keys, cpu);
    insert_keys(scores.gpu_keys, gpu);
    scores.gpu_backend = gpu.backend;
    return scores;
}

// Builds a restart status when a combined pass fails and metrics are split into separate passes.
RunStatus scored_apart_status(const std::string& failed, const std::exception& error, Restart restart) {
    return {
        .text = failed + " (" + std::string(without_full_stop(error.what())) + "); calculating them apart\xE2\x80\xA6",
        .restart = restart};
}

// Runs GPU metrics and CPU metrics concurrently in two separate passes (each decoding
// independently and applying its own fallbacks to in-app CPU / FFmpeg).
RunScores score_apart(const RunFrames& run, const VmafOptions& gpu_options, const VmafOptions& cpu_options,
                      const GpuPlan& gpu, const std::optional<GpuPlan>& cpu, const std::string& model,
                      const ProgressCallback& on_progress, const StatusCallback& on_status) {
    SlowerProgress progress(on_progress, 2);
    bool in_app = false;  // written on CPU thread, read after join()
    ScoresBeside cpu_part(
        progress.ending(
            1,
            [&, cpu_progress = progress.part(1),
             cpu_status = progress.restarts(1, cpu_options.requested_metrics(), on_status)](const CancelToken& stop) {
                if (cpu) {
                    if (std::optional<ParsedScores> scored =
                            run_cpu_metrics(run.with_cancel(stop), cpu_options, *cpu, cpu_progress, cpu_status)) {
                        in_app = true;
                        return std::move(*scored);
                    }
                }
                try {
                    return execute_run(run.with_cancel(stop), cpu_options, "", cpu_progress, cpu_status);
                } catch (const AppOnlyUnavailable& error) {
                    ParsedScores none;  // all CPU metrics were app-only: record failures, keep GPU scores
                    none.failed.insert(error.refused.begin(), error.refused.end());
                    return none;
                }
            }),
        run.cancel);
    RunScores scores;
    scores.gpu_backend = gpu.backend;
    const StatusCallback gpu_status = progress.statuses(0, gpu_options.requested_metrics(), on_status);
    std::optional<ParsedScores> gpu_scores = run_on_gpu(run, gpu_options, gpu, progress.part(0), gpu_status);
    if (gpu_scores) {
        insert_keys(scores.gpu_keys, gpu);
    } else if (const std::optional<GpuPlan> on_cpu = cpu_plan(run, gpu_options);
               on_cpu && (gpu_scores = run_cpu_metrics(run, gpu_options, *on_cpu, progress.part(0), gpu_status))) {
        insert_keys(scores.cpu_keys, *on_cpu);
    } else {
        gpu_scores = execute_run(run, gpu_options, model, progress.part(0), gpu_status);
    }
    cpu_part.join();
    run.cancel.throw_if_cancelled();
    scores.parts.push_back(cpu_part.scores_or_failed(cpu_options.requested_metrics()));
    if (in_app) {
        insert_keys(scores.cpu_keys, *cpu);
    }
    scores.parts.push_back(std::move(*gpu_scores));
    return scores;
}

// Handles mixed GPU + CPU metric runs: shares one decode pass when possible,
// otherwise (or on shared-pass failure) runs GPU and CPU passes concurrently.
// Returns nullopt if metrics are not mixed or no GPU pass is planned.
std::optional<RunScores> score_gpu_and_cpu(const RunFrames& run, const VmafOptions& options, const std::string& model,
                                           const ProgressCallback& on_progress, const StatusCallback& on_status) {
    const std::vector<std::string> requested = options.requested_metrics();
    const auto cpu_metric = [](const std::string& key) { return is_cpu_metric(key); };
    if (std::none_of(requested.begin(), requested.end(), cpu_metric) ||
        std::all_of(requested.begin(), requested.end(), cpu_metric)) {
        return std::nullopt;
    }
    const VmafOptions gpu_options = part_of(options, false);
    const std::optional<GpuPlan> gpu = gpu_plan(run, gpu_options, model);
    if (!gpu) {
        return std::nullopt;  // no GPU plan: score everything together on CPU/FFmpeg
    }
    VmafOptions cpu_options = part_of(options, true);
    if (cpu_options.switches.on("xpsnr")) {
        cpu_options.n_subsample = 1;
    }
    const std::optional<GpuPlan> cpu = cpu_plan(run, cpu_options);
    if (cpu && shares_pass(run, *gpu, *cpu, cpu_options)) {
        try {
            return score_shared(run, options, *gpu, *cpu, on_progress, on_status);
        } catch (const std::exception& error) {
            if (ends_the_run(error)) {
                throw;
            }
            const std::string failed = "VMAF on the GPU with " + metric_names(*cpu) + " beside it failed";
            logger.warning(failed + "; scoring them apart: " + error.what());
            if (on_status) {
                on_status(scored_apart_status(failed, error, Restart::gpu_error));
            }
        }
    }
    return score_apart(run, gpu_options, cpu_options, *gpu, cpu, model, on_progress, on_status);
}

// Builds the HDR VMAF plan, or returns a refusal string if the pair's colors,
// model, or resolution are unsupported. Does not decode any frames.
std::variant<GpuPlan, std::string> hdr_plan(const RunFrames& run, const VmafOptions& options) {
    const std::variant<HdrColours, std::string> colours = hdr_colours(run.source, run.distorted);
    if (const auto* refusal = std::get_if<std::string>(&colours)) {
        return *refusal;
    }
    GpuPlan plan;
    plan.backend = PlanRoute::hdr;
    plan.width = run.width;
    plan.height = run.height;
    plan.bit_depth = run.depth;
    plan.asked_threads = plan.hdr.asked_threads = options.n_threads;
    plan.hdr.colours = std::get<HdrColours>(colours);
    // Default CPU libvmaf threads to cores/2 alongside conversion threads (on Core Ultra 9 285K
    // at 4K, 12 threads matched 24 threads' speed — 8.5 s vs 9.0 s — using 3.2 GB less RAM).
    plan.hdr.threads =
        options.n_threads > 0 ? options.n_threads : std::max(1, static_cast<int>(run.environment.cores) / 2);
    if (options.devices.on_gpu("vmaf_hdr")) {
        // Offload HDR VMAF features to the Vulkan engine when available (skipped on CUDA-only GPUs).
        if (const EnginePlace place = run_engine_place(run); place.on_engine) {
            plan.hdr.gpu = place.device;
            plan.hdr.speed_on_cpu = !speed_on_gpu(run.cancel);
        }
    }
    try {
        const std::optional<std::string_view> file = model_file_of(options.model_hdr);
        if (!file) {
            throw std::invalid_argument("Not an HDR VMAF model: " + options.model_hdr);
        }
        plan.models.emplace_back("vmaf_hdr", std::string(*file));
        plan.hdr.model_file = std::string(*file);
        // Log whether the HDR VMAF model was auto-selected or explicitly configured.
        logger.info("HDR VMAF model: " + model_shown(options.model_hdr) +
                    (options.model_choice_hdr == auto_model_choice
                         ? " (Auto's choice for " + std::to_string(run.width) + "x" + std::to_string(run.height) + ")"
                         : " (chosen in the options)"));
        const HdrModelTarget model = hdr_model_target(platform::path_from_text(*file));
        hdr_targets(static_cast<unsigned>(run.width), static_cast<unsigned>(run.height),
                    static_cast<unsigned>(run.width), static_cast<unsigned>(run.height), model);
    } catch (const std::exception& error) {
        logger.error(std::string("HDR VMAF failed: ") + error.what());
        return std::string("HDR VMAF failed: ") + error.what();
    }
    if (still_wanted(run.vship) && plan.hdr.gpu && run.depth <= 10) {
        GpuPlan vship_host = plan;
        vship_host.backend = PlanRoute::vulkan;
        vship_host.device = *plan.hdr.gpu;
        plan.vship = vship_part(*run.vship, vship_host, run.cancel);
    }
    if (still_wanted(run.structural) && run.depth <= 10) {
        plan.structural = structural_parts(*run.structural, options.devices);
    }
    return plan;
}

// Logs HDR VMAF backend, feature threads, and conversion thread count.
void log_hdr_vmaf(const GpuPlan& plan) {
    const std::string converters = std::to_string(hdr_conversion_threads(
        std::thread::hardware_concurrency(), plan.hdr.gpu.has_value(), plan.hdr.asked_threads));
    if (plan.hdr.gpu) {
        logger.info("HDR VMAF in the app: its features on the GPU where the engine takes them, its pictures "
                    "converted on the GPU where it can, else on " + converters + " CPU threads; " +
                    cpu_library_build() + ", " + std::to_string(plan.hdr.threads) + " threads");
    } else {
        logger.info("HDR VMAF in the app: " + cpu_library_build() + ", " + std::to_string(plan.hdr.threads) +
                    " threads, its pictures converted on " + converters);
    }
}

// Scores HDR VMAF in its own pass; non-fatal errors fail only "vmaf_hdr", while
// run-ending errors propagate.
ParsedScores score_hdr(const RunFrames& run, const VmafOptions& options,
                       const std::variant<GpuPlan, std::string>& planned, const ProgressCallback& on_progress,
                       const StatusCallback& on_status) {
    ParsedScores refused;
    if (const auto* failure = std::get_if<std::string>(&planned)) {
        refused.failed["vmaf_hdr"] = *failure;
        return refused;
    }
    const GpuPlan& plan = std::get<GpuPlan>(planned);
    try {
        log_hdr_vmaf(plan);
        return score_cpu_plan(run, options, plan, on_progress, on_status);
    } catch (const std::exception& error) {
        if (ends_the_run(error)) {
            throw;
        }
        logger.error(std::string("HDR VMAF failed: ") + error.what());
        refused.failed["vmaf_hdr"] = std::string("HDR VMAF failed: ") + error.what();
        return refused;
    }
}

// Attempts to share one decode pass between HDR VMAF and `others`, the rest of the metrics in `options`
// (attached to the GPU pass if present, or to HDR VMAF's pass with CPU metrics beside).
// The pass itself takes `options`: HDR VMAF needs the frames around a range, which others alone may not (run_range).
// Returns nullopt if sharing is incompatible or fails non-fatally so they run sequentially.
std::optional<RunScores> score_hdr_beside(const RunFrames& run, const VmafOptions& options, const VmafOptions& others,
                                          const std::string& model,
                                          const GpuPlan& hdr, const ProgressCallback& on_progress,
                                          const StatusCallback& on_status) {
    const std::vector<std::string> requested = others.requested_metrics();
    const bool gpu_wanted = std::any_of(requested.begin(), requested.end(),
                                        [](const std::string& key) { return !is_cpu_metric(key); });
    const bool cpu_wanted = std::any_of(requested.begin(), requested.end(),
                                        [](const std::string& key) { return is_cpu_metric(key); });
    std::optional<GpuPlan> gpu;
    if (gpu_wanted) {
        gpu = gpu_plan(run, part_of(others, false), model);
        if (!gpu) {
            return std::nullopt;  // non-CPU metrics fall back to FFmpeg/CPU
        }
    }
    const VmafOptions cpu_options = part_of(others, true);
    std::optional<GpuPlan> cpu;
    if (cpu_wanted) {
        cpu = cpu_plan(run, cpu_options);
        if (!cpu) {
            return std::nullopt;  // CPU metrics fall back to FFmpeg filters
        }
    }
    if (!shares_pass(run, gpu ? *gpu : hdr, cpu ? *cpu : GpuPlan{}, cpu_options)) {
        return std::nullopt;
    }
    GpuPlan plan = gpu ? *gpu : hdr;
    if (cpu) {
        put_beside(plan, *cpu);
    }
    if (gpu) {
        plan.beside.push_back("vmaf_hdr");
        plan.hdr = hdr.hdr;
    }
    try {
        log_hdr_vmaf(hdr);
        ParsedScores scored = gpu ? score_on_gpu(run, options, plan, on_progress, on_status)
                                  : score_cpu_plan(run, options, plan, on_progress, on_status);
        RunScores scores;
        if (cpu) {
            scores.parts.push_back(take_metrics(scored, plan_keys(*cpu)));
            insert_keys(scores.cpu_keys, *cpu);
        }
        insert_hdr_key(scores, scored);
        if (gpu) {
            scores.parts.push_back(take_metrics(scored, {"vmaf_hdr"}));
            insert_keys(scores.gpu_keys, *gpu);
            scores.gpu_backend = gpu->backend;
        }
        scores.parts.push_back(std::move(scored));
        return scores;
    } catch (const std::exception& error) {
        if (ends_the_run(error)) {
            throw;
        }
        const std::string failed = "HDR VMAF beside the run's other metrics failed";
        logger.warning(failed + "; scoring them apart: " + error.what());
        if (on_status) {
            on_status(scored_apart_status(failed, error, gpu ? Restart::gpu_error : Restart::error));
        }
        return std::nullopt;
    }
}

// Returns the frame span covered by `part`, accounting for subsampling tail frames
// (capped by `estimate` unless the container reported no duration, i.e. estimate <= 1).
long long scored_span(const ParsedScores& part, long long estimate, int run_step) {
    if (part.frame.empty()) {
        return 0;
    }
    const long long step = part.frame.size() > 1 ? part.frame[1] - part.frame[0] : run_step;
    const long long scored = static_cast<long long>(part.frame.back()) - part.frame.front() + 1;
    if (step <= 1 || estimate <= 1) {
        return scored;
    }
    return std::max(scored, std::min(scored - 1 + step, estimate));
}

}  // namespace

namespace run_parts {

// Updates result.compared_frame_count from the widest actually-scored span across `parts`,
// replacing the initial duration estimate when scores are present.
void count_scored_frames(ComparisonResult& result, std::span<const ParsedScores> parts, int run_step) {
    const long long estimate = result.compared_frame_count;
    long long compared = 0;
    for (const ParsedScores& part : parts) {
        compared = std::max(compared, scored_span(part, estimate, run_step));
    }
    if (compared > 0) {
        result.compared_frame_count = compared;
    }
}

// Initializes ComparisonResult metadata fields before scoring runs.
ComparisonResult result_of_pair(const VideoInfo& source, const VideoInfo& distorted, const VmafOptions& options,
                                const std::string& model, const std::optional<CropBox>& source_crop,
                                const std::optional<CropBox>& distorted_crop, long long total_frames) {
    ComparisonResult result;
    result.source = source.path;
    result.fps = distorted.fps;
    result.model = model;
    result.source_crop = source_crop;
    result.distorted_crop = distorted_crop;
    result.source_info = source;
    result.distorted_info = distorted;
    result.scale_algorithm = options.scale_algorithm;
    result.compared_frame_count = total_frames;
    result.leads = options.pair_leads();
    result.model_choice = options.model_choice;
    result.model_v1 = options.model_v1;
    if (options.switches.on("vmaf_v1")) {
        result.model_choice_v1 = options.model_choice_v1;
    }
    if (options.switches.on("vmaf_hdr")) {
        result.model_hdr = options.model_hdr;
        result.model_choice_hdr = options.model_choice_hdr;
    }
    return result;
}

}  // namespace run_parts

namespace {

// Executes all requested metrics for a single pass attempt: rejects undersized VMAF v1
// frames upfront, tries sharing a pass with HDR VMAF, and otherwise runs other metrics
// followed by HDR VMAF sequentially.
RunScores score_run_metrics(const RunFrames& run, const VmafOptions& options, const std::string& model,
                            const ProgressCallback& on_progress, const StatusCallback& on_status) {
    VmafOptions scored = options;
    std::optional<std::string> v1_refusal;
    if (options.switches.on("vmaf_v1")) {
        v1_refusal = vmaf_v1_size_refusal(options.model_v1, run.width, run.height);
        if (v1_refusal) {
            logger.error(*v1_refusal);
            scored.switches.set("vmaf_v1", false);
        }
    }
    VmafOptions others = scored;
    others.switches.set("vmaf_hdr", false);
    const bool with_others = !others.requested_metrics().empty();
    std::optional<std::variant<GpuPlan, std::string>> hdr;
    if (scored.switches.on("vmaf_hdr")) {
        hdr = hdr_plan(run, scored);
    }
    std::optional<RunScores> scores;
    if (with_others && hdr && std::holds_alternative<GpuPlan>(*hdr)) {
        scores = score_hdr_beside(run, scored, others, model, std::get<GpuPlan>(*hdr), on_progress, on_status);
    }
    const bool hdr_apart = hdr && !scores;
    PartsInSequence passes(on_progress, (with_others ? 1 : 0) + (hdr_apart ? 1 : 0));
    if (!scores && with_others) {
        const ProgressCallback progress = passes.next();
        scores = score_gpu_and_cpu(run, others, model, progress, on_status);
        if (!scores) {
            if (others.switches.on("xpsnr")) {
                others.n_subsample = 1;
            }
            scores = score_alone(run, others, model, progress, on_status);
        }
    } else if (!scores) {
        scores.emplace();
    }
    if (hdr_apart) {
        const VmafOptions hdr_only = scored.with_only([](const std::string& key) { return key == "vmaf_hdr"; });
        ParsedScores hdr_part = score_hdr(run, hdr_only, *hdr, passes.next(), on_status);
        if (hdr_part.has("vmaf_hdr")) {
            insert_hdr_key(*scores, hdr_part);
        }
        scores->parts.push_back(std::move(hdr_part));
    }
    if (v1_refusal) {
        ParsedScores refused;
        refused.failed["vmaf_v1"] = *v1_refusal;
        scores->parts.push_back(std::move(refused));
    }
    return std::move(*scores);
}

// Returns a copy of `options` with only `keys` enabled.
VmafOptions with_metrics_only(const VmafOptions& options, const std::vector<std::string>& keys) {
    return options.with_only(
        [&keys](const std::string& key) { return std::find(keys.begin(), keys.end(), key) != keys.end(); });
}

}  // namespace

namespace run_parts {

// Runs score_run_metrics(), recursively halving the metric set into sequential passes
// on MemoryShort until each pass fits in memory (producing identical scores).
RunScores score_fitting(const RunFrames& run, const VmafOptions& options, const std::string& model,
                        const ProgressCallback& on_progress, const StatusCallback& on_status) {
    std::optional<std::pair<std::vector<std::string>, std::vector<std::string>>> halves;
    try {
        return score_run_metrics(run, options, model, on_progress, on_status);
    } catch (const MemoryShort& error) {
        halves = halve_metrics(options.requested_metrics(), error.gpu());
        if (!halves) {
            throw;  // unreachable: MemoryShort is only thrown when the metric set is splittable
        }
        logger.warning(std::string(error.what()) + ": scoring the metrics in two passes, " + join(halves->first, ", ") +
                       ", then " + join(halves->second, ", "));
        if (on_status) {
            on_status(low_memory_status(error.what()));
        }
    }
    PartsInSequence passes(on_progress, 2);
    RunScores scores = score_fitting(run, with_metrics_only(options, halves->first), model, passes.next(), on_status);
    RunScores second = score_fitting(run, with_metrics_only(options, halves->second), model, passes.next(), on_status);
    if (scores.gpu_keys.empty()) {
        scores.gpu_backend = second.gpu_backend;
    }
    std::move(second.parts.begin(), second.parts.end(), std::back_inserter(scores.parts));
    scores.cpu_keys.merge(second.cpu_keys);
    scores.gpu_keys.merge(second.gpu_keys);
    return scores;
}

}  // namespace run_parts

}  // namespace vml
