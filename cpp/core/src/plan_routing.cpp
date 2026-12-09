// How a run's metrics are scored (ffmpeg_run.h): which go to the GPU's pass,
// which to the CPU's or FFmpeg's, together or apart, beside each other or
// in turn, and in halves where the PC's memory runs short.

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

// The log of the runs, as ffmpeg_run.cpp's (its name a constant: no state).
const app_log::Logger logger("vml.vmaf_runner");

// Reports two runs' progress as one: that of whichever is behind (the
// Python app's _Progress).
class SlowerProgress {
public:
    SlowerProgress(ProgressCallback on_progress, std::size_t parts)
        : on_progress_(std::move(on_progress)), latest_(parts) {}

    // The progress callback of run number `index`.
    ProgressCallback part(std::size_t index) {
        if (!on_progress_) {
            return nullptr;
        }
        return [this, index](long long done, long long whole, double fps) {
            Progress behind;
            {
                const std::lock_guard lock(mutex_);
                latest_[index] = Progress{done, whole, fps};
                if (std::any_of(latest_.begin(), latest_.end(), [](const auto& latest) { return !latest; })) {
                    return;
                }
                behind = **std::min_element(latest_.begin(), latest_.end(),
                                            [](const auto& a, const auto& b) { return a->done < b->done; });
            }
            on_progress_(behind.done, behind.whole, behind.fps);
        };
    }

private:
    struct Progress {
        long long done = 0;
        long long whole = 0;
        double fps = 0;
    };
    ProgressCallback on_progress_;
    std::mutex mutex_;
    std::vector<std::optional<Progress>> latest_;
};

// Scores made on a thread beside the run's own (`run`: XPSNR by an FFmpeg of
// its own beside the app's PSNR and SSIM, or the app's CPU metrics beside the
// GPU's), cancelled and paused with the run. Its token is its own (a child
// of the run's), so that it can be stopped alone when the run's own scoring
// fails. Stopped and waited for when it goes.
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
    // Waits for its run to end.
    void join() {
        if (run_.joinable()) {
            run_.join();
        }
    }
    // Its scores, once joined. Where its run failed, `keys` are failed, so
    // that the scores beside them stand; what ends the whole run goes on up.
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

// XPSNR's scores (`xpsnr`, from its own FFmpeg) taken into `frames`, for the
// frames PSNR and SSIM were scored for: NaN for a frame it has none for.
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
    frames.order.clear();
    for (const char* key : column_keys) {
        if (frames.has(key)) {
            frames.order.emplace_back(key);
        }
    }
}

// The log line of a CPU plan's run: its libvmaf build and threads, and which of its metrics the GPU may take
// (CpuScorer::start_gpu logs those it does take), as "VMAF on the GPU"'s line words them.
std::string cpu_run_text(const GpuPlan& plan) {
    const std::string library = cpu_library_build() + ", " + std::to_string(plan.threads) + " threads";
    const std::vector<std::string> keys = plan_keys(plan);
    const std::vector<std::string> maybe_gpu =
        may_run_on_gpu(keys, plan.extra_gpu.has_value(), plan.vmaf_on_vulkan, plan.kept_on_cpu);
    if (maybe_gpu.empty()) {
        return metric_names(plan) + " in the app: " + library;
    }
    return "In the app: " + cpu_metrics_text(keys, maybe_gpu) + "; " + library + ", for any the GPU does not take";
}

// VMAF on the CPU, PSNR, SSIM and XPSNR with the bundled libvmaf's CPU
// extractors (the Python app's _run_cpu_metrics), in a process of its own where a program to run it
// is set (score_plan_apart), on the frames that would reach FFmpeg's
// filters, paired as those filters pair them. XPSNR that the plan leaves to
// FFmpeg is scored by an FFmpeg of its own alongside, and its scores are
// taken for the frames PSNR and SSIM were scored for; above 8 bits, where
// FFmpeg would score it wrongly, it fails instead. XPSNR alone is scored
// for every frame, as FFmpeg's filter scores it whatever n_subsample is.
// Nothing when it fails for any reason but Cancel: FFmpeg's filters then
// calculate the metrics.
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
        VmafOptions xpsnr_options = options;  // only XPSNR: the others would be scored there again
        for (const std::string& key : options.requested_metrics()) {
            xpsnr_options.set_metric_enabled(key, key == "xpsnr");
        }
        xpsnr.emplace(
            [&, xpsnr_options, xpsnr_progress = progress.part(1)](const CancelToken& stop) {
                return execute_run(run.with_cancel(stop), xpsnr_options, "", xpsnr_progress, nullptr);
            },
            run.cancel);
    }
    VmafOptions scored = options;
    if (left_to_ffmpeg) {
        scored.switches.set("xpsnr", false);
    } else if (keys == std::vector<std::string>{"xpsnr"}) {  // XPSNR alone
        scored.n_subsample = 1;
    }
    std::optional<ParsedScores> frames;
    try {
        frames = score_cpu_plan(run, scored, plan, progress.part(0), on_status);
    } catch (const std::exception& error) {
        xpsnr.reset();  // stopped and waited for
        if (ends_the_run(error)) {
            throw;
        }
        logger.error(metric_names(plan) + " in the app failed; FFmpeg calculates them: " + error.what());
        if (failure != nullptr) {
            *failure = error.what();
        }
        if (on_status) {
            on_status(
                {metric_names(plan) + " in VideoMetricsLab failed (" + std::string(without_full_stop(error.what())) +
                 "); calculating them with FFmpeg…"});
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

// Files the CPU metrics the GPU calculated (engine_takes_cpu_metric's and VMAF YUV's U and V, CpuScorer's
// features_on_gpu) under the GPU.
void file_gpu_metrics(RunScores& scores) {
    for (const ParsedScores& part : scores.parts) {
        for (const std::string& key : part.features_on_gpu) {
            if (engine_takes_cpu_metric(key) || key == "vmaf_yuv_u" || key == "vmaf_yuv_v") {
                scores.cpu_keys.erase(key);
                scores.gpu_keys.insert(key);
            }
        }
    }
}

}  // namespace run_parts

namespace {

// Files HDR VMAF's scores (in `scored`) under where its features were calculated: VMAF v1's engine on the GPU, or
// the bundled libvmaf on the CPU, where HdrScorer fell back to it or was not asked for the GPU.
void insert_hdr_key(RunScores& scores, const ParsedScores& scored) {
    const bool on_gpu = std::find(scored.features_on_gpu.begin(), scored.features_on_gpu.end(), "vmaf_hdr") !=
                        scored.features_on_gpu.end();
    (on_gpu ? scores.gpu_keys : scores.cpu_keys).insert("vmaf_hdr");
}

// The plan for the run's VMAF, NEG and VMAF v1 on the GPU, or nothing when the
// CPU calculates them (models_on_gpu). VMAF v0.6.1 and NEG are scored by what
// the GPU's check found: the Vulkan engine on its GPU, or libvmaf's CUDA code.
// VMAF v1 runs on Vulkan, on the best GPU unless the engine scores VMAF v0.6.1
// here; alone, where neither scores it, it goes as with CUDA (the Python
// app's default backend).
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
    plan.backend = backend.backend == GpuApi::vulkan ? PlanRoute::vulkan : PlanRoute::cuda;
    plan.device = backend.backend == GpuApi::vulkan && backend.device ? *backend.device : -1;
    return plan;
}

// Where the run's metrics that follow VMAF's place go (follows_vulkan_engine): where its plan counted them, or,
// for a run without one, where the GPU's check says.
EnginePlace run_engine_place(const RunFrames& run) {
    return run.engine ? *run.engine : engine_place(run.cancel);
}

// The plan for the run's CPU metrics in the app (cpu_metrics_plan).
// VMAF YUV's U and V are scored with the run's VMAF model. They (with VMAF set to the GPU), and CIEDE2000, CAMBI
// and MS-SSIM (with MS-SSIM YUV) each set to the GPU (VmafOptions::on_gpu_chosen, whatever VMAF's place), go to
// the GPU VMAF runs on where the Vulkan engine scores VMAF there (CpuScorer falls back to libvmaf where the GPU
// cannot take them): with the GPU there they took a fraction of the time and memory libvmaf takes on the CPU. On
// a GPU whose VMAF is libvmaf's CUDA code the Vulkan engine's would not be checked, so they stay on the CPU there.
std::optional<GpuPlan> cpu_plan(const RunFrames& run, const VmafOptions& options) {
    std::optional<GpuPlan> plan =
        cpu_metrics_plan(options, std::pair(run.width, run.height), run.source, run.distorted, run.decoding,
                         run.source_crop, run.distorted_crop, run.environment.cores, run.environment.ffmpeg);
    if (!plan) {
        return plan;
    }
    const bool chroma_vmaf = options.metric_enabled(vmaf_u_key) || options.metric_enabled(vmaf_v_key);
    if (chroma_vmaf) {
        plan->vmaf_model = run_vmaf_model(options, run.width, run.height);
    }
    // What the engine's place serves in this plan: U and V (vmaf_on_vulkan), engine_takes_cpu_metric's set to
    // the GPU (extra_gpu; those set to the CPU are kept_on_cpu). VMAF YUV with its Y alone needs neither.
    std::vector<std::string> keys;
    for (const auto& [key, model] : plan->models) {
        keys.push_back(key);
    }
    plan->kept_on_cpu = kept_on_cpu_of(keys, options);
    const bool engine_metrics = std::any_of(keys.begin(), keys.end(), [&options](const std::string& key) {
        return engine_takes_cpu_metric(key) && options.on_gpu_chosen(key);
    });
    const bool chroma_on_engine = options.vmaf_on_gpu && chroma_vmaf;
    if (chroma_on_engine || engine_metrics) {
        if (const EnginePlace place = run_engine_place(run); place.on_engine) {
            plan->vmaf_on_vulkan = chroma_on_engine;
            plan->extra_gpu = place.device;
        }
    }
    return plan;
}

// `options` asking for its CPU metrics only (is_cpu_metric), or for its
// others only.
VmafOptions part_of(const VmafOptions& options, bool cpu_metrics) {
    VmafOptions part = options;
    for (const std::string& key : options.requested_metrics()) {
        part.set_metric_enabled(key, is_cpu_metric(key) == cpu_metrics);
    }
    return part;
}

// The scores of a run with metrics FFmpeg cannot score (app_only_metrics:
// PSNR YUV, SSIM YUV, XPSNR above 8 bits) beside metrics FFmpeg scores (VMAF
// on the CPU, say): those in the app (run_cpu_metrics) on a thread beside
// FFmpeg's run of the others, as score_apart scores two parts. Nothing where
// the app cannot score them (FFmpeg's run then reports them failed:
// without_app_only).
std::optional<RunScores> score_app_only_beside(const RunFrames& run, const VmafOptions& options,
                                               const std::string& model, const ProgressCallback& on_progress,
                                               const StatusCallback& on_status) {
    const std::map<std::string, std::string> refused = app_only_metrics(options, run.depth);
    if (refused.empty()) {
        return std::nullopt;
    }
    const VmafOptions others = without_metrics(options, refused);
    VmafOptions app_only = options;
    for (const std::string& key : options.requested_metrics()) {
        app_only.set_metric_enabled(key, refused.contains(key));
    }
    const std::optional<GpuPlan> plan = cpu_plan(run, app_only);
    if (others.requested_metrics().empty() || !plan) {
        return std::nullopt;
    }
    SlowerProgress progress(on_progress, 2);
    bool in_app = false;  // set on the app's thread, read once it has ended
    ScoresBeside app_part(
        [&, app_progress = progress.part(1)](const CancelToken& stop) {
            std::string failure;
            std::optional<ParsedScores> scored =
                run_cpu_metrics(run.with_cancel(stop), app_only, *plan, app_progress, nullptr, &failure);
            if (!scored) {
                scored.emplace();  // it failed in the app, and FFmpeg cannot score them
                for (const auto& [key, reason] : refused) {
                    scored->failed[key] = std::string(metric_definition(key).label) + " in VideoMetricsLab failed (" +
                                          std::string(without_full_stop(failure)) + "). " + reason;
                }
            }
            in_app = !scored->frame.empty();
            return std::move(*scored);
        },
        run.cancel);
    RunScores scores;
    scores.parts.push_back(execute_run(run, others, model, progress.part(0), on_status));
    app_part.join();
    run.cancel.throw_if_cancelled();
    scores.parts.push_back(app_part.scores_or_failed(app_only.requested_metrics()));
    if (in_app) {
        insert_keys(scores.cpu_keys, *plan);
    }
    return scores;
}

// The scores of a run in one part: VMAF, NEG and VMAF v1 on the GPU when they
// are all it scores and the GPU scores them; otherwise in the app on the CPU
// with PSNR, SSIM and XPSNR (cpu_plan); otherwise, or when that fails too,
// FFmpeg's (the metrics FFmpeg cannot score in the app beside it:
// score_app_only_beside).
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

// Whether the GPU's pass (`gpu`) can score the run's CPU metrics (`cpu`)
// beside its own, from the frames it decodes, exactly as their own run
// would: pictures that reach the CPU's scorer as in that run
// (pass_feeds_cpu_metrics); every CPU metric of the run in `cpu`, none left
// to an FFmpeg of its own (run_cpu_metrics's XPSNR beside); scored for the
// GPU's frames, which XPSNR alone with a frame subsample is not
// (run_cpu_metrics scores it for every frame); and not to libvmaf's CUDA code
// without VMAF v1 (score_decoded_cuda).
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

// Moves the scores of `keys` out of `scores` into scores of their own, for the
// same frames.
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

// The GPU for the CPU metrics' CIEDE2000, CAMBI and MS-SSIM (cpu.extra_gpu) when they are scored beside `pass`: the
// GPU VMAF's own on Vulkan, else the one VMAF would run on.
std::optional<int> beside_gpu(const GpuPlan& cpu, const GpuPlan& pass) {
    if (cpu.extra_gpu && pass.backend == PlanRoute::vulkan && pass.device >= 0) {
        return pass.device;
    }
    return cpu.extra_gpu;
}

// Puts the CPU metrics' plan (`cpu`) beside the GPU pass's (`pass`): its metrics and how CpuScorer scores them.
void put_beside(GpuPlan& pass, const GpuPlan& cpu) {
    pass.beside = plan_keys(cpu);
    pass.threads = cpu.threads;
    pass.frame_rate = cpu.frame_rate;
    pass.cambi = cpu.cambi;
    pass.extra_gpu = beside_gpu(cpu, pass);
    pass.kept_on_cpu = cpu.kept_on_cpu;
    pass.vmaf_model = cpu.vmaf_model;
    pass.vmaf_on_vulkan = cpu.vmaf_on_vulkan;
}

// The run's GPU metrics (`gpu`) with its CPU metrics (`cpu`) beside them in
// one GPU pass, from one decode of each video (shares_pass). Throws what
// score_on_gpu throws.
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

// The run's GPU metrics (`gpu`, with `gpu_options`) and its CPU metrics (with
// `cpu_options`: in the app by `cpu`, or else by FFmpeg's filters), each from
// a decode of its own and at the same time, as two tasks score them: the
// CPU's on a thread beside. Each falls back as its task would: VMAF to the
// CPU in the app, then to FFmpeg's libvmaf, PSNR, SSIM and XPSNR to FFmpeg's
// filters. The statuses are the GPU's.
RunScores score_apart(const RunFrames& run, const VmafOptions& gpu_options, const VmafOptions& cpu_options,
                      const GpuPlan& gpu, const std::optional<GpuPlan>& cpu, const std::string& model,
                      const ProgressCallback& on_progress, const StatusCallback& on_status) {
    SlowerProgress progress(on_progress, 2);
    bool in_app = false;  // set on the CPU's thread, read once it has ended
    ScoresBeside cpu_part(
        [&, cpu_progress = progress.part(1)](const CancelToken& stop) {
            if (cpu) {
                if (std::optional<ParsedScores> scored =
                        run_cpu_metrics(run.with_cancel(stop), cpu_options, *cpu, cpu_progress, nullptr)) {
                    in_app = true;
                    return std::move(*scored);
                }
            }
            try {
                return execute_run(run.with_cancel(stop), cpu_options, "", cpu_progress, nullptr);
            } catch (const AppOnlyUnavailable& error) {
                ParsedScores none;  // they were all: they fail, the GPU's metrics stand
                none.failed.insert(error.refused.begin(), error.refused.end());
                return none;
            }
        },
        run.cancel);
    RunScores scores;
    scores.gpu_backend = gpu.backend;
    std::optional<ParsedScores> gpu_scores = run_on_gpu(run, gpu_options, gpu, progress.part(0), on_status);
    if (gpu_scores) {
        insert_keys(scores.gpu_keys, gpu);
    } else if (const std::optional<GpuPlan> on_cpu = cpu_plan(run, gpu_options);
               on_cpu && (gpu_scores = run_cpu_metrics(run, gpu_options, *on_cpu, progress.part(0), on_status))) {
        insert_keys(scores.cpu_keys, *on_cpu);
    } else {
        gpu_scores = execute_run(run, gpu_options, model, progress.part(0), on_status);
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

// The scores of a run of VMAF, NEG or VMAF v1 with PSNR, SSIM or XPSNR whose
// GPU scores the former (a task plan_tasks made, with share_decode, for
// videos the app decodes in software), or nothing for any other run
// (score_alone). Where it can (shares_pass), one GPU pass scores both from one
// decode of each video. Otherwise, or when that pass fails, the two are
// scored apart, at the same time, as two tasks would score them
// (score_apart).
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
        return std::nullopt;  // FFmpeg's libvmaf calculates them all on the CPU
    }
    const VmafOptions cpu_options = part_of(options, true);
    const std::optional<GpuPlan> cpu = cpu_plan(run, cpu_options);
    if (cpu && shares_pass(run, *gpu, *cpu, cpu_options)) {
        try {
            return score_shared(run, options, *gpu, *cpu, on_progress, on_status);
        } catch (const std::exception& error) {
            if (ends_the_run(error)) {
                throw;
            }
            logger.warning("VMAF on the GPU with " + metric_names(*cpu) +
                           " beside it failed; scoring them apart: " + error.what());
        }
    }
    return score_apart(run, gpu_options, cpu_options, *gpu, cpu, model, on_progress, on_status);
}

// HDR VMAF's plan for the run (backend "hdr"), or why it fails for this pair: videos it does not take (not PQ, say),
// or a model it cannot load or that refuses the size. Neither decodes anything.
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
    plan.hdr_colours = std::get<HdrColours>(colours);
    // libvmaf's threads when its features are on the CPU: half the cores by default, beside its conversion threads.
    // Each keeps its own 4K feature buffers: on the Core Ultra 9 285K, 12 threads scored 4K as fast as 24 (8.5 s
    // against 9.0 s for 480 frames) with 3.2 GB less memory (5.0 GB against 8.1 GB).
    plan.hdr_threads =
        options.n_threads > 0 ? options.n_threads : std::max(1, static_cast<int>(run.environment.cores) / 2);
    if (options.vmaf_on_gpu) {
        // Its features on VMAF v1's Vulkan engine, on the GPU VMAF runs on, where the Vulkan engine scores VMAF
        // there (HdrScorer falls back to the CPU where it cannot). Where the engine failed its check, or VMAF is
        // libvmaf's CUDA code, it is not checked on this GPU: the features stay on the CPU, as the run's plan
        // counts them (heavy_cpu_unit), as do CIEDE2000, CAMBI and MS-SSIM set to the GPU (cpu_plan).
        if (const EnginePlace place = run_engine_place(run); place.on_engine) {
            plan.hdr_gpu = place.device;
        }
    }
    try {
        const std::optional<std::string_view> file = model_file_of(options.model_hdr);
        if (!file) {
            throw std::invalid_argument("Not an HDR VMAF model: " + options.model_hdr);
        }
        plan.models.emplace_back("vmaf_hdr", std::string(*file));
        plan.hdr_model_file = std::string(*file);
        // Which model scores HDR VMAF: Auto's pick for the size compared, or the one chosen.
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
    return plan;
}

// The log line of HDR VMAF's libvmaf and threads, as a run starts it (HdrScorer logs where its features and its
// pictures' conversion go).
void log_hdr_vmaf(const GpuPlan& plan) {
    const std::string converters =
        std::to_string(hdr_conversion_threads(std::thread::hardware_concurrency(), plan.hdr_gpu.has_value()));
    if (plan.hdr_gpu) {
        logger.info("HDR VMAF in the app: its features on the GPU where the engine takes them, its pictures "
                    "converted on the GPU where it can, else on " + converters + " CPU threads; " +
                    cpu_library_build() + ", " + std::to_string(plan.hdr_threads) + " threads");
    } else {
        logger.info("HDR VMAF in the app: " + cpu_library_build() + ", " + std::to_string(plan.hdr_threads) +
                    " threads, its pictures converted on " + converters);
    }
}

// HDR VMAF's part of a run (vmaf_hdr.h, `planned` by hdr_plan): scored in the app, in a process of its own where one
// is set, on the frames the other metrics compare (cropped, and at the size they are compared at), decoded by the
// app's decoders or by FFmpeg as theirs are. A pair it cannot score (`planned`'s failure), or a run of it that fails,
// fails HDR VMAF alone (the part's `failed`); Cancel and what makes the whole run again or refuses it end the run.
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

// HDR VMAF (`hdr`, hdr_plan's) beside the run's other metrics (`others`: VMAF, NEG and VMAF v1 on the GPU, PSNR, SSIM
// and XPSNR in the app), in one pass from one decode of each video, its scores the same as in a part of its own (it
// reads the frames that part would: shares_pass's rules, as for the CPU's metrics). The GPU's pass where the GPU scores
// VMAF, else HDR VMAF's own with the CPU's metrics beside. Nothing where they cannot share a pass, or where the pass
// fails for a reason that would not end the parts too: the parts are then scored one after the other.
std::optional<RunScores> score_hdr_beside(const RunFrames& run, const VmafOptions& others, const std::string& model,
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
            return std::nullopt;  // FFmpeg's libvmaf calculates them on the CPU
        }
    }
    const VmafOptions cpu_options = part_of(others, true);
    std::optional<GpuPlan> cpu;
    if (cpu_wanted) {
        cpu = cpu_plan(run, cpu_options);
        if (!cpu) {
            return std::nullopt;  // FFmpeg's filters score them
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
        plan.hdr_colours = hdr.hdr_colours;
        plan.hdr_model_file = hdr.hdr_model_file;
        plan.hdr_threads = hdr.hdr_threads;
        plan.hdr_gpu = hdr.hdr_gpu;
    }
    try {
        log_hdr_vmaf(hdr);
        ParsedScores scored = gpu ? score_on_gpu(run, others, plan, on_progress, on_status)
                                  : score_cpu_plan(run, others, plan, on_progress, on_status);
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
        logger.warning("HDR VMAF beside the run's other metrics failed; scoring them apart: " +
                       std::string(error.what()));
        return std::nullopt;
    }
}

// The frames one part's scores span; 0 for a part with none. Its step is
// that of its frame numbers (some metrics score every frame of a subsampled
// run), or the run's for a single score. Scores of every step-th frame
// span up to step - 1 frames past the last score, which may not be there:
// the estimate caps those, unless the container gave no length (the
// estimate is then 1).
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

// The frames a run compared, for its result, its pass's fps and Video
// Compare's frame box, once its parts' scores are in: the most any part
// spans, not the estimate it started from (estimate_total_frames), which a
// video shorter or longer than its length says gets wrong. The estimate
// stays where no part has scores.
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

// What a comparison's result says of the videos and the options, before its scores.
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
    if (!options.resample_test) {
        result.source_lead_frames = std::max(0LL, options.source_lead_frames);
        result.test_lead_frames = std::max(0LL, options.test_lead_frames);
    }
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

// The run's metrics in `options` (score_pair_once's): HDR VMAF in the
// others' pass where it can (score_hdr_beside); else a part of its own, after
// the others (score_hdr), they scored as they would be without it. VMAF v1 on
// a picture too small for its model fails alone, before anything is scored
// (vmaf_v1_size_refusal).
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
        scores = score_hdr_beside(run, others, model, std::get<GpuPlan>(*hdr), on_progress, on_status);
    }
    const bool hdr_apart = hdr && !scores;
    const long long parts = (with_others ? 1 : 0) + (hdr_apart ? 1 : 0);
    if (!scores && with_others) {
        const ProgressCallback progress = part_in_sequence(on_progress, 0, parts);
        scores = score_gpu_and_cpu(run, others, model, progress, on_status);
        if (!scores) {
            scores = score_alone(run, others, model, progress, on_status);
        }
    } else if (!scores) {
        scores.emplace();
    }
    if (hdr_apart) {
        VmafOptions hdr_only = scored;
        for (const std::string& key : others.requested_metrics()) {
            hdr_only.set_metric_enabled(key, false);
        }
        ParsedScores hdr_part =
            score_hdr(run, hdr_only, *hdr, part_in_sequence(on_progress, parts - 1, parts), on_status);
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

// `options` with only `keys` of its metrics asked for.
VmafOptions with_metrics_only(const VmafOptions& options, const std::vector<std::string>& keys) {
    VmafOptions only = options;
    for (const std::string& key : options.requested_metrics()) {
        only.set_metric_enabled(key, std::find(keys.begin(), keys.end(), key) != keys.end());
    }
    return only;
}

}  // namespace

namespace run_parts {

// score_run_metrics; where a pass of it does not fit in memory (MemoryShort,
// memory_fit.h), its metrics in two passes of half of them each, one after
// the other, a half that does not fit halved again. Each metric is scored
// from the same frames by the same code as in one pass.
RunScores score_fitting(const RunFrames& run, const VmafOptions& options, const std::string& model,
                        const ProgressCallback& on_progress, const StatusCallback& on_status) {
    std::optional<std::pair<std::vector<std::string>, std::vector<std::string>>> halves;
    try {
        return score_run_metrics(run, options, model, on_progress, on_status);
    } catch (const MemoryShort& error) {
        halves = halve_metrics(options.requested_metrics(), error.gpu());
        if (!halves) {
            throw;  // only a pass that could be split throws it (score_watched): never here
        }
        logger.warning(std::string(error.what()) + ": scoring the metrics in two passes, " + join(halves->first, ", ") +
                       ", then " + join(halves->second, ", "));
        if (on_status) {
            on_status({"Not enough memory for all the metrics at once (" + std::string(error.what()) +
                       "); calculating them in two passes\xE2\x80\xA6"});
        }
    }
    RunScores scores = score_fitting(run, with_metrics_only(options, halves->first), model,
                                     part_in_sequence(on_progress, 0, 2), on_status);
    RunScores second = score_fitting(run, with_metrics_only(options, halves->second), model,
                                     part_in_sequence(on_progress, 1, 2), on_status);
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
