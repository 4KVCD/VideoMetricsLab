// The CPU route's metrics that the bundled Vulkan engine also calculates,
// CIEDE2000, CAMBI, MS-SSIM, MS-SSIM YUV and VMAF YUV's U and V, on the GPU
// from the pairs CpuScorer scores, all of them in one of the engine's
// contexts. On the CPU they were the slowest of its metrics: at 4K 10-bit
// beside VMAF on an RTX 5090 a 240-frame run took 10.0 s with CIEDE2000 and
// 5.8 s with CAMBI against 3.7 s for VMAF alone.
#pragma once

#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "vml/libvmaf.h"
#include "vml/options.h"
#include "vml/pair_scorer.h"

namespace vml {

class GpuFrameStream;  // gpu_frames.h

// Which of `metrics` (CpuScorer's keys) the GPU may calculate: CIEDE2000,
// MS-SSIM and MS-SSIM YUV with its planes, and CAMBI where the GPU takes all
// of its libvmaf options (`cambi_options`: not a test video scored at another
// size or bit depth). None of `kept_on_cpu` (those set to the CPU:
// kept_on_cpu_of). Not VMAF YUV's U and V, which have a rule of their own
// (chroma_vmaf_fits_gpu).
std::vector<std::string> gpu_metrics_of(const std::vector<std::string>& metrics,
                                        const std::vector<std::pair<std::string, std::string>>& cambi_options,
                                        const std::vector<std::string>& kept_on_cpu = {});

// Whether `key` is one of the CPU metrics the Vulkan engine may calculate (gpu_metrics_of): CIEDE2000, CAMBI,
// MS-SSIM, and MS-SSIM YUV with its planes.
bool engine_takes_cpu_metric(std::string_view key);

// Those of `keys` the engine may take that `options` set to the CPU (VmafOptions::on_gpu_chosen), every MS-SSIM
// key together: libvmaf calculates MS-SSIM's luma in MS-SSIM YUV's pass.
std::vector<std::string> kept_on_cpu_of(const std::vector<std::string>& keys, const VmafOptions& options);

// Which of `keys` (CpuScorer's) may go to the GPU, in `keys`' order: gpu_metrics_of's with `extra_gpu_offered`
// (CAMBI's options aside), VMAF YUV's U and V (and VMAF YUV, as a task names them) with
// `chroma_vmaf_offered` (VMAF's GPU is the Vulkan engine's: GpuPlan::vmaf_on_vulkan). Where they go is decided only
// as the scorer starts: it keeps a metric the GPU cannot take (U and V above 10 bits or with a model file, say) on
// the CPU. None of `kept_on_cpu` (gpu_metrics_of's).
std::vector<std::string> may_run_on_gpu(const std::vector<std::string>& keys, bool extra_gpu_offered,
                                        bool chroma_vmaf_offered, const std::vector<std::string>& kept_on_cpu = {});

// The CPU scorer's metrics `keys` as a task's name in the log and vml-cli's list of what a run calculates gives
// them: "PSNR; CAMBI and CIEDE2000 (ΔE) on the GPU where it can", those in `maybe_gpu` (may_run_on_gpu) named so,
// as where they go is decided only as the scorer starts (it says so then: StatusKind::metrics_on_gpu).
std::string cpu_metrics_text(const std::vector<std::string>& keys, const std::vector<std::string>& maybe_gpu);

// The same before VMAF's GPU backend is known: CAMBI, CIEDE2000 and MS-SSIM named so where `options` set them
// to the GPU, VMAF YUV's U and V and HDR VMAF (its features) with `vmaf_offered` (VMAF's place is the GPU).
std::string cpu_metrics_text(const std::vector<std::string>& keys, const VmafOptions& options, bool vmaf_offered);

// GpuMetricsScorer's metrics failed after they started (a lost device, say),
// or the GPU had no memory for them, as CpuScorer says it: the pass is made
// again (score_plan_or_again in gpu_pass.cpp), its other metrics failing for
// this alone otherwise.
class GpuMetricsFailed : public LibvmafError {
public:
    using LibvmafError::LibvmafError;
};

// Calculates CIEDE2000, CAMBI, MS-SSIM, MS-SSIM YUV and VMAF YUV's U and V,
// any of them together, in one VMAF v1 context of the engine without VMAF v1's
// own features. It is given every pair in order; every `n_subsample`th is
// scored.
class GpuMetricsScorer {
public:
    // `metrics`: gpu_metrics_of's, and VMAF YUV's U and V where
    // chroma_vmaf_fits_gpu, scored with `vmaf_model` (the run's model= value).
    // `device` is Vulkan's number for the GPU, -1 for the one VMAF would run
    // on (chosen_vulkan_device). A metric the engine does not start is left
    // out (metrics()). Throws VmafVulkanError when it starts none. With
    // `shared` (the test video's decoder, which shares its GPU memory with the
    // source's) and an even size, the decoders copy the pairs' planes that its
    // metrics read on the GPU into the engine's memory, which `shared` imports
    // (SharedSlots, takes_shared): for this scorer no picture goes through
    // system memory. Where the decoders copy no chroma (GpuFrameStream::
    // copies_planes) for a metric that reads it, or the import fails, the
    // pairs go through system memory as without it (the log says why).
    GpuMetricsScorer(int width, int height, int bit_depth, int device, std::vector<std::string> metrics,
                     int n_subsample, const std::vector<std::pair<std::string, std::string>>& cambi_options,
                     const std::string& vmaf_model, GpuFrameStream* shared = nullptr);
    ~GpuMetricsScorer();
    GpuMetricsScorer(const GpuMetricsScorer&) = delete;
    GpuMetricsScorer& operator=(const GpuMetricsScorer&) = delete;

    // The metrics it calculates.
    const std::vector<std::string>& metrics() const;

    // Whether the next pair is scored (every n_subsample-th), and whether it
    // is read at all: with U or V the source's picture of every pair is, as
    // VMAF's motion reads the frame before. A pair that is not read is only
    // counted, and may be given as no planes.
    bool scores_next() const;
    bool reads_next() const;

    // Whether one of its metrics reads the source's pictures
    // (MetricDefinition::reads_reference): all do but CAMBI. Without it they
    // may be given unfilled, as may the test video's picture of a pair that is
    // not scored.
    bool reads_reference() const;

    // Scores the next pair (4:2:0 where a metric reads the chroma, whose
    // planes are read half the size rounded down, as libvmaf's pictures hold
    // them; else the luma alone). The planes are copied before it returns.
    void add(const FramePlanes& reference, const FramePlanes& distorted);

    // Whether it reads nothing but the two luma planes: MS-SSIM (with CAMBI
    // or not) without a metric of the chroma. A caller whose decoders' pictures
    // nothing else reads may then have them written straight into the engine's
    // memory (add_decoded), skipping libvmaf's picture.
    bool takes_luma_alone() const;

    // Scores the next pair (takes_luma_alone, reads_next) whose luma planes `write` puts
    // straight into the engine's memory: it is given where the source's and
    // the test video's go, each to be written packed (width x sample bytes a
    // row), as a decoder downloads it.
    void add_decoded(const std::function<void(std::uint8_t* reference, std::uint8_t* distorted)>& write);

    // Whether the decoders' pictures reach the engine on the GPU (the
    // constructor's `shared`): the pairs are then given only to add_shared
    // (add and add_decoded throw std::logic_error).
    bool takes_shared() const;

    // Scores the next pair (takes_shared) held by the decoders: each copies
    // the planes the metrics read on the GPU into the engine's next slot.
    // Throws GpuDecodeFailedError when a decoder fails to copy.
    void add_shared(GpuFrameStream& reference, int reference_slot, GpuFrameStream& test, int test_slot);

    // The values for the pairs scored, in order, by libvmaf's feature names:
    // "ciede2000" as libvmaf's 45 - 20 log10(dE00) (+infinity for identical
    // pictures), "float_ms_ssim" and with MS-SSIM YUV "float_ms_ssim_cb" and
    // "float_ms_ssim_cr"; CAMBI's score as "cambi" (libvmaf names it from its
    // options), and U's and V's VMAF by their keys, to 6 decimals as the run's
    // VMAF. Throws LibvmafError (VmafVulkanError among them).
    std::map<std::string, std::vector<double>> finish();

private:
    struct State;
    std::unique_ptr<State> state_;
};

}  // namespace vml
