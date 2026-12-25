// Vulkan GPU acceleration for libvmaf-route metrics (CIEDE2000, CAMBI,
// MS-SSIM, MS-SSIM YUV, and VMAF YUV's U/V planes) in a single shared engine
// context, avoiding CPU bottlenecks on these metrics at 4K.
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

// Filters `metrics` to those eligible for GpuMetricsScorer (CIEDE2000, MS-SSIM,
// MS-SSIM YUV, and CAMBI when `cambi_options` are GPU-compatible), excluding
// `kept_on_cpu` and VMAF YUV chroma (checked separately by chroma_vmaf_fits_gpu).
std::vector<std::string> gpu_metrics_of(const std::vector<std::string>& metrics,
                                        const std::vector<std::pair<std::string, std::string>>& cambi_options,
                                        const std::vector<std::string>& kept_on_cpu = {});

// Returns true if `key` is one of the CPU-route metrics the Vulkan engine can
// offload (CIEDE2000, CAMBI, MS-SSIM, MS-SSIM YUV and its planes).
bool engine_takes_cpu_metric(std::string_view key);

// Returns the subset of `keys` forced to CPU by `options` (grouping all MS-SSIM
// keys together since MS-SSIM YUV computes luma MS-SSIM in the same pass).
std::vector<std::string> kept_on_cpu_of(const std::vector<std::string>& keys, const VmafOptions& options);

// Returns the subset of `keys` (in order) that may run on the GPU given
// `extra_gpu_offered`, `chroma_vmaf_offered`, and `kept_on_cpu`. Final
// placement is decided at scorer startup.
std::vector<std::string> may_run_on_gpu(const std::vector<std::string>& keys, bool extra_gpu_offered,
                                        bool chroma_vmaf_offered, const std::vector<std::string>& kept_on_cpu = {});

// Formats a task's CPU metric list for logs and CLI output, annotating
// `maybe_gpu` metrics as "on the GPU where it can".
std::string cpu_metrics_text(const std::vector<std::string>& keys, const std::vector<std::string>& maybe_gpu);

// Overload used before VMAF's GPU backend is known, inferring GPU-eligible
// metrics from `options` and `vmaf_offered`.
std::string cpu_metrics_text(const std::vector<std::string>& keys, const VmafOptions& options, bool vmaf_offered);

// Thrown when GpuMetricsScorer fails mid-pass or runs out of VRAM, triggering
// a pass retry without failing the other metrics in the pass.
class GpuMetricsFailed : public LibvmafError {
public:
    using LibvmafError::LibvmafError;
};

// Scores CIEDE2000, CAMBI, MS-SSIM, MS-SSIM YUV, and VMAF YUV U/V together in
// one Vulkan VMAF v1 engine context (without VMAF v1 features), scoring every
// `n_subsample`-th frame pair.
class GpuMetricsScorer {
public:
    // Initializes the Vulkan engine on `device` (-1 = chosen_vulkan_device) for
    // `metrics` (unsupported metrics are omitted from metrics(); throws
    // VmafVulkanError if none start). When `shared` is provided and dimensions
    // are even, attempts zero-copy GPU handover via SharedSlots, falling back
    // to host memory if chroma copy or import is unavailable.
    GpuMetricsScorer(int width, int height, int bit_depth, int device, std::vector<std::string> metrics,
                     int n_subsample, const std::vector<std::pair<std::string, std::string>>& cambi_options,
                     const std::string& vmaf_model, GpuFrameStream* shared = nullptr, int frame_rate = 0);
    ~GpuMetricsScorer();
    GpuMetricsScorer(const GpuMetricsScorer&) = delete;
    GpuMetricsScorer& operator=(const GpuMetricsScorer&) = delete;

    // Metrics actively computed by this scorer.
    const std::vector<std::string>& metrics() const;

    // scores_next: true if the next frame pair is scored (every n_subsample-th).
    // reads_next: true if the next pair must be fed (always true for source when
    // VMAF U/V motion needs the preceding frame).
    bool scores_next() const;
    bool reads_next() const;

    // True if any active metric reads reference frames (all except CAMBI).
    bool reads_reference() const;

    // Submits the next host-memory frame pair (4:2:0 if chroma is needed, else
    // luma only); planes are copied before returning.
    void add(const FramePlanes& reference, const FramePlanes& distorted);

    // True if only luma planes are needed (allows direct add_decoded() uploads).
    bool takes_luma_alone() const;

    // Submits the next pair via callback `write(ref_y, dist_y)` writing packed
    // luma directly into engine staging memory (requires takes_luma_alone()).
    void add_decoded(const std::function<void(std::uint8_t* reference, std::uint8_t* distorted)>& write);

    // True if zero-copy GPU handover is active (callers must use add_shared()).
    bool takes_shared() const;

    // Submits the next pair directly from GPU decoder slots (requires
    // takes_shared()). Throws GpuDecodeFailedError on copy failure.
    void add_shared(GpuFrameStream& reference, int reference_slot, GpuFrameStream& test, int test_slot);

    // Flushes and returns per-frame scores keyed by libvmaf feature name
    // (`ciede2000`, `float_ms_ssim`, `float_ms_ssim_cb`, `float_ms_ssim_cr`,
    // `cambi`, and VMAF U/V keys rounded to 6 decimals). Throws LibvmafError.
    std::map<std::string, std::vector<double>> finish();

private:
    struct State;
    std::unique_ptr<State> state_;
};

}  // namespace vml
