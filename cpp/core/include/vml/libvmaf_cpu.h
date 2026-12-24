// In-process CPU scoring for libvmaf-fast feature extractors (PSNR, SSIM,
// XPSNR, MS-SSIM, CAMBI, CIEDE2000, PSNR-HVS-M, and YUV variants), with
// optional Vulkan offloading for supported heavy extractors (gpu_cpu_metrics.h).
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <initializer_list>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "vml/chroma_vmaf.h"
#include "vml/libvmaf.h"
#include "vml/metrics.h"
#include "vml/pair_scorer.h"
#include "vml/threads.h"
#include "vml/video.h"

namespace vml {

class GpuFrameStream;    // gpu_frames.h
class GpuMetricsScorer;  // gpu_cpu_metrics.h
struct GpuPlan;          // gpu_plan.h
struct PairRequest;      // pair_pass.h

// Relative CPU cost tier per frame pair, used to size libvmaf thread/buffer pools.
enum class CpuMetricsCost {
    light,   // PSNR, SSIM, XPSNR: capped at 8 threads
    medium,  // PSNR-HVS-M: capped at 12 threads
    heavy,   // MS-SSIM, CAMBI, CIEDE2000: all available threads
};

// Whether an extractor initializes with defaults or requires explicit options.
enum class ExtractorStart { with_defaults, with_options };

// Metadata mapping an app metric key to its libvmaf-fast extractor, feature
// name(s), rounding precision, and post-processing formula (6:1:1 weighted
// average, 6:1:1 MSE-averaged PSNR, CIEDE2000 delta-E inversion, or chroma VMAF).
struct CpuFeature {
    enum class Value {
        feature,         // raw libvmaf feature value
        planes_611,      // (6 * Y + Cb + Cr) / 8
        planes_611_mse,  // PSNR of (6 * MSE_Y + MSE_Cb + MSE_Cr) / 8
        delta_e,         // 10^((45 - feature) / 20)
        chroma_vmaf,     // VMAF model run on U or V plane
    };
    std::string_view key;  // app metric key ("psnr", "ssim", "cambi", "ciede2000", ...)
    std::string_view extractor;
    std::string_view feature;
    int decimals;
    CpuMetricsCost cost = MustBeGiven();  // planes inherit parent metric's cost
    ExtractorStart start = MustBeGiven();
    Value value = Value::feature;
    std::string_view cb = {};  // chroma feature names for 6:1:1 metrics
    std::string_view cr = {};
};

// Looks up the CpuFeature for `key`, or nullptr if not scored by CpuScorer.
const CpuFeature* cpu_feature(std::string_view key);

// Returns true if `key` uses libvmaf helper threads per frame (MS-SSIM / MS-SSIM YUV).
bool helpers_share_pairs(std::string_view key);

// Returns true if any metric in `metrics` requires U/V chroma planes
// (6:1:1 metrics, PSNR-HVS-M, CIEDE2000, or VMAF v1 SpEED chroma).
bool cpu_metrics_read_chroma(const std::vector<std::string>& metrics);

// Returns true if CpuScorer preserves unrounded values alongside rounded ones
// (PSNR, SSIM, and PSNR/SSIM YUV planes, used to compose 6:1:1 aggregates).
bool keeps_exact(std::string_view key);

// Returns true if `key` (PSNR YUV avg. dB/MSE, SSIM YUV) can be synthesized
// from exact per-plane scores.
bool made_of_exact_planes(std::string_view key);

// Computes and rounds a 6:1:1 YUV metric score from unrounded Y, U, V values.
double yuv_score(std::string_view key, double y, double u, double v);

// Original distorted-video properties needed by CAMBI when frames were scaled
// or bit-depth-widened for comparison (0/false = same as compared frames).
struct CambiInput {
    int width = 0;
    int height = 0;
    int bit_depth = 0;
    bool pq = false;
};

// Derives CambiInput from the distorted video's cropped size, native bit depth,
// and shared HDR10/PQ transfer tag.
CambiInput cambi_input(const VideoInfo& source, const VideoInfo& distorted,
                       const std::optional<CropBox>& distorted_crop);

// Builds libvmaf CAMBI extractor options (`enc_bitdepth`, `enc_width`,
// `enc_height`, `eotf=pq`) in canonical order.
std::vector<std::pair<std::string, std::string>> cambi_options(const CambiInput& cambi, int width, int height,
                                                               int bit_depth);

// Returns a map of {metric_key -> reason} for metrics that libvmaf cannot run
// at (`width`, `height`, `bit_depth`) (e.g., MS-SSIM < 176 px, CAMBI < 216 or
// W+H > 6092, PSNR-HVS-M < 16 px or > 12-bit, CIEDE2000 unsupported bit depth)
// so they can be reported individually without failing the whole pass.
std::map<std::string, std::string> cpu_metrics_unfit(const std::vector<std::string>& metrics, int width,
                                                     int height, int bit_depth, const CambiInput& cambi);

// Provenance build string for in-app libvmaf-fast CPU scores (e.g. "libvmaf-fast v1.5 (CPU)").
std::string cpu_library_build();

// Callback invoked when CpuScorer starts, reporting which metrics offloaded to GPU.
using GpuMetricsReport =
    std::function<void(const std::vector<std::string>& metrics, const std::vector<std::string>& on_gpu)>;

// Configuration for CpuScorer (embedded in GpuPlan::cpu).
struct CpuPart {
    int threads = 0;     // libvmaf thread count (0 = auto)
    int frame_rate = 0;  // integer fps for XPSNR
    CambiInput cambi{};  // test-video metadata for CAMBI
    // Optional Vulkan device index (-1 = VMAF's GPU) for offloading CIEDE2000,
    // CAMBI, and MS-SSIM ("extra_gpu" in plan JSON).
    std::optional<int> gpu{};
    // Metrics explicitly forced to CPU despite `gpu` being available.
    std::vector<std::string> kept_on_cpu{};
    // VMAF model spec and Vulkan eligibility for VMAF YUV U/V planes.
    std::string vmaf_model{};
    bool vmaf_on_vulkan = false;
    int ssim_step = 1;
};

// In-process PairScorer running libvmaf-fast CPU extractors (and optional
// GpuMetricsScorer offload) on preallocated VmafPictures. Avoids FFmpeg's
// per-frame filter allocations and copies; holds luma-only pictures unless
// chroma is requested (odd chroma dimensions truncate down to match libvmaf).
class CpuScorer : public PairScorer {
public:
    // Initializes extractors for `metrics` (plus any `vmaf_models` loaded by
    // key) at `width` x `height` / `bit_depth`, scoring every `n_subsample`-th
    // frame. When `shared_decoder` is set, GPU-offloaded metrics attempt
    // zero-copy handover via add_decoded(). Throws LibvmafError.
    CpuScorer(int width, int height, int bit_depth, std::vector<std::string> metrics, int n_subsample = 1,
              const CpuPart& how = {}, const std::vector<std::pair<std::string, std::string>>& vmaf_models = {},
              GpuFrameStream* shared_decoder = nullptr);
    ~CpuScorer() override;
    CpuScorer(const CpuScorer&) = delete;
    CpuScorer& operator=(const CpuScorer&) = delete;

    std::size_t frame_bytes() const override { return frame_bytes_; }

    void add(std::span<const std::uint8_t> reference, std::span<const std::uint8_t> distorted) override;
    void add_planes(const FramePlanes& reference, const FramePlanes& distorted) override;

    // Fetches and scores a decoded frame pair directly from in-app decoders
    // (using page-locked DMA for NVIDIA, zero-copy planes for software, direct
    // GPU handover when takes_shared() is true, and overlapped dual downloads
    // when decoders allow).
    void add_decoded(GpuFrameStream& reference, int reference_slot, GpuFrameStream& test, int test_slot);

    // Like add_decoded(), also passing the fetched {reference, test} luma planes
    // to `also` before scoring so a co-resident scorer can reuse them.
    void add_decoded(GpuFrameStream& reference, int reference_slot, GpuFrameStream& test, int test_slot,
                     const std::function<void(Plane, Plane)>& also);

    // Flushes extractors and returns rounded per-frame scores in `metrics` order.
    PairScores finish() override;

    // All configured metric keys, and the subset currently offloaded to GPU.
    const std::vector<std::string>& metric_keys() const { return metrics_; }
    std::vector<std::string> gpu_metrics() const;

    // True if GPU-offloaded metrics consume decoder GPU slots directly
    // (callers must use add_decoded(); add/add_planes throw std::logic_error).
    bool takes_shared() const;

private:
    // Initializes `gpu_` for eligible metrics and leaves the rest in `libvmaf_metrics_`.
    void start_gpu(int width, int height, int bit_depth, const CpuPart& how,
                   const std::vector<std::pair<std::string, std::string>>& cambi_with, GpuFrameStream* shared_decoder);
    void score(PooledPair& pair);
    // Wraps a GPU scorer call so non-decoder failures throw GpuMetricsFailed.
    void give_gpu(const std::function<void()>& give);
    // True when every active metric runs on `gpu_` (libvmaf pictures can be skipped).
    bool gpu_alone() const;
    void download(VmafPicture& picture, GpuFrameStream& stream, int slot, std::size_t which);
    // Downloads both frames into libvmaf pictures (concurrently when allowed).
    void download_both(VmafPicture& reference_picture, GpuFrameStream& reference, int reference_slot,
                       VmafPicture& distorted_picture, GpuFrameStream& test, int test_slot);
    // Runs `take_reference` and `take_test` concurrently if safe, else sequentially.
    void take_both(const GpuFrameStream& reference, const GpuFrameStream& test,
                   const std::function<void()>& take_reference, const std::function<void()>& take_test);
    // Fast path for GPU-only passes bypassing libvmaf picture allocation; returns false if fallback needed.
    bool give_gpu_alone(GpuFrameStream& reference, int reference_slot, GpuFrameStream& test, int test_slot);
    // Copies FramePlanes into a VmafPicture.
    void fill(VmafPicture& picture, const FramePlanes& frame) const;
    // Returns true if `picture`'s planes are tightly packed (safe for direct decoder download).
    bool laid_out_packed(const VmafPicture& picture) const;
    void release();

    const Libvmaf& library_;
    std::vector<std::string> metrics_;
    std::vector<std::string> libvmaf_metrics_;  // subset computed by libvmaf CPU
    std::unique_ptr<GpuMetricsScorer> gpu_;     // optional GPU-offloaded metrics
    std::unique_ptr<ChromaVmaf> chroma_vmaf_;   // optional CPU VMAF YUV U/V scorer
    // Loaded VMAF models for libvmaf_metrics_, keyed by metric key.
    std::vector<std::pair<std::string, VmafModel*>> models_;
    std::string cambi_feature_;  // option-qualified CAMBI feature name in libvmaf
    unsigned step_ = 1;
    unsigned ssim_step_ = 1;
    std::optional<LibvmafHandles> sampled_ssim_;
    unsigned count_ = 0;
    VmafContext* context_ = nullptr;
    bool chroma_ = false;  // true if pictures include U/V planes
    bool odd_ = false;     // true if width or height is odd
    std::size_t sample_ = 1;
    PackedFrame packed_;             // packed layout for input spans
    std::size_t decoded_bytes_ = 0;  // byte size delivered by in-app decoders
    std::size_t frame_bytes_ = 0;
    // Page-locked VmafPicture buffers registered with NVIDIA's decoder.
    std::map<void*, GpuFrameStream*> pinned_;
    std::mutex pinned_mutex_;
    // Staging buffers for non-packed VmafPicture layouts (0 = ref, 1 = test).
    std::vector<std::uint8_t> staging_[2];
    SideThread side_;  // overlaps reference fetch with test fetch
};

// Cached probe verifying that bundled libvmaf-fast supports XPSNR's "psnr" option.
bool cpu_scores_xpsnr();

// Returns the highest CpuMetricsCost tier among `metrics`.
CpuMetricsCost cpu_metrics_cost(const std::vector<std::string>& metrics);

// Computes preallocated picture-pair pool size for CpuScorer within RAM caps
// (200/270/420/800 MB by tier, +50% for chroma, minimum 2 pairs, +1 for XPSNR).
int cpu_pairs(int width, int height, int bit_depth, int threads, bool xpsnr, bool chroma, CpuMetricsCost cost);

// Threads for the CPU metrics `keys` when the user leaves the number to the app: every one of the `logical` cores,
// but three quarters of them for MS-SSIM alone on 8 or more cores that run two threads each: as fast or faster there,
// for 15 to 25 % less CPU time (Ryzen 7 8845HS, Core i7-10700). `physical`: number of cores, 0 = unknown.
int automatic_cpu_threads(const std::vector<std::string>& keys, unsigned logical, unsigned physical);

// Thread split between per-frame worker threads and MS-SSIM helper threads.
struct CpuThreads {
    int pairs;
    unsigned frame_threads;
    unsigned helpers;
};

// Splits `threads` into frame threads, pool pairs, and MS-SSIM helpers
// (1 frame thread per 3 threads for MS-SSIM-only passes to cut RAM usage).
CpuThreads cpu_threads(int width, int height, int bit_depth, int threads, const std::vector<std::string>& metrics,
                       bool chroma);

// Copies selected planes (0 = Y, 1 = U, 2 = V) from `frame` into `picture`
// (truncating odd chroma dimensions down to match libvmaf).
void fill_picture(VmafPicture& picture, const FramePlanes& frame, std::size_t sample,
                  std::initializer_list<int> planes);

// Runs a PassKind::cpu pass with in-process decoding (PairStreams), handling
// crop, scaling (verified via scaling_refusal), widening, and optional
// vvdec-vulkan for VVC. Throws GpuDecodeUnavailableError, GpuDecodeFailedError,
// LibvmafError, or Cancelled.
PairScores score_decoded_cpu(const PairRequest& request, const GpuPlan& plan);

}  // namespace vml
