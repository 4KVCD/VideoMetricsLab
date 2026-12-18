// GPU-accelerated VMAF v1 scoring (vmaf_v1.0.16 and variants), bit-exact with
// libvmaf's CPU implementation:
// - ADM3 and motion3 run in integer Vulkan shaders matching libvmaf's C code.
// - CAMBI and SpEED chroma run on Vulkan when supported by the model's options,
//   otherwise on libvmaf's CPU extractors in parallel with the GPU.
// - libvmaf predicts the final scores from the four extracted features.
// Supports zero-copy GPU handoff from NVIDIA/AMD/Windows decoders (gpu_frames.h).
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <string>

#include "vml/pair_scorer.h"
#include "vml/vmaf_v1_check.h"
#include "vml/vmaf_v1_features.h"
#include "vml/vmaf_v1_model_options.h"
#include "vml/vmaf_v1_pass.h"
#include "vml/vmaf_vulkan.h"

namespace vml {

// Provenance string for GPU VMAF v1 scores (e.g. "libvmaf-fast v1 (Vulkan: ADM3, motion3, CAMBI, SpEED)").
std::string v1_library_build();

// Configuration for constructing a V1Scorer.
struct V1ScorerOptions {
    int n_subsample = 1;             // score every Nth frame
    std::optional<int> device{};     // Vulkan device ordinal (nullopt = auto)
    std::optional<int> threads{};    // libvmaf CPU thread count for CAMBI/SpEED fallback (nullopt = auto)
    std::string name = "vmaf_v1";    // output metric key
    // Optional GPU decoder sharing memory with Vulkan for add_decoded() (null for host frames).
    GpuFrameStream* shared = nullptr;
    // Optional separate reference GPU decoder when it does not share `shared`'s
    // memory (requires all features to run on GPU; throws VmafV1Error otherwise).
    GpuFrameStream* shared_reference = nullptr;
    bool gpu_speed = true;  // false forces SpEED to CPU libvmaf
    // Read decoder textures directly without copying (requires release_later()).
    bool pictures = false;
    // Enable GPU picture conversion path (convert_on_gpu() for HDR VMAF).
    bool converts = false;
};

// PairScorer for VMAF v1 on Vulkan (4:2:0 packed or planar frames, 8..16 bits).
class V1Scorer : public PairScorer {
public:
    // Throws VmafV1Error, VmafVulkanError, or LibvmafError.
    V1Scorer(int width, int height, int bit_depth, const std::filesystem::path& model, const V1ScorerOptions& how);
    ~V1Scorer() override;
    V1Scorer(const V1Scorer&) = delete;
    V1Scorer& operator=(const V1Scorer&) = delete;

    std::size_t frame_bytes() const override { return frame_bytes_; }

    void add(std::span<const std::uint8_t> reference, std::span<const std::uint8_t> distorted) override;
    void add_planes(const FramePlanes& reference, const FramePlanes& distorted) override;

    // True if the next frame pair is scored (every n_subsample-th); unscored
    // pairs do not read distorted frames (only reference is needed for motion).
    bool scores_next() const;

    // Submits a pair from shared GPU decoders without host copies.
    void add_decoded(GpuFrameStream& reference, int reference_slot, GpuFrameStream& test, int test_slot);

    // Enables mixed GPU+CPU decoding (add_decoded_mixed()) before frame 0, or
    // returns false with reason in `why` (unsupported with pictures/converts mode
    // or CPU feature extractors).
    bool start_mixed(std::string& why);

    // Submits a pair where `gpu` holds one side on-GPU and `cpu` holds `host` side
    // in system memory (after start_mixed()). Distorted `cpu` may be empty when !scores_next().
    void add_decoded_mixed(VulkanScorer::HostSide host, const FramePlanes& cpu, GpuFrameStream& gpu, int gpu_slot);

    // True if SpEED is running on the Vulkan engine (false if on CPU libvmaf).
    bool calculates_speed() const;

    // True if reading decoder textures directly in-place (`pictures` mode).
    bool pictures() const;

    // Schedules `stream`'s `slot` for release once the engine finishes reading it
    // (reference slots wait an extra frame because motion reads the previous frame).
    void release_later(GpuFrameStream& stream, int slot, bool reference);

    // True if convert_on_gpu() is supported on this scorer, else sets `why`.
    bool can_convert_on_gpu(std::string& why) const;

    // Configures GPU HDR conversion plans (source, distorted) before frame 0;
    // returns false with reason in `why` if rejected (do not use scorer on failure).
    bool convert_on_gpu(const std::array<std::span<const std::uint32_t>, 2>& plans, std::string& why);

    // True if constructed with `shared` GPU decoder memory.
    bool shares_decoders() const;

    // Converts a single 16-bit frame of `side` (0 = source) on GPU into `out`
    // for bit-exact verification against CPU zimg.
    void test_convert(int side, const std::array<const std::uint16_t*, 3>& planes,
                      const std::array<std::ptrdiff_t, 3>& strides, const std::array<std::uint16_t*, 3>& out,
                      const std::array<std::ptrdiff_t, 3>& out_strides);

    // Flushes and returns extracted per-frame features (call after all frames are added).
    V1Features features();

    // Flushes, runs libvmaf prediction, and returns scores rounded to 6 decimals.
    PairScores finish() override;

private:
    struct State;
    std::unique_ptr<State> state_;
    std::size_t frame_bytes_ = 0;
};

}  // namespace vml
