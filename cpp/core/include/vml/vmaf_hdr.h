// In-process HDR VMAF scoring (Netflix HDR VMAF models). Converts inputs to
// the model's ICtCp (PQ, BT.2020, limited 4:2:0 16-bit) display target and
// extracts features via the Vulkan VMAF v1 engine (with GPU conversion verified
// bit-exact on frame 0 against libvmaf's zimg conversion) or multithreaded CPU
// zimg conversion + libvmaf fallback.
#pragma once

#include <libvmaf/picture.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <variant>

#include "vml/libvmaf_cpu.h"
#include "vml/pair_scorer.h"
#include "vml/video.h"

namespace vml {

class GpuFrameStream;  // gpu_frames.h
struct GpuPlan;        // gpu_plan.h
struct PairRequest;    // pair_pass.h

// Conversion target parsed from an HDR VMAF model's "conversion_target" JSON
// (colour space, pixel format, bit depth, and display short-side: 1080 or 2160).
struct HdrModelTarget {
    VmafColor colour{};
    VmafPixelFormat pixel_format = VMAF_PIX_FMT_UNKNOWN;
    unsigned bit_depth = 0;
    unsigned display = 0;
};

// Reads the conversion target from `file`; throws LibvmafError if not a valid HDR VMAF model.
HdrModelTarget hdr_model_target(const std::filesystem::path& file);

// Source and distorted colour descriptors for libvmaf's HDR picture conversion.
struct HdrColours {
    VmafColor source{};
    VmafColor distorted{};
};

// HDR VMAF configuration embedded in GpuPlan::hdr.
struct HdrPart {
    HdrColours colours{};
    std::string model_file{};  // UTF-8 path to the HDR model file
    int threads = 0;           // libvmaf thread count for CPU feature fallback (>= 1)
    int asked_threads = 0;     // VmafOptions::n_threads: no more converting threads than this (0 = automatic)
    // Vulkan GPU ordinal (-1 = auto) for GPU features/conversion; nullopt forces CPU.
    std::optional<int> gpu{};
    bool speed_on_cpu = false;  // run SpEED on CPU even when other features use GPU
};

// Resolves HDR colour metadata for a pair (sharing missing tags via
// with_shared_colours() and defaulting untagged PQ matrix/primaries to BT.2020),
// or returns an error string if non-PQ or using unsupported matrix/primaries.
std::variant<HdrColours, std::string> hdr_colours(VideoInfo source, VideoInfo distorted);

// Computes source and distorted conversion targets matching libvmaf's
// conversion_policy.c (scaling short side to `model.display`, bicubic up /
// lanczos down). Throws std::invalid_argument on >4x display size, aspect mismatch or an odd width or height.
std::array<VmafPictureConvertTarget, 2> hdr_targets(unsigned source_width, unsigned source_height,
                                                    unsigned distorted_width, unsigned distorted_height,
                                                    const HdrModelTarget& model);

// True if `picture` already satisfies `target` (vmaf_conversion_policy_picture_matches).
bool picture_matches(const VmafPicture& picture, const VmafPictureConvertTarget& target);

// Chooses CPU conversion thread count for `cores` logical cores: 1/3 (1..12)
// when features run on CPU, or 2/3 (1..16) when features run on GPU; never more than `asked` unless that is 0.
int hdr_conversion_threads(unsigned cores, bool features_on_gpu, int asked);

// PairScorer for HDR VMAF. Uses Vulkan GPU conversion + features when available
// (verifying frame 0 and a full-ramp luma check bit-exact against zimg, falling
// back to CPU conversion on any mismatch), otherwise multithreaded CPU conversion.
class HdrScorer : public PairScorer {
public:
    // Constructs a scorer for `width` x `height` 4:2:0 frames at `bit_depth`
    // using `how` and `n_subsample`. If `shared` is provided and GPU conversion
    // is active, add_decoded() copies frames directly on-GPU. Throws LibvmafError
    // or std::invalid_argument (invalid target dimensions).
    HdrScorer(int width, int height, int bit_depth, const HdrPart& how, int n_subsample,
              GpuFrameStream* shared = nullptr);
    ~HdrScorer() override;
    HdrScorer(const HdrScorer&) = delete;
    HdrScorer& operator=(const HdrScorer&) = delete;

    std::size_t frame_bytes() const override;
    void add(std::span<const std::uint8_t> reference, std::span<const std::uint8_t> distorted) override;
    void add_planes(const FramePlanes& reference, const FramePlanes& distorted) override;

    // Tells `on_gpu_metrics`, if set, whether the features run on the GPU, now and if they leave it later.
    void report_place(GpuMetricsReport on_gpu_metrics);

    // True if add_decoded() can copy directly on-GPU without host download.
    bool takes_decoded() const;

    // Submits a decoded frame pair (copied on-GPU if takes_decoded(), else downloaded;
    // frame 0 is always downloaded to verify GPU conversion bit-exactness).
    void add_decoded(GpuFrameStream& reference, int reference_slot, GpuFrameStream& test, int test_slot);

    // Returns scored frame indices and "vmaf_hdr" scores rounded to 6 decimals.
    PairScores finish() override;

private:
    struct State;
    std::unique_ptr<State> state_;
};

// Executes an HDR VMAF plan using in-process PairStreams decoding (GPU-shared
// copy when GPU conversion is active, otherwise host frames).
PairScores score_decoded_hdr(const PairRequest& request, const GpuPlan& plan);

}  // namespace vml
