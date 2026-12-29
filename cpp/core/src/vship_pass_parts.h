// Pure-logic helpers for Vship passes (vship_pass.cpp) requiring neither libvship nor a GPU:
// video/layout planning, frame range calculation, and result assembly. Private to vml_core.
#pragma once

#include <array>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "vml/cvvdp.h"
#include "vml/frame_range.h"
#include "vml/direct_metrics.h"
#include "vml/results.h"
#include "vml/video.h"
#include "vml/vship.h"
#include "vship_run_parts.h"

namespace vml::vship_parts {

enum class VideoSide { source, distorted };

inline std::optional<std::string>& decoder_for(HardwareDecoding& pair, VideoSide side) {
    return side == VideoSide::source ? pair.source : pair.distorted;
}

// Decode, format, and color-space plan for one video in a Vship pass.
struct VideoPlan {
    VideoInfo info;
    std::optional<CropBox> crop;
    VideoSide side = VideoSide::source;
    std::string label;                   // "reference" or "test video" for logs/errors
    std::optional<std::string> hwaccel;  // FFmpeg hwaccel name, or nullopt for software
    std::optional<std::pair<VshipImageFormat, std::string>> passthrough;
    VshipImageFormat image;
    std::pair<int, int> size;  // Target comparison dimensions
    vship_api::Colorspace colour;
    VshipImageFormat::Layout layout;
};

// Plans decoding, scaling, pixel layout, and shared color/chroma metadata for [source, test].
// Untagged chroma siting or color tags are borrowed from the other video (or guessed) and logged.
std::array<VideoPlan, 2> plan_videos(const DirectMetricRequest& request, const PassPlan& plan);

// Returns a refusal reason if Vship cannot score `video` bit-identically from VMAF's decoded
// frames at `bit_depth`, or nullopt if compatible. VMAF passes widen 8-bit videos to 10-bit
// differently when scaled or full-range, and decoders don't scale native 4:2:2/4:4:4 chroma.
std::optional<std::string> vmaf_form_refusal(const VideoInfo& video, bool scaled, int bit_depth);

// Adjusts `video` to match VMAF's pass format when vmaf_form_refusal() succeeds (e.g., 8->10 bit).
VideoPlan in_vmaf_form(VideoPlan video, int bit_depth);

// Returns true if `image` uses 4:2:0 chroma subsampling.
inline bool is_420(const VshipImageFormat& image) { return image.subw == 1 && image.subh == 1; }

// Frame selection and progress bounds for a Vship pass.
struct PassFrames {
    int step = 1;  // Subsampling step (1 = every frame)
    // Pass decode/comparison range, and CVVDP's whole-second range (unioned into `range` when active).
    FrameRange range;
    FrameRange cvvdp_range;
    long long expected = 0;     // Expected frames from decode_start onward
    long long total_units = 1;  // Progress denominator (`expected` rounded up to whole steps)
};

// Computes decode/scoring frame ranges for `keys`. Throws VshipUnavailableError if metrics
// in the same pass have different subsampling steps.
PassFrames plan_frames(const DirectMetricRequest& request, const std::vector<std::string>& keys);

// Returns true if source frame `frame` is decoded and sampled by `frames`.
bool takes_frame(const PassFrames& frames, long long frame);

// Returns [first, last) pair indices within the compared range out of `pairs` decoded pairs
// (excluding CVVDP warm-up and VMAF look-ahead frames).
std::pair<long long, long long> pairs_in_range(const PassFrames& frames, long long pairs);

// Raw scores collected from completed Vship lanes (excluding failed metrics).
struct PassScores {
    // CVVDP display config (rounded identity values) and per-second JOD windows.
    struct Cvvdp {
        CvvdpSettings settings;
        std::vector<CvvdpWindow> windows;
    };

    long long pairs = 0;
    std::vector<std::pair<std::string, std::vector<float>>> by_metric;  // (metric key, per-pair scores)
    std::optional<Cvvdp> cvvdp;
};

// Converts raw PassScores into a MetricResultSet with provenance (`build_name`) and trimmed ranges.
MetricResultSet pass_results(const DirectMetricRequest& request, const PassPlan& plan, const PassFrames& frames,
                             const std::string& build_name, PassScores scores);

}  // namespace vml::vship_parts
