// The parts of a Vship pass (vship_pass.cpp) that need neither Vship's library nor a GPU: how each video is laid out for
// Vship, which frames the pass decodes and scores, and its scores as the run's results. Private to vml_core.
#pragma once

#include <array>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "vml/cvvdp.h"
#include "vml/frame_range.h"
#include "vml/perceptual.h"
#include "vml/results.h"
#include "vml/video.h"
#include "vml/vship.h"
#include "vship_run_parts.h"

namespace vml::vship_parts {

enum class VideoSide { source, distorted };

// How one video of a pass is decoded and handed to Vship.
struct VideoPlan {
    VideoInfo info;
    std::optional<CropBox> crop;
    VideoSide side = VideoSide::source;
    std::string label;  // "reference" or "test video", for messages
    std::optional<std::string> hwaccel;  // how FFmpeg decodes it; nothing for software
    std::optional<std::pair<VshipImageFormat, std::string>> passthrough;
    VshipImageFormat image;
    std::pair<int, int> size;  // the size it is compared at
    vship_api::Colorspace colour;
    VshipImageFormat::Layout layout;
};

// How each video is decoded, sized and laid out for Vship: the source's plan, then the test video's. Decoding follows
// the run's GPU decode setting, per video and per codec; hardware decoding is bit-exact, so it changes only the speed.
// A video without chroma siting is read with the other's (shared_chroma_location), one without colour tags with the
// other's, and one without a colour matrix with the other's or the reference's guess (with_shared_colours); logged
// where that changes how one is read.
std::array<VideoPlan, 2> plan_videos(const PerceptualRequest& request, const PassPlan& plan);

// Why Vship does not score `video` from the pictures VMAF's pass decodes to compare at `bit_depth` bits, as it would
// from its own pass's, to the last bit; nothing where it does. VMAF's are 8-bit or 10-bit planes of the size and
// the depth compared at, 4:2:0, or with a 4:2:2 or 4:4:4 video's own chroma beside them, which the decoders do not
// scale (DecodePlan::keeps_own_chroma). Vship's pass keeps each video's own depth instead, and brings a video that is
// scaled (`scaled`) or full range to more bits by another way than VMAF's pass: its pictures, and the scores, would
// differ.
std::optional<std::string> vmaf_form_refusal(const VideoInfo& video, bool scaled, int bit_depth);

// `video` as Vship reads it from VMAF's pass, where vmaf_form_refusal refuses nothing: an 8-bit video compared at 10
// bits is a 10-bit one there.
VideoPlan in_vmaf_form(VideoPlan video, int bit_depth);

// Whether a frame of `image` has half the luma's columns and rows of chroma.
inline bool is_420(const VshipImageFormat& image) { return image.subw == 1 && image.subh == 1; }

// Which frames a pass decodes and scores.
struct PassFrames {
    int step = 1;  // every which frame
    // The frames compared and decoded; and CVVDP's, its whole seconds (of a range of frames, the nearest: `range` then
    // decodes both).
    FrameRange range;
    FrameRange cvvdp_range;
    long long expected = 0;     // the frames its videos should have for it, from the first decoded
    long long total_units = 1;  // what its progress counts to: `expected`, up to whole steps
};

// The frames a pass of the metrics `keys` (at least one) decodes and scores. Throws VshipUnavailableError for metrics
// scored at other steps than each other (CVVDP scores every frame: PerceptualRequest::step_of).
PassFrames plan_frames(const PerceptualRequest& request, const std::vector<std::string>& keys);

// Whether the pass takes the source's frame `frame`: one it decodes, at its step.
bool takes_frame(const PassFrames& frames, long long frame);

// The pairs (by their place, `pairs` in all) whose frames are in range: [first, last). A ranged run with CVVDP decodes
// frames before them for its look back, and one after (frame_range's looks_around, for VMAF's look ahead), which no
// Vship metric needs.
std::pair<long long, long long> pairs_in_range(const PassFrames& frames, long long pairs);

// What a finished pass's lanes scored: only the metrics that did not fail.
struct PassScores {
    // CVVDP's: the display it was scored on, as a saved score says it, and each second's JOD.
    struct Cvvdp {
        CvvdpSettings settings;
        std::vector<CvvdpWindow> windows;
    };

    long long pairs = 0;
    std::vector<std::pair<std::string, std::vector<float>>> by_metric;  // a frame metric's key, its score of every pair
    std::optional<Cvvdp> cvvdp;
};

// The pass's scores as the run's results, each metric's with where it came from (`build_name`: the Vship build, by the
// name scores record): per frame, those in range, and CVVDP's per second of video.
MetricResultSet pass_results(const PerceptualRequest& request, const PassPlan& plan, const PassFrames& frames,
                             const std::string& build_name, const PassScores& scores);

}  // namespace vml::vship_parts
