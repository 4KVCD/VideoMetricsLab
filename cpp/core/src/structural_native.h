// Shared by the two passes that score 3-SSIM and the HDR metrics from the decoders' own 4:2:0 pictures:
// their own pass (direct_builtin.cpp) and the one beside VMAF (structural_beside.cpp). Private to vml_core.
#pragma once

#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "vml/colour.h"
#include "vml/geometry.h"
#include "vml/pair_scorer.h"
#include "vml/structural.h"

namespace vml {

// What the kernels need to know: which metrics `keys` asks for, and both videos' colours.
StructuralOptions structural_options(const std::vector<std::string>& keys, const VideoColour& source,
                                     const VideoColour& distorted);

// Resolve the score member once per requested key. Nonstructural keys return nullptr.
using StructuralField = double StructuralScores::*;
StructuralField structural_field(std::string_view key);

// False where `keys` holds an HDR metric and PU21 does not take the videos' colours (pu21_refusal says why).
bool pu21_takes(const std::vector<std::string>& keys, const VideoColour& source, const VideoColour& distorted);
inline constexpr const char* pu21_refusal =
    "PU21 requires two PQ videos with matching BT.2020, P3-D65 or BT.709 primaries.";

// Whether the kernels read pictures of this size as decoded. Others go through FFmpeg.
bool native_structural_size(const Size& size);
// Whether they read this video as decoded: 4:2:0 of up to 10 bits, compared at its own size.
bool native_structural_video(const VideoInfo& info, const VideoColour& colour, const std::optional<CropBox>& crop,
                             const Size& size);

// Why the kernels cannot score these videos from the pictures of another metric's pass; nullopt where they can, if the
// size suits them too. `first_frame` is the first one scored. The planner asks this as well (structural_can_share), so
// that metrics that need their own pass get it at once, not after the other one has ended.
std::optional<std::string> shared_pass_refusal(const std::vector<std::string>& keys, const VideoInfo& source,
                                               const VideoInfo& distorted, long long first_frame, int step);

// A video's pictures as the kernels take them, before any is decoded. `wide`: two bytes per sample.
StructuralYuv structural_picture(const VideoColour& colour, bool wide);
// Points `picture` at decoded planes, the brightness alone where `luma_only`.
void point_at(StructuralYuv& picture, const FramePlanes& planes, bool luma_only);

}  // namespace vml
