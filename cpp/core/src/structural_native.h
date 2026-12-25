// Shared by the two passes that score 3-SSIM and the HDR metrics from the decoders' own 4:2:0 pictures:
// their own pass (direct_builtin.cpp) and the one beside VMAF (structural_beside.cpp). Private to vml_core.
#pragma once

#include <optional>
#include <string>
#include <vector>

#include "vml/colour.h"
#include "vml/geometry.h"
#include "vml/pair_scorer.h"
#include "vml/structural.h"

namespace vml {

// What the kernels need to know: which metrics `keys` asks for, and both videos' colours.
StructuralOptions structural_options(const std::vector<std::string>& keys, const VideoColour& source,
                                     const VideoColour& distorted);

// A frame's scores in the order of `keys`.
std::vector<double> structural_values(const std::vector<std::string>& keys, const StructuralScores& scores);

// False where `keys` holds an HDR metric and PU21 does not take the videos' colours (pu21_refusal says why).
bool pu21_takes(const std::vector<std::string>& keys, const VideoColour& source, const VideoColour& distorted);
inline constexpr const char* pu21_refusal =
    "PU21 requires two PQ videos with matching BT.2020, P3-D65 or BT.709 primaries.";

// Whether the kernels read pictures of this size as decoded. Others go through FFmpeg.
bool native_structural_size(const Size& size);
// Whether they read this video as decoded: 4:2:0 of up to 10 bits, compared at its own size.
bool native_structural_video(const VideoInfo& info, const VideoColour& colour, const std::optional<CropBox>& crop,
                             const Size& size);

// A video's pictures as the kernels take them, before any is decoded. `wide`: two bytes per sample.
StructuralYuv structural_picture(const VideoColour& colour, bool wide);
// Points `picture` at decoded planes, the brightness alone where `luma_only`.
void point_at(StructuralYuv& picture, const FramePlanes& planes, bool luma_only);

}  // namespace vml
