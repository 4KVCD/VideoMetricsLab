// Colour conversion shared by native uploads and GPU presenters.
#pragma once

#include <array>
#include <string_view>

namespace vml {

enum class YuvMatrix { bt709, bt601, bt2020, smpte240m, fcc };

// Accept canonical and FFmpeg names. Untagged SD uses BT.601, HD uses BT.709.
YuvMatrix yuv_matrix(std::string_view space, int height);

// Immutable 3x4 shader rows for normalized NV12 or high-aligned P010 samples.
const std::array<float, 12>& yuv_to_rgb(YuvMatrix matrix, bool full_range, bool ten_bit);

}  // namespace vml
