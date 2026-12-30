// CPU YUV plane packing and swscale conversion helpers for uploading
// software-decoded AVFrames into NV12/P010 presentation textures.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string_view>

#include "ffmpeg_handles.h"

namespace vml::app {

// Duplicate the last luma column/row into the even padding of an NV12/P010
// upload texture when a software-decoded picture has odd dimensions, avoiding
// uninitialized edge pixels during bilinear filtering.
void fill_odd_edges(std::uint8_t* luma, std::size_t pitch, int width, int height, std::size_t sample);

// Copy frame planes into NV12/P010 layout and pad odd luma edges.
bool write_planes(const AVFrame* frame, std::uint8_t* luma, std::uint8_t* chroma, std::size_t pitch,
                  std::size_t chroma_pitch);

// Returns true if `format` can be uploaded directly into NV12/P010 without swscale.
bool is_420(AVPixelFormat format);

// The pixel conversion and the presenter's inverse transform must agree.
struct UploadColour {
    std::string_view matrix;
    bool full_range;
};
UploadColour upload_colour(const AVFrame& source);
OwnedFrame converted_to_420(OwnedScaler& converter, const AVFrame& source, bool ten_bit, UploadColour colour);

}  // namespace vml::app
