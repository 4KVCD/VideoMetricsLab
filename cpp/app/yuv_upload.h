// CPU YUV plane packing and swscale conversion helpers for uploading
// software-decoded AVFrames into NV12/P010 presentation textures.
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>

#include "ffmpeg_api.h"

namespace vml::app {

// Custom deleter for owning AVFrame pointers.
struct FrameFree {
    void operator()(AVFrame* frame) const { av_frame_free(&frame); }
};
using OwnedFrame = std::unique_ptr<AVFrame, FrameFree>;

// Duplicate the last luma column/row into the even padding of an NV12/P010
// upload texture when a software-decoded picture has odd dimensions, avoiding
// uninitialized edge pixels during bilinear filtering.
void fill_odd_edges(std::uint8_t* luma, std::size_t pitch, int width, int height, std::size_t sample);

// Copy `rows` scanlines of `bytes` width between pitched buffers.
void copy_rows(std::uint8_t* target, std::size_t target_pitch, const std::uint8_t* source, std::ptrdiff_t source_pitch,
               std::size_t bytes, int rows);

// Copy a 4:2:0 AVFrame (planar or semi-planar) into NV12 or P010 destination planes.
bool copy_planes(const AVFrame* frame, std::uint8_t* luma, std::uint8_t* chroma, std::size_t pitch,
                 std::size_t chroma_pitch);

// Copy frame planes into NV12/P010 layout and pad odd luma edges.
bool write_planes(const AVFrame* frame, std::uint8_t* luma, std::uint8_t* chroma, std::size_t pitch,
                  std::size_t chroma_pitch);

// Returns true if `format` can be uploaded directly into NV12/P010 without swscale.
bool is_420(AVPixelFormat format);

// Convert a non-4:2:0 AVFrame to P010 (`ten_bit`) or NV12 using a cached SwsContext.
OwnedFrame converted_to_420(SwsContext*& converter, const AVFrame* frame, bool ten_bit);

}  // namespace vml::app
