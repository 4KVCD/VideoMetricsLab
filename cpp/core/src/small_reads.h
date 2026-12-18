// Reads downscaled luma frames for alignment fingerprinting (alignment_reader.cpp),
// via either the in-process decoders or FFmpeg. Private to vml_core.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <optional>
#include <string>
#include <vector>

#include "vml/alignment_reader.h"
#include "vml/cancel.h"
#include "vml/range_seek.h"
#include "vml/video.h"

namespace vml::alignment_parts {

inline constexpr long long to_the_end = std::numeric_limits<long long>::max();

// Half-open frame interval [first, end); end == to_the_end means through the end of the video.
struct FrameRun {
    long long first = 0;
    long long end = to_the_end;
    long long length() const { return end == to_the_end ? to_the_end : end - first; }
};

// Decode resolution for width x height fingerprints. Small fingerprints (64x36) are
// decoded at 4x resolution and 4x4 box-averaged, closely matching true area means without
// the neighbor blur of the decoders' scalers (10x took ~50% longer, mostly in transfer).
struct ReadSize {
    int width = 0;
    int height = 0;
    int box = 1;
};
inline ReadSize read_size(int width, int height) {
    constexpr int box = 4;
    constexpr int widest = 256;
    return width * box <= widest ? ReadSize{width * box, height * box, box} : ReadSize{width, height, 1};
}

// Converts an 8-bit luma level to full range [0, 255], matching FFmpeg's gray output.
inline std::uint8_t full_range_level(double level, bool limited) {
    const double full = limited ? (level - 16.0) * 255.0 / 219.0 : level;
    return static_cast<std::uint8_t>(std::clamp(std::lround(full), 0L, 255L));
}

// Accumulates fingerprints for ordered, disjoint frame runs as decoded frames arrive.
class RunPrints {
public:
    RunPrints(std::vector<FrameRun> runs, const ReadSize& size, std::function<bool(const Fingerprints&)> enough,
              std::function<void(double)> progress);
    // Sets the total frames expected to be decoded for progress reporting (from frame 0 or runs only).
    void decoding(bool from_the_start, long long frames);

    // Returns true if more frames are needed.
    bool wants();

    // Appends the next frame's luma (`depth` bits/sample, >8-bit in low bits of uint16; `limited` = TV range).
    void add(const std::vector<std::uint8_t>& picture, int depth, bool limited);

    // Returns the collected fingerprints, flagging runs cut short by EOF when `ended` is true.
    std::vector<Fingerprints> take(bool ended);
    long long count() const;
    bool stopped() const { return enough_said_; }

private:
    double box_sum(const std::vector<std::uint8_t>& picture, bool deep, int x, int y) const;

    const std::vector<FrameRun> runs_;
    const ReadSize size_;
    const std::function<bool(const Fingerprints&)> enough_;
    const std::function<void(double)> progress_;
    std::vector<Fingerprints> got_;
    std::size_t at_ = 0;  // Index of the run currently being filled.
    bool from_the_start_ = true;
    long long decoded_ = 1;
    int since_told_ = 0;
    bool enough_said_ = false;
};

// Inputs needed to read frames from a video (tool paths, metadata, and optional crop).
struct VideoToRead {
    std::string ffmpeg;
    std::string ffprobe;
    VideoInfo info;
    std::optional<CropBox> crop;
};

// Decodes `runs` using an in-process decoder (`decoder`) in a child PictureFeed process
// (isolating driver/bitstream crashes), either seeking to each run (verified by small_luma_seek)
// or sequentially from frame 0. Throws GpuDecodeUnavailableError if the decoder cannot start,
// SeekRefused if seeking fails, or another error on incomplete decode.
void read_by_the_app(const VideoToRead& video, const std::string& decoder, const std::vector<FrameRun>& runs,
                     bool from_seeks, const ReadSize& size, RunPrints& prints, const CancelToken& cancel);

// Software fallback using FFmpeg. Returns true if decoding ran to completion; if FFmpeg
// errors mid-stream, returns false and keeps the fingerprints collected so far.
bool read_by_ffmpeg(const VideoToRead& video, const std::vector<FrameRun>& runs, const std::optional<RangeSeek>& seek,
                    const ReadSize& size, RunPrints& prints, const CancelToken& cancel);

}  // namespace vml::alignment_parts
