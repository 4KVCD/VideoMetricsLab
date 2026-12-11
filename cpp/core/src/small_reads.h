// A video's pictures read small and made into an alignment's prints (alignment_reader.cpp), by the app's decoders or by
// FFmpeg. Private to vml_core.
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

// [first, end) of a run of frames; `end` to_the_end: to the video's end.
struct FrameRun {
    long long first = 0;
    long long end = to_the_end;
    long long length() const { return end == to_the_end ? to_the_end : end - first; }
};

// The size pictures are read at for prints of width x height. A fingerprint's (64x36) are read four times as large,
// each of its values the mean of 4x4: nearly the mean of its part of the picture, which the decoders' filters alone
// would blur across its neighbours'. (Ten times as large took half as long again, most of it handing over.)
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

// An 8-bit level as a print holds it: a limited range widened to the full one, as FFmpeg's grey is.
inline std::uint8_t full_range_level(double level, bool limited) {
    const double full = limited ? (level - 16.0) * 255.0 / 219.0 : level;
    return static_cast<std::uint8_t>(std::clamp(std::lround(full), 0L, 255L));
}

// The prints of `runs` of one video's frames (in order, apart), made as its pictures come, one after another.
class RunPrints {
public:
    RunPrints(std::vector<FrameRun> runs, const ReadSize& size, std::function<bool(const Fingerprints&)> enough,
              std::function<void(double)> progress);
    // How many frames are decoded for the runs, for the progress: from the video's start, or the runs' own alone.
    void decoding(bool from_the_start, long long frames);

    // Whether another picture is wanted.
    bool wants();

    // The next picture's luma, `depth` bits a sample (above 8 in the low bits of 16); `limited`: in the limited
    // range.
    void add(const std::vector<std::uint8_t>& picture, int depth, bool limited);

    // The prints, each marked where the video ended in it or before it (`ended`: read until the video's end).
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
    std::size_t at_ = 0;  // the run being filled
    bool from_the_start_ = true;
    long long decoded_ = 1;
    int since_told_ = 0;
    bool enough_said_ = false;
};

// What reads a video's frames: FFmpeg's and ffprobe's programs, the video, the crop it is compared by.
struct VideoToRead {
    std::string ffmpeg;
    std::string ffprobe;
    VideoInfo info;
    std::optional<CropBox> crop;
};

// The frames of `runs` decoded by `decoder`, one of the app's, into `prints`: from a seek to each run, proved by
// small_luma_seek, or all in one reading from the start. In one process of its own (PictureFeed), as a damaged file or
// a driver may take its process down. Throws GpuDecodeUnavailableError where the decoder could not start, SeekRefused,
// or another error where it did not decode them all.
void read_by_the_app(const VideoToRead& video, const std::string& decoder, const std::vector<FrameRun>& runs,
                     bool from_seeks, const ReadSize& size, RunPrints& prints, const CancelToken& cancel);

// The same decoded by FFmpeg, in software. Whether it read on to the video's end: a process that ends with an error
// partway has not, and what it gave stands.
bool read_by_ffmpeg(const VideoToRead& video, const std::vector<FrameRun>& runs, const std::optional<RangeSeek>& seek,
                    const ReadSize& size, RunPrints& prints, const CancelToken& cancel);

}  // namespace vml::alignment_parts
