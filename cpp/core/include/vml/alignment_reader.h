// Luma fingerprint extraction (cropped and downscaled) and file-backed pair
// alignment (align_pair). See content_alignment.h for the matching algorithm.
#pragma once

#include <cstdint>
#include <functional>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "vml/alignment.h"
#include "vml/cancel.h"
#include "vml/hardware_decoding.h"
#include "vml/video.h"

namespace vml {

// Contiguous run of downscaled 8-bit luma fingerprints starting at `first`.
struct Fingerprints {
    int width = 0;
    int height = 0;
    long long first = 0;
    std::vector<std::uint8_t> luma;  // width * height bytes per frame
    bool reached_end = false;        // true if EOF was reached before `max_frames`

    long long count() const {
        const long long size = static_cast<long long>(width) * height;
        return size > 0 ? static_cast<long long>(luma.size()) / size : 0;
    }
    long long end() const { return first + count(); }
    const std::uint8_t* frame(long long number) const {
        return luma.data() + (number - first) * static_cast<long long>(width) * height;
    }
};

// Reads up to `max_frames` fingerprints from `first` at `width`x`height`,
// stopping early when `enough()` returns true and reporting [0, 1] progress.
enum class AlignSide { reference, test };
using FingerprintReader = std::function<Fingerprints(
    AlignSide side, long long first, long long max_frames, int width, int height,
    const std::function<bool(const Fingerprints&)>& enough, const std::function<void(double)>& progress)>;

// Batched fingerprint reader for multiple frame spans (may overlap or be unordered),
// allowing unseekable streams to be decoded in a single sequential pass.
struct FrameSpan {
    long long first = 0;
    long long max_frames = 0;
    // Optional earlier frames to cache only when decoding through them anyway.
    long long lookbehind = 0;
};
using FingerprintSpansReader = std::function<std::vector<Fingerprints>(
    AlignSide side, const std::vector<FrameSpan>& spans, int width, int height,
    const std::function<bool(const Fingerprints&)>& enough, const std::function<void(double)>& progress,
    const CancelToken& cancel)>;

// Optional FFmpeg -hwaccel names selected for reference and test alignment reads (nullopt = software).
struct AlignmentDecoders {
    std::optional<std::string> reference;
    std::optional<std::string> test;
};

// Minimum pixel area (720p; strictly larger on Intel; ignored on macOS) for
// using a GPU decoder during alignment reads. Smaller resolutions decode faster
// in software, while >= 720p/1080p benefits from freeing CPU cores.
inline constexpr long long gpu_read_pixels = 1280LL * 720LL;

// Selects hardware decoders for alignment reads via pick_decode() when frame
// area meets `gpu_read_pixels` and resolution does not change mid-stream.
AlignmentDecoders alignment_decoders(const DecodingCapabilities& capabilities, GpuVendor vendor,
                                     const VideoInfo& reference, const VideoInfo& test);

// Builds a FingerprintSpansReader for two video files with optional crops.
// Tries GPU decoder -> app software decoder (SmallLuma) -> FFmpeg fallback.
// Seeks only when exact frame numbers are proven (plan_range_seek); unseekable
// spans decode in one pass from frame 0, or throw WholeReadNeeded when
// `whole_reads` is false and a seek would otherwise be worthwhile.
FingerprintSpansReader video_fingerprints(const std::string& ffmpeg, const std::string& ffprobe,
                                          const VideoInfo& reference, const VideoInfo& test,
                                          const std::optional<CropBox>& reference_crop,
                                          const std::optional<CropBox>& test_crop, bool whole_reads = true,
                                          const AlignmentDecoders& decoders = {});

// Thrown by video_fingerprints() when `whole_reads` is false and an unseekable
// span lies past the sequential-read threshold.
class WholeReadNeeded : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

// Runs content alignment (align_with) on two video files with optional crops.
// Throws WholeReadNeeded if `whole_reads` is false and a full sequential read is required.
Alignment align_pair(const std::string& ffmpeg, const std::string& ffprobe, const VideoInfo& reference,
                     const VideoInfo& test, const std::optional<CropBox>& reference_crop,
                     const std::optional<CropBox>& test_crop, const AlignmentOptions& options,
                     const CancelToken& cancel, bool whole_reads,
                     const std::function<void(const std::string&)>& say = {},
                     const std::function<void(double)>& progress = {}, long long center = 0,
                     const AlignmentDecoders& decoders = {});

}  // namespace vml
