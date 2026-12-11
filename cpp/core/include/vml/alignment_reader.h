// The fingerprints an alignment compares (each frame's luma, cropped and scaled
// down: content_alignment.h), how they are read, and the alignment of two files
// (align_pair).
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

// Fingerprints of a run of a video's frames, from frame `first`.
struct Fingerprints {
    int width = 0;
    int height = 0;
    long long first = 0;
    std::vector<std::uint8_t> luma;  // width x height bytes a frame
    bool reached_end = false;        // the video ended before the frames asked for

    long long count() const {
        const long long size = static_cast<long long>(width) * height;
        return size > 0 ? static_cast<long long>(luma.size()) / size : 0;
    }
    long long end() const { return first + count(); }
    const std::uint8_t* frame(long long number) const {
        return luma.data() + (number - first) * static_cast<long long>(width) * height;
    }
};

// Reads the fingerprints of `max_frames` frames of a video from `first`
// (at `width` x `height`), stopping early once `enough` says so, and telling
// `progress` the share of the read done (0 to 1) as it goes.
enum class AlignSide { reference, test };
using FingerprintReader = std::function<Fingerprints(
    AlignSide side, long long first, long long max_frames, int width, int height,
    const std::function<bool(const Fingerprints&)>& enough, const std::function<void(double)>& progress)>;

// Several runs of frames of one video at once, [first, first + max_frames)
// each (in any order; they may overlap), each read as FingerprintReader reads
// one: a video read from its start for want of a seek is then decoded once
// for all of them. `enough` is of a single run only.
struct FrameSpan {
    long long first = 0;
    long long max_frames = 0;
};
using FingerprintSpansReader = std::function<std::vector<Fingerprints>(
    AlignSide side, const std::vector<FrameSpan>& spans, int width, int height,
    const std::function<bool(const Fingerprints&)>& enough, const std::function<void(double)>& progress,
    const CancelToken& cancel)>;

// The GPU decoder each video's alignment reads may use, by FFmpeg's -hwaccel of
// it (decoder_here names the app's); none: software.
struct AlignmentDecoders {
    std::optional<std::string> reference;
    std::optional<std::string> test;
};

// The decoders alignment_decoders gives only to videos larger than this
// (1280x720 in pixels; a Mac's VideoToolbox: larger than
// videotoolbox_read_pixels). Whole reads by FFmpeg, lone, 8 P-cores of a 285K,
// software against an RTX 5090 (cuda) and the 285K's Intel GPU (d3d11va): 480p 0.19 s
// against 0.39 and 0.45 s; 720p 0.50 against 0.52 and 0.62 s; 1080p 1.01
// against 0.71 and 0.88 s. Below 1080p the GPU decoder's start-up costs more
// than it saves.
inline constexpr long long gpu_read_pixels = 1280LL * 720LL;

// A pair's two videos share one GPU decoder (a typical PC has one). Where
// either is no larger than this (1920x1080), only one of them is read on it
// (alignment_decoders). A 1080p pair's whole reads, both side by side: on an
// RTX 3070 with an i7-10700, software 1.54 s, both on the GPU 1.70 s (10 %
// slower), one on it 1.45 s (6 % faster); on a 285K's Intel GPU, software
// 1.89 s, both on it 1.71 s, the reference (H.264 at 19 Mb/s) on it 1.39 s.
// A 4K HEVC pair, both on the 3070's decoder: 25 % faster than software.
inline constexpr long long shared_decoder_pixels = 1920LL * 1080LL;

// The size a video must exceed for a Mac's VideoToolbox to read it
// (1920x1080 in pixels): on an M1 Pro, a 1080p 8-bit pair (H.264 and HEVC)
// was slower with it (1.79 s against 1.09 s): VideoToolbox decodes 8-bit
// 1080p at 145-290 pictures a second there, the CPU's cores at 350-565.
inline constexpr long long videotoolbox_read_pixels = 1920LL * 1080LL;

// The decoders of a pair's alignment reads: pick_decode's for each video
// (every rule of exact decoding applies; on a Mac, a video deeper than 8 bits
// only: MacGpuDecoding::deep), where the video is large enough
// (gpu_read_pixels, videotoolbox_read_pixels); Intel's videos in software, as
// long as its decoder is slow to close (RB81). Where both get one and either
// is no larger than shared_decoder_pixels, only the video costlier to decode
// in software keeps it: the one with more pixels, then the higher bitrate,
// then the reference. A video whose size changes is decoded in software
// (plan_hardware_decoding).
AlignmentDecoders alignment_decoders(const DecodingCapabilities& capabilities, GpuVendor vendor,
                                     const VideoInfo& reference, const VideoInfo& test);

// A FingerprintSpansReader of two files, each video cropped by its crop (none:
// the whole frame) and decoded by the first of these that can: its GPU's
// decoder in `decoders`, the app's software decoder (both hand the pictures
// over small: grain_feed.h's SmallLuma), `ffmpeg`, where FFmpeg decodes its
// codec (app_decoders.h). One that does not start is left
// for the next, one that fails as it decodes for FFmpeg, and the read made
// again: the prints are of one kind, whoever decodes.
//
// A run read from partway in seeks only where the file proves its pictures'
// numbers (plan_range_seek; ffmpeg_range_seek for FFmpeg); the runs it cannot
// seek to are decoded in one pass from the start, the frames between them
// dropped by number. A read FFmpeg ends with an error is not taken as the
// video's end. Throws std::runtime_error where nothing decodes the video,
// Cancelled (each read by the token it is given: align_with stops one chain's
// reads when the other fails).
//
// With `whole_reads` false (Settings' "Align by reading whole videos where
// needed" off), a run it cannot seek to, and that starts where a seek would
// pay (seek_is_worthwhile: past a video's first half minute), is not decoded:
// WholeReadNeeded is thrown before anything of that video is read for it.
FingerprintSpansReader video_fingerprints(const std::string& ffmpeg, const std::string& ffprobe,
                                          const VideoInfo& reference, const VideoInfo& test,
                                          const std::optional<CropBox>& reference_crop,
                                          const std::optional<CropBox>& test_crop, bool whole_reads = true,
                                          const AlignmentDecoders& decoders = {});

// A pair that lining up would read from a video's start to a part well into
// it, with such reads turned off (video_fingerprints' whole_reads). Its
// text names the video that can't be read from the middle.
class WholeReadNeeded : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

// align_with of two files (lengths_alone_differ is the caller's). The confirming
// PSNR is at the test's cropped shape. `whole_reads` as video_fingerprints':
// false throws WholeReadNeeded where a video would be decoded from its start.
// `decoders` as video_fingerprints'.
Alignment align_pair(const std::string& ffmpeg, const std::string& ffprobe, const VideoInfo& reference,
                     const VideoInfo& test, const std::optional<CropBox>& reference_crop,
                     const std::optional<CropBox>& test_crop, const AlignmentOptions& options,
                     const CancelToken& cancel, bool whole_reads,
                     const std::function<void(const std::string&)>& say = {},
                     const std::function<void(double)>& progress = {}, long long center = 0,
                     const AlignmentDecoders& decoders = {});

}  // namespace vml
