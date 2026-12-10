// FFmpeg's commands and filter graphs for a run, and for a resolution test, whose test
// video is made in them.
#pragma once

#include <filesystem>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "vml/hardware_decoding.h"
#include "vml/options.h"
#include "vml/video.h"

namespace vml {

// The filter graph of a comparison: each video downloaded from its GPU
// decoder if need be, cropped, converted and scaled to the compared size,
// its frames numbered, then libvmaf and xpsnr. With XPSNR beside libvmaf's
// metrics there are two graphs, one per line, each run on a thread of its
// own. `model` is the model= value (by its bare file name for a file);
// `cores` decides libvmaf's threads for "Auto".
std::string build_filtergraph(const VideoInfo& source, const VideoInfo& distorted, const VmafOptions& options,
                              const std::optional<CropBox>& source_crop, const std::optional<CropBox>& distorted_crop,
                              const HardwareDecoding& decoding, const std::string& log_name, const std::string& model,
                              const std::optional<std::string>& xpsnr_log_name, unsigned cores);

// FFmpeg's options before each video's -i (VideoInfo::decode_options): a
// raw stream's frame rate, its film grain left out. Or, for a video whose
// pictures the app feeds (grain_feed.h), its whole input in the file's place:
// rawvideo's options, "-i" and the pipe's path (PictureFeed::input_arguments).
struct InputOptions {
    std::vector<std::string> distorted;
    std::vector<std::string> source;
    std::optional<std::vector<std::string>> distorted_fed;
    std::optional<std::vector<std::string>> source_fed;
};

// FFmpeg's command for a filter graph, the test video first.
std::vector<std::string> build_ffmpeg_command(const std::string& ffmpeg, const std::filesystem::path& distorted,
                                              const std::filesystem::path& source, const std::string& filtergraph,
                                              const HardwareDecoding& decoding, const InputOptions& inputs = {});

// The filter graph of a resolution test (VmafOptions::resample_test), which
// has a single input: the source is decoded once and split into an
// untouched reference and a test video, which is scaled down to the target
// width (keeping the source's shape) and back up to the source's own size.
// `hwaccel` is the source's decoder.
std::string build_resample_filtergraph(const VideoInfo& source, const VmafOptions& options,
                                       const std::optional<CropBox>& source_crop,
                                       const std::optional<std::string>& hwaccel, const std::string& log_name,
                                       const std::string& model, const std::optional<std::string>& xpsnr_log_name,
                                       unsigned cores);

// FFmpeg's command for a resolution test's filter graph; `source_options`
// go before the source's -i, or `source_fed` is its whole input (as
// InputOptions' fed inputs).
std::vector<std::string> build_resample_command(const std::string& ffmpeg, const std::filesystem::path& source,
                                                const std::string& filtergraph,
                                                const std::optional<std::string>& hwaccel,
                                                const std::vector<std::string>& source_options = {},
                                                const std::optional<std::vector<std::string>>& source_fed = {});

// For VMAF on the GPU, the filter graph of each video's own FFmpeg (the test
// video's, then the source's): its chain as build_filtergraph's, giving its
// frames as [vmaf_dist] or [vmaf_ref], which the app pairs itself.
std::pair<std::string, std::string> build_stream_graphs(const VideoInfo& source, const VideoInfo& distorted,
                                                        const VmafOptions& options,
                                                        const std::optional<CropBox>& source_crop,
                                                        const std::optional<CropBox>& distorted_crop,
                                                        const HardwareDecoding& decoding);

// The two FFmpeg commands of VMAF on the GPU, the test video's first: each
// decodes its video, runs its graph (build_stream_graphs) and writes it to
// its outputs (GpuAttempt::output_args).
std::vector<std::vector<std::string>> build_stream_commands(
    const std::string& ffmpeg, const std::filesystem::path& distorted, const std::filesystem::path& source,
    const std::pair<std::string, std::string>& graphs, const HardwareDecoding& decoding,
    const std::pair<std::vector<std::string>, std::vector<std::string>>& outputs, const InputOptions& inputs = {});

// A made-up path that stands for a resolution test's test video, which has
// no file of its own (the Python app's synthetic_resample_distorted_path):
// the target and its scaling algorithm (but the default one) are in the
// name, so that two tests of one source are not taken for the same
// comparison.
std::filesystem::path synthetic_resample_distorted_path(const std::filesystem::path& source,
                                                        const ResampleTarget& target);

// Why a resolution test calculates no HDR VMAF: its test video is made in
// FFmpeg's filters, which HDR VMAF's conversion is not part of.
inline constexpr const char* hdr_vmaf_in_resolution_tests = "HDR VMAF is not calculated in resolution tests";

}  // namespace vml
