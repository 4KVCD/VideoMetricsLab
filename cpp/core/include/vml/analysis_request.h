// What a comparison asks for, as the saved scores know it: the recipe that prepares the two videos' pictures, and each
// metric's request with the identity a saved score is filed under.
#pragma once

#include <nlohmann/json.hpp>

#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <vector>

#include "vml/cvvdp.h"
#include "vml/device.h"
#include "vml/options.h"
#include "vml/video.h"

namespace vml {

// The settings that prepare the pictures every metric compares.
struct ComparisonRecipe {
    CropMode crop_mode = CropMode::automatic;
    std::string scale_algorithm = std::string(default_scaler);
    ScaleDirection scale_direction = ScaleDirection::source_to_distorted;
    long long range_start = 0;  // VmafOptions' range, in whole seconds, frames or milliseconds
    long long range_end = 0;
    std::optional<ResampleTarget> resample_test;
    // The two videos' film grain as they are scored: {"source": ..,
    // "distorted": ..}, each film_grain_identity's text or null; null where
    // neither has one (film_grain_scoring.h).
    nlohmann::json film_grain = nullptr;
    // Whether a video is coded at another size than its header says
    // (VideoInfo::coded_at_another_size), whose scores before 2.4 read it at
    // the wrong size on some routes.
    bool coded_at_another_size = false;
    // Whether a video is monochrome H.264 (VideoInfo::monochrome_h264), whose
    // scores before 2.5 NVIDIA's decoder gave from unset chroma.
    bool monochrome_h264 = false;
    // The two videos' profiles as read now (VideoInfo::profile), not in
    // identity(): a comparison saved before 2.3 has none, and without them
    // its H.264 scores count as maybe lossless 4:4:4 (decoding_marks).
    std::string source_profile;
    std::string distorted_profile;
    // The test video's frame rate as it is read (VideoInfo::fps). In
    // identity() only for a raw stream (test_raw), whose rate is the one it
    // was given: read at another, its scores (CVVDP's, a range in seconds)
    // are others. The saved scores also compare it with the rate a remux of
    // the same stream was saved at (metric_cache.h's recipe_directory).
    double test_rate = 0;
    bool test_raw = false;
    // What range_start and range_end count; seconds for the whole videos. In
    // identity() only where not seconds.
    RangeUnit range_unit = RangeUnit::seconds;
    // The crops entered by hand (CropMode::manual only; VmafOptions').
    CropEdges manual_source_crop;
    CropEdges manual_test_crop;
    // Each video's lead (VmafOptions::pair_leads): other frames are paired.
    // In identity() only where above 0, so that every other comparison keeps
    // the identity it had.
    Leads leads{};

    ComparedRange compared_range() const { return {range_start, range_end, range_unit}; }

    // The settings that decide what the comparison is (identity_dict). The
    // scaling algorithm is one, as whether a comparison scales can depend on
    // black bars found only when it runs; a resolution test has its own. It
    // is in it only where it is not the default, so that every other
    // comparison keeps the identity it had. The manual crops are null but for
    // CropMode::manual, for the same reason. The film grain is in it only where it is not
    // null, and coded_at_another_size and monochrome_h264 only where true, for
    // the same reason.
    // Which decoder made a video's pictures is not in it: a VVC video's scores
    // are the same ones whether VVdeC or FFmpeg decoded it.
    nlohmann::json identity() const;
};

// Which source frames a frame metric's scores stand for: "full" (every
// frame) or "sampled" (every step-th).
struct FrameCoverage {
    std::string mode;
    int step = 1;
};

// The frames `key`'s scores stand for in a run of `metric_keys` that scores every `n_subsample`-th frame: libvmaf's
// metrics and SSIMULACRA2 and Butteraugli follow the subsampling; CVVDP, and XPSNR without a libvmaf metric beside it,
// score every frame.
FrameCoverage frame_coverage(const std::string& key, const std::vector<std::string>& metric_keys, int n_subsample);

// One metric's request: what its scores mean, and so which saved scores can
// stand for them.
struct MetricRequestSpec {
    std::string key;
    std::string backend_id;  // "ffmpeg", or "perceptual" for Vship's metrics
    nlohmann::json parameters = nlohmann::json::object();
    std::optional<FrameCoverage> coverage;
    std::string implementation_compatibility_id;

    // The identity a saved score is filed under (identity_dict).
    nlohmann::json identity() const;
};

// Where SSIMULACRA2 and Butteraugli are calculated unless a run asks for
// the CPU (the command line's --cpu): the GPU where one can, and
// on the CPU without one. Their GPU and CPU scores differ (each converts
// the videos to RGB its own way), so a CPU score of theirs counts
// only where the GPU cannot calculate it (made_as_chosen in metric_cache.h).
inline const PerceptualBackends automatic_perceptual_backends{{"butteraugli", Device::gpu},
                                                              {"ssimulacra2", Device::gpu}};

// A comparison's request: its recipe, each metric's request in the order
// asked, and where SSIMULACRA2 and Butteraugli are calculated (the GPU or
// the CPU), which decides which saved scores of theirs count.
struct AnalysisRequest {
    ComparisonRecipe recipe;
    std::vector<MetricRequestSpec> metrics;
    PerceptualBackends perceptual_backends;

    const MetricRequestSpec* metric(const std::string& key) const;
};

// The request for the metrics `metric_keys` of a comparison of `distorted`
// with `source` made with `options` (analysis_request_from_vmaf_options),
// with CVVDP modelling `cvvdp`'s display. Its Vship metrics ask for the
// scores of the build that calculates here (vship_build_in_use), which can
// depend on Vship-fast's finished probe. Throws std::invalid_argument for a
// metric with no way to calculate it.
AnalysisRequest analysis_request(const VmafOptions& options, const std::vector<std::string>& metric_keys,
                                 const PerceptualBackends& perceptual_backends, const CvvdpSettings& cvvdp,
                                 const VideoInfo& source, const VideoInfo& distorted);

// The request of every saved score a row of the window can show for its comparison, its metric ticked or not: FFmpeg's
// metrics as a run of all of them saves them, XPSNR as a run of XPSNR alone saves it (every frame, even when libvmaf's
// are subsampled), SSIMULACRA2 and Butteraugli at the row's frame coverage, and CVVDP for its display. Only for finding
// scores: a run still calculates the ticked metrics, and Recalculate clears those.
std::vector<MetricRequestSpec> displayable_metric_specs(const VmafOptions& options, const CvvdpSettings& cvvdp);

// The full path file_identity names a file by: absolute, with the links of
// the part of it that exists resolved (as Python's Path.resolve() gives it).
std::filesystem::path identity_path(const std::filesystem::path& path);

// A file's identity in the saved scores: its full path (identity_path), its
// size and its modification time in nanoseconds, "path:size:mtime"; -1 for
// both when it cannot be read.
std::string file_identity(const std::filesystem::path& path);

// What a file_identity text names: the file, its size and its modification
// time; nothing for one that could not be read (or no such text).
struct IdentityParts {
    std::filesystem::path file;
    std::uintmax_t size = 0;
    long long modified_ns = 0;
};
std::optional<IdentityParts> identity_parts(const std::string& identity);

// Whether two file_identity texts name files of the same size and the same
// modification time, or times 2 s apart at most where one of them is a
// whole hundredth of a second: a file moved, renamed, or copied by a tool
// that keeps its time, kept only to the grain of the disk it is on now (FAT
// and zip archives keep 2 s, exFAT 10 ms, HFS+ 1 s). A file written since
// has a time later by far more, unless the tool that wrote it set the old
// one back, and a time to the 100 ns (NTFS) or 1 ns (APFS) is not taken
// for another. FAT's times are local: shown an hour off after a change to
// or from summer time, they are not the same. False where either could not
// be read.
bool same_size_and_time(const std::string& a, const std::string& b);

}  // namespace vml
