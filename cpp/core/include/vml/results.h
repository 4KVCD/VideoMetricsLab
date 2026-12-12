// A comparison's result: every metric's scores, each with its provenance (what calculated it).
//
// Scores are kept as 32-bit floats, as the saved files hold them, so that a score read back is written out digit for
// digit as when it was calculated.
#pragma once

#include <filesystem>
#include <map>
#include <optional>
#include <string>
#include <vector>

#include "vml/bitrate_stats.h"
#include "vml/device.h"
#include "vml/options.h"
#include "vml/video.h"

namespace vml {

// How a metric's value was made, separate from whether a saved score can
// stand for a new one (implementation_compatibility_id says that).
struct MetricProvenance {
    std::string implementation;            // "ffmpeg/libvmaf"
    std::string implementation_version;    // "ffmpeg 9.0.1"
    // "cpu" or "gpu" (device_text); "unknown" in a run file of an old version. Kept as text: it is saved
    // and shown as it is, and an unknown value is told apart from both (made_on_gpu, made_on_cpu).
    std::string compute_backend;
    std::string implementation_compatibility_id;
    // Text, as JSON, of the parameters the value depends on ({"model": ...}).
    std::map<std::string, std::string> parameters;
    // The build of the app that calculated the score ("2.4 (0123456789ab)",
    // build_stamp): kept as it was when the score is saved again or loaded;
    // empty for a score saved before builds said. History only: no lookup
    // reads it.
    std::string made_by{};
    // The FFmpeg build that calculated a score FFmpeg made, as it names
    // itself ("9.1-full_build-www.gyan.dev", parse_build):
    // implementation_version says only "ffmpeg 9.1", which every 9.1 build
    // shares. Empty for other scores and for scores saved before builds were
    // kept. History only: no lookup reads it.
    std::string implementation_build{};
};

// Whether a score was made on the GPU, or on the CPU: its compute_backend
// is exactly "gpu", or exactly "cpu". A score made on neither ("unknown")
// is false for both, and each caller's rule says what that means for it.
inline bool made_on_gpu(const MetricProvenance& made) { return made.compute_backend == device_text(Device::gpu); }
inline bool made_on_cpu(const MetricProvenance& made) { return made.compute_backend == device_text(Device::cpu); }

// Who made a score, for the user: "ffmpeg/libvmaf ffmpeg 9.1", with
// FFmpeg's build after it where it was kept
// ("ffmpeg/libvmaf ffmpeg 9.1 (9.1-full_build-www.gyan.dev)").
std::string made_text(const MetricProvenance& provenance);

// A provenance of a metric FFmpeg calculated: its libvmaf filter, or its
// xpsnr filter for XPSNR. `version` is FFmpeg's ("9.0.1"), `build` its
// build (ToolStatus::build).
MetricProvenance current_ffmpeg_provenance(const std::string& key, const std::string& version,
                                           std::map<std::string, std::string> parameters = {},
                                           const std::string& build = {});

// A metric with a score per frame.
struct FrameMetricResult {
    std::string key;
    std::vector<int> frame;
    std::vector<double> time;
    std::vector<float> values;
    MetricProvenance provenance;
    // Whether its saved file says its pair's AV1 film grain was added as
    // dav1d adds it (score_validity.h's av1_grain_dav1d), for a score loaded
    // from the saved scores or a run file (which says nothing: false);
    // nothing for one this run made, whose pair says. Saved only there.
    std::optional<bool> av1_grain_dav1d = std::nullopt;
    // `values` as calculated, before they were rounded to 6 decimals, for a
    // plane a 6:1:1 metric can be made from later (keeps_exact,
    // libvmaf_cpu.h); empty otherwise. PSNR's and SSIM's are saved (metric_cache), so that PSNR
    // YUV and SSIM YUV take a saved Y as it was and calculate only U and V.
    std::vector<double> exact = {};

    // The one number for the whole video, by the metric's own way of
    // averaging; nothing when no frame has a score.
    std::optional<double> aggregate() const;
};

// `result` with only every `step`-th frame (0, step, 2*step...): the frames
// a subsampled request covers, as libvmaf's n_subsample scores them. Its
// scores as calculated (`exact`) are kept where it has one for each frame.
// `result` itself where `step` is 1 or less, or every frame is on the step.
FrameMetricResult sampled_every(FrameMetricResult result, int step);

// One score for the whole video (CVVDP), with a timeline where it has one.
struct SequenceMetricResult {
    std::string key;
    double score = 0.0;
    MetricProvenance provenance;
    std::vector<int> frame;
    std::vector<double> time;
    std::vector<float> values;
    // As FrameMetricResult's.
    std::optional<bool> av1_grain_dav1d = std::nullopt;

    bool has_timeline() const { return !values.empty(); }
};

// A comparison's metrics by key, in the order they were added.
class MetricResultSet {
public:
    // Adds a metric's result, or replaces the one with its key.
    void add(FrameMetricResult result);
    void add(SequenceMetricResult result);
    // Adds `other`'s result for `key`, a frame or a whole-video one, if it
    // has one.
    void copy_from(const MetricResultSet& other, const std::string& key);
    // Adds every result `other` has, in its order.
    void add_all(const MetricResultSet& other);
    // Leaves out the result for `key`, if there is one.
    void remove(const std::string& key);

    bool has(const std::string& key) const;
    const FrameMetricResult* frame(const std::string& key) const;
    const SequenceMetricResult* sequence(const std::string& key) const;
    const std::vector<std::string>& keys() const { return keys_; }
    bool empty() const { return keys_.empty(); }

private:
    std::vector<std::string> keys_;
    std::map<std::string, FrameMetricResult> frames_;
    std::map<std::string, SequenceMetricResult> sequences_;
};

// Leaves out of `scores` the planes (MetricDefinition::plane_of) not in
// `wanted`: a run calculates and saves every plane of the metrics it
// calculates (with_planes), and shows only those asked for.
void drop_planes_not_in(MetricResultSet& scores, const std::vector<std::string>& wanted);

// Leaves out of saved `scores` the planes whose metric is among them: saved
// with it (with_planes), they were not asked for; and a Y that is the
// score of a plain metric among them (saved_as: PSNR's for PSNR YUV's Y). A plane saved without its
// metric was asked for by name (-m psnr_yuv_u) and stays: dropped, the
// comparison read as failed. For saved scores shown with the planes hidden
// (Settings' show_yuv_planes off).
void drop_planes_of_scored_metrics(MetricResultSet& scores);

// The frame metrics that share one frame axis: the first one present, in the registry's order, sets the frames, and the
// others with the same frame numbers come with it.
struct FrameScores {
    std::vector<int> frame;
    std::vector<double> time;
    std::map<std::string, std::vector<float>> metrics;
};
FrameScores frame_scores_from_results(const MetricResultSet& results);

// A run of two whole videos that scored fewer frame pairs than their lengths
// hold (frame_pairing.h): one of them may have fewer frames than the other
// in the same time, and frames are paired by number, so from where they
// part every pair would be of two different pictures. With the two videos'
// frame counts once they were counted: the same, and the frames were paired
// in step after all; different, and they were not, unless the videos are of
// different lengths (in_step).
struct FramesShort {
    long long scored_pairs = 0;   // the frame pairs scored
    long long length_frames = 0;  // the frames the shorter video's length holds
    std::optional<long long> source_frames{};
    std::optional<long long> test_frames{};
    // The frames each video's length holds. Nothing in a verdict saved
    // before they were kept: those were judged as of the same length.
    std::optional<long long> source_length{};
    std::optional<long long> test_length{};
    // The videos were counted, but a count was far above what its length
    // holds (count_frames_short: an interlaced video's fields, say), so the
    // counts were set aside: kept so that a saved result is not counted
    // again at every run.
    bool counts_refused = false;

    bool counted() const { return source_frames.has_value() && test_frames.has_value(); }
    // Neither counted nor refused: counting may still tell.
    bool to_count() const { return !counted() && !counts_refused; }
    // Whether the lengths are known to differ by more than a duration's
    // rounding.
    bool different_lengths() const;
    // Counted, and fewer pairs were scored than both videos have frames
    // (more than a frame's rounding): the pairs end with the video that runs
    // out first, so a decoder gave no picture for some of the frames a file
    // holds (a damaged file), and the pairs part where it did. Never in step.
    bool undecoded() const;
    // Counted, not undecoded, and the counts leave the pairs in step. The pairs always end
    // with the video that has fewer frames, so it is not enough that they
    // match its count. Of the same length, the two must have the same
    // count: the one with fewer frames lacks some the other has. Of
    // different lengths (a test video of the first half of its reference),
    // the one with fewer frames must lack no more of its length's frames
    // than the other does: each frame it lacks can then be one the other
    // lacks too (both keep a remux's timestamp gaps). Lacking more, it
    // lacks one the other has, from where the pairs part.
    bool in_step() const;
    bool operator==(const FramesShort&) const = default;
};

// One comparison's result: the two videos, how they were compared, and
// every metric's scores.
struct ComparisonResult {
    std::filesystem::path source;
    std::filesystem::path distorted;
    double fps = 0.0;
    std::string model;  // VMAF v0.6.1's model= value
    std::optional<CropBox> source_crop;
    std::optional<CropBox> distorted_crop;
    VideoInfo source_info;
    VideoInfo distorted_info;
    ScaleDirection scale_direction = ScaleDirection::source_to_distorted;
    std::string scale_algorithm = std::string(default_scaler);
    // A resolution test's target; its test video is made from the source.
    std::optional<ResampleTarget> resample_target;
    long long compared_frame_count = 0;
    // Each video's lead (VmafOptions::pair_leads): the scores' frame N is the
    // source's, compared with the test video's N + leads.shift().
    Leads leads{};
    std::optional<std::string> model_choice;
    std::string model_v1;
    std::optional<std::string> model_choice_v1;
    // HDR VMAF's model file and choice; empty and unset unless it was scored.
    std::string model_hdr;
    std::optional<std::string> model_choice_hdr;
    MetricResultSet metric_results;
    // Metrics asked for that the run could not score, with why, while the
    // others stand (reported as failed; never saved).
    std::map<std::string, std::string> metric_failures;
    // Set when the run scored fewer pairs than the videos' lengths hold and
    // they were not counted, or counted and found to differ (frame_pairing.h).
    std::optional<FramesShort> frames_short;
    // Scores of a part of the test video (a range, or a lead: scored_test_frames
    // in scored_part.h): the bits per second of that part's video packets,
    // which BD-rate rates them by (rate_of_scores). Nothing where the scores are
    // of the whole video, or the part's packets were not read.
    std::optional<long long> scored_bit_rate;
    // The bitrate statistics of the reference's and the test video's whole
    // streams (bitrate_stats.h) where they were read for a report: kept in a
    // saved run, so that a report of it has them without the videos. Nothing
    // where they were not read.
    std::optional<BitrateStats> source_bitrate;
    std::optional<BitrateStats> distorted_bitrate;

    bool has_metric(const std::string& key) const { return metric_results.has(key); }
};

// The metrics of a result saved while VMAF v1 was a model of the one VMAF
// column (its model choice is a bundled v1 model): its "vmaf" scores as
// "vmaf_v1", the rest as they are. Nothing for any other result.
std::optional<MetricResultSet> with_v1_in_its_column(const ComparisonResult& result);

// The frames a result's scores are of, as "frames compared" says: the most any per-frame metric scored (a subsampled
// run's every n-th frame), not the span compared_frame_count is, which runs to the step after its last. That span
// where no metric has frame scores (CVVDP alone).
long long scored_frame_count(const ComparisonResult& result);

}  // namespace vml
