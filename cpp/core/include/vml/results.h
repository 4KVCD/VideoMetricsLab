// Comparison result model: per-frame and sequence metric scores, provenance,
// and frame-sync diagnostics. Per-frame scores are stored as 32-bit floats to
// match on-disk `.npz` archives cleanly.
#pragma once

#include <filesystem>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

#include "vml/bitrate_stats.h"
#include "vml/device.h"
#include "vml/options.h"
#include "vml/scoring_adapter.h"
#include "vml/video.h"

namespace vml {

struct ScoreStats;

// Records how a metric score was computed; cache compatibility is governed by
// `implementation_compatibility_id`.
struct MetricProvenance {
    std::string implementation;            // e.g. "ffmpeg/libvmaf"
    std::string implementation_version;    // e.g. "ffmpeg 9.0.1"
    // "cpu", "gpu", or "unknown" (legacy run files); kept as string to distinguish unknown.
    std::string compute_backend;
    std::string implementation_compatibility_id;
    // JSON-serialized scoring parameters (e.g. model, range_frames, film_grain).
    std::map<std::string, std::string> parameters;
    // Informational app build stamp (e.g. "3.2 (0123456789ab)"); not used for cache lookup.
    std::string made_by{};
    // Informational FFmpeg build identifier (parse_build()); not used for cache lookup.
    std::string implementation_build{};
    ScoringAdapter adapter{};  // Worker IPC only. Never used for saved-score identity.
};

// Exact checks for GPU or CPU provenance ("unknown" returns false for both).
inline bool made_on_gpu(const MetricProvenance& made) { return made.compute_backend == device_text(Device::gpu); }
inline bool made_on_cpu(const MetricProvenance& made) { return made.compute_backend == device_text(Device::cpu); }

// Formats provenance for UI display (e.g. "ffmpeg/libvmaf ffmpeg 9.1 (build)").
std::string made_text(const MetricProvenance& provenance);

// Builds MetricProvenance for an FFmpeg libvmaf or xpsnr score.
MetricProvenance current_ffmpeg_provenance(const std::string& key, const std::string& version,
                                           std::map<std::string, std::string> parameters = {},
                                           const std::string& build = {});

// A whole-video score or a selected frame range. A +inf frame has zero distortion.
struct MetricSummary {
    std::optional<double> score;
    long long identical = 0;
    long long frames = 0;
};

// Per-frame metric series (frame indices, timestamps, float scores, provenance).
struct FrameMetricResult {
    std::string key;
    std::vector<int> frame;
    std::vector<double> time;
    std::vector<float> values;
    MetricProvenance provenance;
    // Loaded cache/run-file flag indicating dav1d AV1 grain synthesis (nullopt for fresh runs).
    std::optional<bool> av1_grain_dav1d = std::nullopt;
    // Unrounded double scores for keeps_exact() metrics (PSNR/SSIM planes used to compose 6:1:1).
    std::vector<double> exact = {};

    // Aggregates per-frame values using the metric's MetricAggregation rule, or std::nullopt if empty.
    std::optional<double> aggregate() const;
    MetricSummary summary(std::span<const float> samples) const;
};

// Returns a new series only when the requested sampling step removes frames.
std::optional<FrameMetricResult> sampled_subset(const FrameMetricResult& result, int step);

// Whole-video metric result (CVVDP) with optional per-second timeline.
struct SequenceMetricResult {
    std::string key;
    double score = 0.0;
    MetricProvenance provenance;
    std::vector<int> frame;
    std::vector<double> time;
    std::vector<float> values;
    // Same semantics as FrameMetricResult::av1_grain_dav1d.
    std::optional<bool> av1_grain_dav1d = std::nullopt;

    bool has_timeline() const { return !values.empty(); }
};

using MetricResult = std::variant<FrameMetricResult, SequenceMetricResult>;

// Results are immutable once installed. A snapshot copies the key order and
// shares the series, so replacing a column leaves every older view intact.
class MetricResultSet {
public:
    void add(MetricResult result);
    bool copy_from(const MetricResultSet& other, std::string_view key);
    void add_all(const MetricResultSet& other);
    // Restore unticked scores in their previous order. A failed request must not regain an old score.
    void add_missing_from(const MetricResultSet& previous, const std::vector<std::string>& requested = {});
    void remove(const std::string& key);
    // Filter in insertion order, without copying the keys or walking them again per removal.
    template <class Predicate>
    void remove_if(Predicate drop) {
        std::erase_if(keys_, [&](const std::string& key) {
            if (!drop(key)) return false;
            entries_.erase(key);
            return true;
        });
    }

    bool has(std::string_view key) const { return entries_.contains(key); }
    // Borrowed until this key is replaced or removed.
    const FrameMetricResult* frame(std::string_view key) const;
    const SequenceMetricResult* sequence(std::string_view key) const;
    const std::vector<std::string>& keys() const { return keys_; }
    bool empty() const { return keys_.empty(); }

    // Computed once per immutable series, shared by all views and snapshots.
    MetricSummary summary(std::string_view key) const;
    // All frames or seconds with the metric's default bands. Missing or empty series have no stats.
    std::shared_ptr<const ScoreStats> statistics(std::string_view key) const;

    // The first frame metric in registry order determines the displayed frame axis.
    std::span<const int> frame_axis() const;

private:
    struct Entry;
    void store(std::shared_ptr<const Entry> entry);
    const Entry* find(std::string_view key) const;

    std::vector<std::string> keys_;
    std::map<std::string, std::shared_ptr<const Entry>, std::less<>> entries_;
};

// Removes plane metrics not present in `wanted` (runs compute and save all
// planes of YUV metrics, then filter for display).
void drop_planes_not_in(MetricResultSet& scores, const std::vector<std::string>& wanted);

// Hides child planes whose parent metric (or saved_as luma metric) is present
// when Settings::show_yuv_planes is off, while keeping explicitly requested standalone planes.
void drop_planes_of_scored_metrics(MetricResultSet& scores);

// Frame-count shortfall diagnostic (frame_pairing.h) recorded when a full-length
// run scores fewer frame pairs than both videos' durations imply.
struct FramesShort {
    long long scored_pairs = 0;   // frame pairs actually scored
    long long length_frames = 0;  // frames implied by the shorter video's duration
    std::optional<long long> source_frames{};
    std::optional<long long> test_frames{};
    // Duration-implied frame counts per side (absent in legacy saved entries).
    std::optional<long long> source_length{};
    std::optional<long long> test_length{};
    // True if container counts were discarded as implausible (e.g. interlaced fields).
    bool counts_refused = false;

    bool counted() const { return source_frames.has_value() && test_frames.has_value(); }
    // True when neither counted nor refused (counting may still resolve sync).
    bool to_count() const { return !counted() && !counts_refused; }
    // True when source_length and test_length differ by more than duration rounding.
    bool different_lengths() const;
    // True when counted and scored_pairs is shorter than both videos' frame counts (damaged stream).
    bool undecoded() const;
    // True when counted, not undecoded, and frame counts are consistent with in-step pairing.
    bool in_step() const;
    bool operator==(const FramesShort&) const = default;
};

// Complete result of comparing one distorted video against a reference.
struct ComparisonResult {
    std::filesystem::path source;
    std::filesystem::path distorted;
    double fps = 0.0;
    std::string model;  // resolved VMAF v0.6.1 `model=` value
    std::optional<CropBox> source_crop;
    std::optional<CropBox> distorted_crop;
    VideoInfo source_info;
    VideoInfo distorted_info;
    ScaleDirection scale_direction = ScaleDirection::source_to_distorted;
    std::string scale_algorithm = std::string(default_scaler);
    // Non-empty for synthetic single-file resolution tests.
    std::optional<ResampleTarget> resample_target;
    long long compared_frame_count = 0;
    // Per-video leads; score frame N pairs source N with test N + leads.shift().
    Leads leads{};
    std::optional<std::string> model_choice;
    std::string model_v1;
    std::optional<std::string> model_choice_v1;
    // HDR VMAF model path and choice (empty/nullopt if not scored).
    std::string model_hdr;
    std::optional<std::string> model_choice_hdr;
    MetricResultSet metric_results;
    // Partial per-metric failure reasons (reported to user; not cached).
    std::map<std::string, std::string> metric_failures;
    // Populated if scored pairs fell short of durations (frame_pairing.h).
    std::optional<FramesShort> frames_short;
    // Bitrate (bps) of the scored test-video segment for ranged/lead BD-rates (scored_part.h).
    std::optional<long long> scored_bit_rate;
    // Optional whole-stream BitrateStats persisted in run files for offline reports.
    std::optional<BitrateStats> source_bitrate;
    std::optional<BitrateStats> distorted_bitrate;

    bool has_metric(std::string_view key) const { return metric_results.has(key); }
};

// Migrates legacy results where a bundled VMAF v1 model was saved under `"vmaf"`
// into `"vmaf_v1"`, or returns std::nullopt if not applicable.
std::optional<MetricResultSet> with_v1_in_its_column(const ComparisonResult& result);

// Returns the actual number of scored frames (largest per-frame metric count,
// falling back to compared_frame_count for sequence-only results like CVVDP).
long long scored_frame_count(const ComparisonResult& result);

}  // namespace vml
