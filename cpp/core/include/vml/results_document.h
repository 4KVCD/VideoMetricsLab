// Shared results JSON document builder (docs/RESULTS_JSON.md) used by both
// CLI `--json` and GUI Export Results so both emit identical key structure.
#pragma once

#include <nlohmann/json.hpp>

#include <filesystem>
#include <map>
#include <optional>
#include <string>
#include <vector>

#include "vml/bitrate_stats.h"
#include "vml/results.h"
#include "vml/run_record.h"
#include "vml/video.h"

namespace vml {

// Map of metric key -> metric_summary() JSON object.
using MetricSummaries = std::map<std::string, nlohmann::ordered_json>;

// Classifies a video's outcome: "ok", "cancelled", "partial", or "failed".
std::string results_status(bool complete, bool any_scored, bool failed, bool cancelled);

// Per-metric failure entry (`code` is empty when not tracked by GUI).
struct ResultsFailure {
    std::string metric;
    std::string why;
    std::string code;
};

// Single CVVDP display entry in `"cvvdp_displays"`.
struct ResultsDisplay {
    std::string name;  // preset name, or "" for custom display
    const ComparisonResult* result = nullptr;
    std::optional<bool> from_saved_scores{};  // nullopt if unknown
    // True for additional displays run separately (uses `facts` for timings).
    bool own_run = false;
    const RunFacts* facts = nullptr;
    // Optional CLI output files and notes for separate display runs.
    std::optional<std::filesystem::path> csv{};
    std::optional<std::filesystem::path> frames_json{};
    std::optional<std::filesystem::path> run_file{};
    std::vector<std::string> notes{};
    std::vector<std::string> note_codes{};
    std::string error{};  // failure reason if unscored
    std::string error_code{};
};

// Borrowed inputs for one test video entry in the `"videos"` array.
struct ResultsEntry {
    std::filesystem::path path;
    std::filesystem::path reference;
    std::string label;
    std::string status;               // results_status()
    const VideoInfo* info = nullptr;  // probed test video metadata, if available
    // Whole-stream bitrate statistics written as `"bitrate"` (nullopt if unread).
    std::optional<BitrateStats> bitrate{};
    std::string error{};              // whole-video failure reason
    std::string error_code{};
    std::vector<std::string> notes{};  // paired 1:1 with `note_codes`
    std::vector<std::string> note_codes{};
    // Optional files exported by CLI for this video.
    std::optional<std::filesystem::path> csv{};
    std::optional<std::filesystem::path> frames_json{};
    std::optional<std::filesystem::path> run_file{};
    std::vector<std::filesystem::path> segment_files{};
    nlohmann::ordered_json stills = nullptr;     // `--stills` metadata
    nlohmann::ordered_json alignment = nullptr;  // `--align on` result
    std::vector<ResultsFailure> failures{};      // in failure order
    const ComparisonResult* result = nullptr;
    std::optional<bool> from_saved_scores{};     // nullopt if unknown
    // Precomputed metric summaries in registry order.
    const MetricSummaries* summaries = nullptr;
    // Original file path when this entry is a secondary variant (film-grain twin,
    // scale-direction companion, or extra CVVDP display); excluded from BD-rate.
    std::optional<std::filesystem::path> variant_of{};
    std::string cvvdp_display{};                 // active CVVDP display name, if any
    // All requested/scored CVVDP displays (omitted from JSON when empty).
    std::vector<ResultsDisplay> displays{};
    const RunFacts* facts = nullptr;             // per-video run record (add_video_record)
    nlohmann::ordered_json gate = nullptr;       // quality gate result
};

// Builds the document header ("app", "url", "version", "commit", "format", "cancelled").
nlohmann::ordered_json results_head(bool cancelled);

// Serializes a single ResultsEntry.
nlohmann::ordered_json results_entry(const ResultsEntry& entry);

// Builds the complete results document (head, optional shared reference and
// bitrate stats, videos array, and optional run/machine record).
nlohmann::ordered_json results_document(const VideoInfo* reference, const std::vector<ResultsEntry>& entries,
                                        bool cancelled, const RunRecord* record,
                                        const std::optional<BitrateStats>& reference_bitrate = std::nullopt);

}  // namespace vml
