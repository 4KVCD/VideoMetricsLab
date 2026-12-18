// Saved Results audit reports (GUI "Reports..." and CLI `saved audit`), built
// in a single pass reading each score file once:
// - Health Report: file status (present, modified, missing), format version and
//   outdated scores, duplicate pairs, build/engine/model/device provenance,
//   partial-range flags, and estimated rescore time.
// - Report Card: selected score and worst 1% per metric, weak-segment counts,
//   scoring timestamp, missing wanted metrics, and estimated time to fill gaps.
// Time estimates use this PC's recorded speeds (speed_history.h); metrics with
// no history are reported as "unknown".
#pragma once

#include <chrono>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <optional>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "vml/device.h"
#include "vml/saved_results.h"
#include "vml/speed_history.h"
#include "vml/weak_frames.h"

namespace vml {

// Format identifier for `saved audit --json` and exported JSON reports.
inline constexpr const char* saved_audit_format = "saved-audit-1";

// Estimated scoring time: known seconds for previously timed metrics plus the
// list of metrics without speed history (or frame count).
struct AuditEstimate {
    std::optional<double> seconds;    // total seconds for timed metrics; nullopt if none
    std::vector<std::string> unknown;  // metrics with no recorded speed or unknown frame count
    bool nothing() const { return !seconds && unknown.empty(); }
};

// State of a comparison's source or test file on disk: unchanged, modified/replaced, or missing.
enum class AuditFile { here, stale, gone };

struct HealthRow {
    std::string id;  // comparison folder name
    std::filesystem::path folder;
    std::string label;
    std::filesystem::path test;
    std::filesystem::path reference;
    std::chrono::system_clock::time_point saved;
    std::uintmax_t bytes = 0;
    int format_version = 0;                 // from context.json
    std::vector<std::string> older_format;  // metrics with older-format or unreadable score files
    std::vector<std::string> outdated;      // metrics the Videos tab would recompute
    AuditFile reference_file = AuditFile::here;
    AuditFile test_file = AuditFile::here;
    std::vector<std::string> duplicates;  // IDs of other saved comparisons for the same two files
    std::vector<std::string> builds;      // app builds that saved the comparison and scores
    std::vector<std::string> implementations;  // e.g. "ffmpeg/libvmaf ffmpeg 9.0.1"
    std::vector<std::string> models;           // VMAF models used
    std::vector<std::string> devices;          // "gpu", "cpu"
    long long compared_frames = 0;
    long long reference_frames = 0;  // 0 if unknown
    std::string partial;             // reason for partial scoring ("a range", "frames"); empty if full
    AuditEstimate rescore;           // estimated time to rescore older_format + outdated

    bool stale() const { return reference_file == AuditFile::stale || test_file == AuditFile::stale; }
    bool lost() const { return reference_file == AuditFile::gone && test_file == AuditFile::gone; }
};

struct CardScore {
    std::string key;
    std::optional<double> score;
    std::optional<double> worst_1_percent;  // when per-frame scores exist
};

struct CardRow {
    std::string id;
    std::filesystem::path folder;
    std::string label;
    std::filesystem::path test;
    std::filesystem::path reference;
    std::vector<CardScore> scores;  // in app metric order
    std::optional<std::chrono::system_clock::time_point> scored;  // newest selected score timestamp
    // Weak segment count and total weak frames under `segments`; nullopt if none
    // of the rules' metrics were scored.
    std::optional<long long> weak_segments;
    long long weak_frames = 0;
    std::string weak_rules;  // applied conditions (e.g. "vmaf<85")
    std::string range;       // scored range (e.g. "0-30 s"); empty for full video
    std::vector<std::string> missing;  // wanted metrics lacking a usable score
    AuditEstimate fill;                // estimated time to compute `missing`
    // Inputs cached for audit_gaps(): metrics with a usable score (neither older-format
    // nor outdated), plus reference pixel count and frame count (0 if unknown).
    std::vector<std::string> keys;
    long long pixels = 0;
    long long reference_frames = 0;
};

struct SavedAudit {
    std::vector<HealthRow> health;  // in input list order
    std::vector<CardRow> card;
    bool stopped = false;  // true if cancelled early (contains partial results)
};

struct AuditOptions {
    std::vector<std::string> wanted;  // target metrics for Report Card gap analysis
    SavedScoreRule rule;              // rule selecting which saved score to show per metric
    VideosWouldUse* would_use = nullptr;  // for "videos" rule; null falls back to "newest"
    // Weak-segment rules; falls back to starting_condition_for() when none match scored metrics.
    SegmentRules segments;
    const SpeedHistory* speeds = nullptr;  // null marks all time estimates unknown
    // Current machine facts (this_machine()); only matching CPU/GPU speeds are used.
    MachineFacts machine;
    std::function<Device(const std::string&)> device_of;  // expected device per metric
};

// Audits `list` (from list_saved_comparisons()) in read-only mode.
// `stopped` is polled before each comparison to allow early cancellation;
// `progress` receives (done, total).
SavedAudit audit_saved(const std::vector<SavedComparison>& list, const AuditOptions& options,
                       const std::function<bool()>& stopped = {},
                       const std::function<void(int, int)>& progress = {});

// Recomputes Report Card gaps (`missing` and `fill`) from `options.wanted`,
// speeds, and devices without re-reading disk (e.g. when wanted metrics change).
void audit_gaps(SavedAudit& audit, const AuditOptions& options);

// Summary counts across all rows of a SavedAudit.
struct AuditCounts {
    int comparisons = 0;
    int older_format = 0;  // comparisons with at least one older-format score
    int outdated = 0;      // comparisons with at least one outdated score
    int stale = 0;
    int lost = 0;
    int duplicates = 0;  // comparisons that share a file pair with another (each counted)
    int partial = 0;
    int with_gaps = 0;  // comparisons missing at least one wanted metric
};
AuditCounts audit_counts(const SavedAudit& audit);

enum class AuditReport { health, card, both };

// Serializes the requested report(s) as JSON (docs/schemas/saved-audit.schema.json).
nlohmann::ordered_json saved_audit_json(const SavedAudit& audit, AuditReport report);
// Serializes as UTF-8 BOM CSV with CRLF line endings; `both` emits Health then
// a blank line then Card, each with a section title.
std::string saved_audit_csv(const SavedAudit& audit, AuditReport report);
// Builds English text tables (header row first) for CSV export and CLI display.
std::vector<std::vector<std::string>> health_table(const SavedAudit& audit);
std::vector<std::vector<std::string>> card_table(const SavedAudit& audit);
// Formats an estimate, e.g. "0:12:30", "0:12:30 + unknown (SSIMULACRA2)",
// "unknown", or "" if nothing to score.
std::string estimate_text(const AuditEstimate& estimate);

}  // namespace vml
