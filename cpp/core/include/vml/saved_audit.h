// Saved Results' reports: one read of the saved comparisons (each score file
// read once) that gives two reports, the window's Reports... and the command
// line's `saved audit`.
// - The Health Report, a row a comparison: its files (still there, replaced
//   since it was scored, gone), the format it was saved in and its scores
//   that would be calculated again, the same pair saved more than once, how
//   it was scored (the app's builds, implementations, VMAF's model, GPU or
//   CPU) and whether of only part of the videos, and an estimate of the time
//   scoring it again would take.
// - The Report Card, a row a comparison: each metric's score as Saved
//   Results' rule picks it, with its worst 1 %, its weak segments under the
//   rules given, when it was scored, the metrics it lacks against those
//   wanted, and an estimate of the time to score them.
// The estimates are from this PC's past runs (speed_history.h); a metric it
// has never timed is "unknown", never guessed.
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

// saved audit --json's format, and the window's report saved as JSON.
inline constexpr const char* saved_audit_format = "saved-audit-1";

// The time to score some metrics: the seconds of those this PC has timed,
// and those it has not (unknown). Nothing to score: neither.
struct AuditEstimate {
    std::optional<double> seconds;    // of the metrics timed; none where none is
    std::vector<std::string> unknown;  // metrics with no speed known (or no frame count)
    bool nothing() const { return !seconds && unknown.empty(); }
};

// Where a comparison's file is: at its path and the one scored, at its path
// but another file (replaced, or written again, since), or gone.
enum class AuditFile { here, stale, gone };

struct HealthRow {
    std::string id;  // the folder's name
    std::filesystem::path folder;
    std::string label;
    std::filesystem::path test;
    std::filesystem::path reference;
    std::chrono::system_clock::time_point saved;
    std::uintmax_t bytes = 0;
    int format_version = 0;                 // context.json's
    std::vector<std::string> older_format;  // metrics with a score file of another format, or unreadable
    std::vector<std::string> outdated;      // metrics with a score the Videos tab would calculate again
    AuditFile reference_file = AuditFile::here;
    AuditFile test_file = AuditFile::here;
    std::vector<std::string> duplicates;  // the IDs of the other comparisons of the same two files
    std::vector<std::string> builds;      // the app's builds that saved it and made its scores
    std::vector<std::string> implementations;  // "ffmpeg/libvmaf ffmpeg 9.0.1"
    std::vector<std::string> models;           // VMAF's
    std::vector<std::string> devices;          // "gpu", "cpu"
    long long compared_frames = 0;
    long long reference_frames = 0;  // 0: not known
    std::string partial;             // why it is of part of the videos ("a range", "frames"); empty: whole
    AuditEstimate rescore;           // of older_format and outdated

    bool stale() const { return reference_file == AuditFile::stale || test_file == AuditFile::stale; }
    bool lost() const { return reference_file == AuditFile::gone && test_file == AuditFile::gone; }
};

struct CardScore {
    std::string key;
    std::optional<double> score;
    std::optional<double> worst_1_percent;  // where it has frames
};

struct CardRow {
    std::string id;
    std::filesystem::path folder;
    std::string label;
    std::filesystem::path test;
    std::filesystem::path reference;
    std::vector<CardScore> scores;  // in the metrics' order
    std::optional<std::chrono::system_clock::time_point> scored;  // its newest score used
    // Its weak segments under the rules: how many, and their frames; none
    // where none of the rules' metrics is scored.
    std::optional<long long> weak_segments;
    long long weak_frames = 0;
    std::string weak_rules;  // the conditions applied ("vmaf<85")
    std::string range;       // the range compared ("0-30 s"), empty: the whole videos
    std::vector<std::string> missing;  // the wanted metrics it has no score of
    AuditEstimate fill;                // of missing
    // What the gaps are worked out from (audit_gaps): the metrics it has a
    // usable score of (not only an older format's, nor one that would be
    // calculated again), and its reference's size and frames (0: not known).
    std::vector<std::string> keys;
    long long pixels = 0;
    long long reference_frames = 0;
};

struct SavedAudit {
    std::vector<HealthRow> health;  // in the list's order
    std::vector<CardRow> card;
    bool stopped = false;  // ended early: the rows read so far
};

struct AuditOptions {
    std::vector<std::string> wanted;  // the Card's gaps are against these
    SavedScoreRule rule;              // which score of a metric the Card shows
    VideosWouldUse* would_use = nullptr;  // the rule's "videos" pick; none: as "newest"
    // The weak segments' rules (a profile's); with no condition on a metric
    // scored, the starting one (weak_frames.h's starting_condition_for).
    SegmentRules segments;
    const SpeedHistory* speeds = nullptr;  // none: every estimate unknown
    // This PC as it is now (run_record.h's this_machine): only speeds timed
    // on its CPU and GPU estimate (speed_history.h's speed_machine).
    MachineFacts machine;
    std::function<Device(const std::string&)> device_of;  // where a metric would run
};

// The reports of `list` (list_saved_comparisons'). `stopped`, asked before
// each comparison, ends the scan with what it has; `progress` is told each
// comparison read (done, of total). Reads only: nothing is written.
SavedAudit audit_saved(const std::vector<SavedComparison>& list, const AuditOptions& options,
                       const std::function<bool()>& stopped = {},
                       const std::function<void(int, int)>& progress = {});

// The Card's gaps (missing and fill) worked out again against
// `options.wanted`, its speeds and devices, without reading anything: the
// window's choice of the metrics wanted changed.
void audit_gaps(SavedAudit& audit, const AuditOptions& options);

// The counts the reports' summaries give.
struct AuditCounts {
    int comparisons = 0;
    int older_format = 0;  // with a score of another format
    int outdated = 0;      // with a score that would be calculated again
    int stale = 0;
    int lost = 0;
    int duplicates = 0;  // the comparisons saved more than once for the same files (each counted)
    int partial = 0;
    int with_gaps = 0;  // lacking a wanted metric
};
AuditCounts audit_counts(const SavedAudit& audit);

enum class AuditReport { health, card, both };

// The reports as JSON (docs/schemas/saved-audit.schema.json): the head
// (document_head), then "health" and/or "card", each a list of rows.
nlohmann::ordered_json saved_audit_json(const SavedAudit& audit, AuditReport report);
// As CSV: a table with a heading row; both: the Health Report's, a blank
// line, then the Report Card's, each after its title. UTF-8 with a byte order
// mark, lines ended with CR LF (results_csv's).
std::string saved_audit_csv(const SavedAudit& audit, AuditReport report);
// The reports' rows as text cells, headings first: what the CSV and the
// command line's tables show (English).
std::vector<std::vector<std::string>> health_table(const SavedAudit& audit);
std::vector<std::vector<std::string>> card_table(const SavedAudit& audit);
// An estimate as text: "0:12:30", "0:12:30 + unknown (SSIMULACRA2)",
// "unknown", or "" for nothing to score.
std::string estimate_text(const AuditEstimate& estimate);

}  // namespace vml
