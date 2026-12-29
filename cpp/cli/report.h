// CLI report formatting and file export: plain-text tables, `--json` documents,
// per-frame CSV/JSON, `--score-summary`, and `--run-dir` files.
// Output format is consumed by user scripts and must remain stable.
#pragma once

#include <nlohmann/json.hpp>

#include <filesystem>
#include <functional>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "test_video.h"
#include "vml/results_document.h"
#include "vml/settings.h"
#include "vml/weak_frames.h"

namespace vml::cli {

struct OutputArguments;

// Callbacks used by file-export helpers to report written files and errors.
struct Reporter {
    std::function<void(const std::string&)> message;  // Informational status (suppressed by -q).
    std::function<void(const std::string&)> failed;   // Write error or filename-collision warning.
    std::vector<std::optional<std::string>> destinations{};
    std::set<std::filesystem::path> reserved_for(const std::filesystem::path& folder) const;
};

// Per-metric summary statistics matching the GUI Metric Graphs tab (results_summary.h).
using Summaries = MetricSummaries;

// Computes per-video metric summaries once (sorting frame scores) for reuse by tables and JSON.
std::vector<Summaries> summarize(const std::vector<TestVideo>& videos);

// Returns "ok", "partial", "failed", or "cancelled" for `video`.
std::string video_status(const TestVideo& video, bool cancelled);

// Computes `--difference` (first video minus second) per shared metric (vml/difference.h):
// score delta plus mean/minimum/maximum/paired frame deltas. Returns std::nullopt
// unless exactly two videos have results.
std::optional<nlohmann::ordered_json> difference_metrics(const std::vector<TestVideo>& videos,
                                                         const std::vector<Summaries>& summaries);

enum class TableStyle { redirected, compact, detailed };

// Collect only score and identity data so ranking a batch never retains frame arrays.
struct Rankings {
    struct Score {
        std::string reference;
        std::string test;
        std::string label;
        double value;
        bool cached;
    };
    // Keep separate display presets for sequence scores.
    std::map<std::pair<std::string, std::string>, std::vector<Score>> groups;

    void add(const VideoInfo& source, const std::vector<TestVideo>& videos, const std::vector<Summaries>& summaries);
    void append_to(std::string* text, nlohmann::ordered_json* document);
};

// Formats plain-text score tables (and optional difference table) for stdout.
std::string results_table(const VideoInfo& source, const std::vector<TestVideo>& videos,
                          const std::vector<Summaries>& summaries, bool cancelled,
                          const std::optional<nlohmann::ordered_json>& difference = std::nullopt,
                          TableStyle style = TableStyle::redirected);

// Builds the `--json` results document via results_document.h (shared with GUI
// Export Results), including `record` metadata and optional `--difference` block.
nlohmann::ordered_json results_document(const VideoInfo& source, const std::vector<TestVideo>& videos,
                                        const std::vector<Summaries>& summaries, bool cancelled,
                                        const std::optional<nlohmann::ordered_json>& difference = std::nullopt,
                                        const RunRecord* record = nullptr);

// Builds a `--json` error document when a run failed before comparing any videos
// (empty `"videos"`, or empty `"batch"` when no reference is available).
nlohmann::ordered_json error_document(const std::optional<std::string>& reference, const std::string& error,
                                      const std::string& code, const RunRecord* record = nullptr);

// Exports per-frame CSVs (or `.frames.json` when `json = true`) into `folder`,
// storing each written path in `video.csv_file` or `video.frames_json_file`.
// Returns false if any file could not be written.
bool write_csvs(std::vector<TestVideo>& videos, const std::filesystem::path& folder,
                const Reporter& reporter, bool json = false);

// Writes `<reference>.score-summary.json` and `.csv` into `folder` (score_summary.h)
// using the GUI's configured column set (Settings::saved_details_columns).
bool write_score_summary(const std::vector<TestVideo>& videos, const std::filesystem::path& reference,
                         const std::filesystem::path& folder, const Settings& settings, const Reporter& reporter);

// Filename suffix for `--frames-json` exports.
inline constexpr const char* frames_json_suffix = ".frames.json";
// Writes per-video `.metrics.json` run files (run_file.h) into `folder` (extra
// CVVDP displays use `<video>_<display>.metrics.json`), storing paths in `video.run_file`.
bool write_run_files(std::vector<TestVideo>& videos, const std::filesystem::path& folder, const Reporter& reporter);
// Writes `<first>_minus_<second>.csv` per-frame difference CSV into `folder`
// for `--difference --csv`. Returns false on write failure.
bool write_difference_csv(const std::vector<TestVideo>& videos, const std::filesystem::path& folder,
                          const Reporter& reporter);

class StillsFfmpeg;

// One command can report several references. Each group's exports and quality checks must
// finish before formatting its results. The videos stay alive until finish() writes the combined report.
struct ResultReport {
    const OutputArguments& output;
    const Settings& settings;
    StillsFfmpeg& stills;
    const Reporter& reporter;
    SegmentRules rules;
    bool batch;
    std::string read_from{};  // Empty for compare, otherwise the saved scores or run file source.
    TableStyle style = TableStyle::redirected;
    bool written = true;
    nlohmann::ordered_json document{};
    std::string tables{};
    std::vector<std::pair<const TestVideo*, std::filesystem::path>> segments{};

    void write_files(std::vector<TestVideo>& videos, const std::filesystem::path& reference, bool difference = false);
    // Returns the current entry for compare's extra metadata, or nullptr for text only.
    nlohmann::ordered_json* add(const VideoInfo& source, std::vector<TestVideo>& videos,
                                const std::vector<Summaries>& summaries, bool cancelled = false,
                                const std::optional<nlohmann::ordered_json>& difference = std::nullopt,
                                const RunRecord* record = nullptr);
    bool finish();
};

}  // namespace vml::cli
