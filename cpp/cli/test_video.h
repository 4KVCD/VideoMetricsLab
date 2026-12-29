// Per-test-video state for a CLI comparison run (analogous to one GUI table row).
#pragma once

#include <algorithm>
#include <chrono>
#include <filesystem>
#include <functional>
#include <map>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <nlohmann/json.hpp>

#include "gates.h"
#include "vml/analysis_request.h"
#include "vml/options.h"
#include "vml/results.h"
#include "vml/run_record.h"
#include "vml/stills.h"
#include "vml/video.h"

namespace vml::cli {

struct BatchRow;

struct TestVideo {
    std::filesystem::path path;
    std::optional<VideoInfo> info;
    // Reference metadata as configured for this test video.
    VideoInfo source;
    // Which video inherited the other's color tags ("the reference", "the test video", or empty).
    std::string colours_taken;
    VmafOptions options;
    std::vector<std::string> metrics;  // Active metric keys to compare.
    // Cache lookup/save recipe for this comparison.
    AnalysisRequest request;
    // Whether scores may be read from and written to the results cache (disabled
    // for `--colour` overrides, borrowed color tags, and raw streams whose cache
    // key does not capture those inputs).
    bool save_scores = true;
    // Parallel arrays of machine-readable notes, their codes (codes.h), and
    // human-facing wording (`notes_said`); always append via note().
    std::vector<std::string> notes;
    std::vector<std::string> note_codes;
    std::vector<std::string> notes_said;
    std::string error;         // Video-level fatal error (not compared at all).
    std::string error_code{};  // Machine-readable code from codes.h.
    std::optional<ComparisonResult> result;
    // Per-metric cache save timestamps (populated by `saved show`; empty for live runs).
    std::map<std::string, std::chrono::system_clock::time_point> saved_times;
    // Failed metrics and error messages in failure order.
    std::vector<std::pair<std::string, std::string>> failures;
    // CLI-classified failure codes by metric key (defaults to calculation_failed_code if absent).
    std::map<std::string, std::string, std::less<>> failure_codes;
    // Requested metrics skipped as inapplicable, paired with their MetricOutcome.
    std::vector<std::pair<std::string, MetricOutcome>> not_applicable;
    bool from_cache = false;                                // True if all metrics were answered from cache.
    std::optional<std::filesystem::path> csv_file;          // Written `--csv` path.
    std::optional<std::filesystem::path> frames_json_file;  // Written `--frames-json` path.
    std::optional<std::filesystem::path> run_file;          // Written `--run-dir` path.
    std::vector<std::filesystem::path> segment_files;       // Written `--segments-dir` paths.
    std::vector<VideoStill> stills;                         // Written `--stills` metadata.
    // Alignment JSON from `--align on` (with `"from_saved"`), or null if unchecked.
    nlohmann::ordered_json alignment = nullptr;
    // Expanded `--name` template stem (overrides default filename stem when non-empty).
    std::string file_name;
    std::string display;  // Active CVVDP display preset name, if CVVDP was requested.
    // Variant suffix for paired runs (`--scale-to both` or `--film-grain both`),
    // e.g. " [upscale-distorted-to-source]" or " [without film grain]".
    std::string variant;
    // Resolution-test target and underlying decoded media path (the reference);
    // `path` holds synthetic_resample_distorted_path() for display/identification.
    std::optional<ResampleTarget> resample_test;
    std::optional<std::filesystem::path> media_path;
    // Originating `--batch` CSV row (shared across variants; null for non-batch or resolution tests).
    const BatchRow* batch_row = nullptr;
    // Additional single-metric TestVideo entries for extra `--cvvdp-display` presets.
    std::vector<TestVideo> other_displays;
    bool for_display_only = false;  // True if this entry lives inside another TestVideo's `other_displays`.
    // Quality gate evaluation results (`--require`, `--fail-on-segments`).
    std::vector<GateCheck> checks;
    // Owned only during ResultReport output, when the scores and rules are final.
    std::optional<SegmentEvaluation> segment_evaluation;
    const SegmentEvaluation* evaluated_segments() const {
        return segment_evaluation ? &*segment_evaluation : nullptr;
    }
    // Execution metadata from RunEvents::job_facts (or cache hit); unset if not compared.
    std::optional<RunFacts> facts;

    // Appends a deduplicated note with its code and optional human-facing text (`said`).
    // Returns true if added.
    bool note(const char* code, const std::string& text, const std::string& said = {}) {
        if (std::find(notes.begin(), notes.end(), text) != notes.end()) {
            return false;
        }
        notes.push_back(text);
        note_codes.emplace_back(code);
        notes_said.push_back(said.empty() ? text : said);
        return true;
    }
    // Returns the failure code for `metric`, defaulting to calculation_failed_code.
    std::string failure_code(const std::string& metric) const {
        const auto found = failure_codes.find(metric);
        return found != failure_codes.end() ? found->second : std::string(calculation_failed_code);
    }

    // Path used for cache lookup/saving (`media_path` for resolution tests, else `path`).
    const std::filesystem::path& saved_path() const { return media_path ? *media_path : path; }
    // Display name in reports (filename + `variant`).
    std::string name() const;
    // Display label in progress lines (includes CVVDP display name for `for_display_only` entries).
    std::string label() const;
    // Base filename stem for exported files (`file_name` or filename stem, plus `variant`).
    std::string file_stem() const;
};

}  // namespace vml::cli
