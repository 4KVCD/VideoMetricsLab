// The results document (results_summary.h's shape, docs/RESULTS_JSON.md),
// built in one place for both programs: the command line's --json and the
// window's Export results. Each program says what it knows of a video in a
// ResultsEntry; a key is written where the entry has it, under the same rule
// in both, and in the same order.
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

// A video's metrics, each as metric_summary gives it, by key: worked out
// once for whatever shows them (the command line's tables and its JSON).
using MetricSummaries = std::map<std::string, nlohmann::ordered_json>;

// A video's status: "ok" (every metric asked for has its score: `complete`,
// and none failed), "cancelled" (the run was stopped before it had them all,
// and nothing failed), else "partial" (`any_scored`) or "failed".
std::string results_status(bool complete, bool any_scored, bool failed, bool cancelled);

// A metric that failed: why, and its code (codes.h), "" where the program
// does not know it (the window's).
struct ResultsFailure {
    std::string metric;
    std::string why;
    std::string code;
};

// CVVDP on one display, as "cvvdp_displays" lists each.
struct ResultsDisplay {
    std::string name;  // its preset, "" for a display that is no preset
    const ComparisonResult* result = nullptr;
    std::optional<bool> from_saved_scores{};  // with a result: null where not known
    // A further display's own run (its scores are CVVDP's alone): its timings
    // come from `facts`; the first display's are the video's.
    bool own_run = false;
    const RunFacts* facts = nullptr;
    // A further display's own files and notes, where it has them.
    std::optional<std::filesystem::path> csv{};
    std::optional<std::filesystem::path> frames_json{};
    std::optional<std::filesystem::path> run_file{};
    std::vector<std::string> notes{};
    std::vector<std::string> note_codes{};
    std::string error{};  // why it has no score
    std::string error_code{};
};

// One test video's entry of "videos", as a program knows it. Pointers are
// borrowed for the call.
struct ResultsEntry {
    std::filesystem::path path;
    std::filesystem::path reference;
    std::string label;                // the name the program gives it
    std::string status;               // results_status
    const VideoInfo* info = nullptr;  // the test video's details, where read
    // Its whole stream's bitrate statistics, written after its details as
    // "bitrate" (null where not read, or they could not be).
    std::optional<BitrateStats> bitrate{};
    std::string error{};              // why it was not compared at all
    std::string error_code{};
    std::vector<std::string> notes{};  // each with its code, in step
    std::vector<std::string> note_codes{};
    // The files the command line wrote for it.
    std::optional<std::filesystem::path> csv{};
    std::optional<std::filesystem::path> frames_json{};
    std::optional<std::filesystem::path> run_file{};
    std::vector<std::filesystem::path> segment_files{};
    nlohmann::ordered_json stills = nullptr;  // --stills', null without
    nlohmann::ordered_json alignment = nullptr;  // compare --align on's, lengths differing; null without
    std::vector<ResultsFailure> failures{};   // in the order they failed
    const ComparisonResult* result = nullptr;
    std::optional<bool> from_saved_scores{};  // with a result: null where not known
    // The metrics listed, in the app's order: those of `summaries` (the ones
    // asked for and scored).
    const MetricSummaries* summaries = nullptr;
    // For an entry that scores another entry's file another way (a film
    // grain twin, a "Test both" companion, CVVDP on a further display listed
    // apart): that file. Not a point of its own on a BD-rate curve
    // (read_rate_file): the file's own entry is that.
    std::optional<std::filesystem::path> variant_of{};
    std::string cvvdp_display{};  // the display its CVVDP score is for, where any
    // Every display CVVDP was asked on or scored on, the first (metrics.cvvdp's)
    // too: none written when empty.
    std::vector<ResultsDisplay> displays{};
    const RunFacts* facts = nullptr;        // how its run went (add_video_record)
    nlohmann::ordered_json gate = nullptr;  // its quality gate's, null without
};

// The document's head: "app", "url", "version", "commit", "format" and
// "cancelled", the keys every results document begins with.
nlohmann::ordered_json results_head(bool cancelled);

// One video's entry.
nlohmann::ordered_json results_entry(const ResultsEntry& entry);

// The document: the head, the reference's path, details and bitrate
// statistics (`reference_bitrate`; the reference null for none: the window's
// videos of several references), an entry for each video and the run's
// record (none where unknown).
nlohmann::ordered_json results_document(const VideoInfo* reference, const std::vector<ResultsEntry>& entries,
                                        bool cancelled, const RunRecord* record,
                                        const std::optional<BitrateStats>& reference_bitrate = std::nullopt);

}  // namespace vml
