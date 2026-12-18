// Content-based video alignment data model, thresholds, range/lead helpers,
// JSON serialization, and disk cache. See alignment_reader.h for align_pair()
// and content_alignment.h for the matching algorithm.
#pragma once

#include <nlohmann/json.hpp>

#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "vml/compared_range.h"
#include "vml/video.h"

namespace vml {

// Parameters and confidence thresholds for content-based alignment (in WindowMatch score units).
struct AlignmentOptions {
    double window_seconds = 20.0;      // test video window duration
    double max_offset_seconds = 30.0;  // maximum search offset in either direction
    double skip_seconds = 30.0;        // leading/trailing black or still region to skip past
    int fingerprint_width = 64;
    int fingerprint_height = 36;
    std::vector<double> start_probes{0.10, 0.25};  // fallback fractions when start window is inconclusive
    std::vector<double> end_probes{0.90, 0.75};
    // Interior probe fractions checked after both ends agree, to catch
    // compensating drop+repeat drift in the middle.
    std::vector<double> interior_probes{0.25, 0.50, 0.75};
    int drift_probes = 6;              // binary-search probes to localize drift
    int confirm_frames = 48;
    int confirm_width = 640;           // max luma width for PSNR confirmation
    // Read the reachable stretch in one pass if at most this duration (0 = never).
    // Performance-only optimization; excluded from the cache key.
    double whole_read_seconds = 160.0;

    // Trust thresholds: best score >= `good` and >= `margin` ahead of the best
    // offset at least `far_frames` away. Promising matches require >= `promising`.
    // Empirically calibrated: true matches 0.93–1.00 (runner-up <= 0.68),
    // unrelated films <= 0.05, periodic stripes 1.00 vs 0.96 runner-up.
    double good = 0.85;
    double margin = 0.10;
    double promising = 0.45;
    int far_frames = 3;
    // Content-frame thresholds (8-bit luma stddev and RMS frame-to-frame delta
    // at fingerprint resolution) used to skip black/still regions.
    double detail = 6.0;
    double motion = 0.6;
    // Luma PSNR confirmation thresholds at `confirm_width` (minimum PSNR in dB
    // and minimum lead over offset +/- 1 neighbors).
    double confirm_psnr = 22.0;
    double confirm_peak = 0.5;
    // Cross-master agreement: when >= `agreeing_windows` trusted windows agree
    // on one offset with no conflict, a lower-PSNR check still passes if it
    // peaks by >= `agreeing_peak` dB over neighbors (flat checks are ignored).
    int agreeing_windows = 3;
    double agreeing_peak = 1.0;
    // Max leading/trailing fraction trimmed when only the opening/ending differs
    // (e.g. different studio logos).
    double part_share = 0.10;
    // Per-frame boundary scan thresholds (spatial correlation and minimum luma
    // stddev on both frames so noisy dark fades are not misclassified).
    double frame_match = 0.70;
    double frame_detail = 15.0;
};

// Result of matching one test-video window against the reference.
struct WindowMatch {
    enum class Verdict { trusted, ambiguous, no_match, no_content };
    std::string place;                 // label such as "start", "end", "10%"
    long long test_first = 0;          // test window frame range [test_first, test_end)
    long long test_end = 0;
    long long reference_first = 0;     // searched reference frame range
    long long reference_end = 0;
    long long offset_min = 0;          // searched offset range
    long long offset_max = 0;
    Verdict verdict = Verdict::no_match;
    long long offset = 0;              // best offset (test - reference)
    double score = 0.0;                // combined match score
    double spatial = 0.0;
    double temporal = 0.0;
    double runner_up = 0.0;            // best score at least `far_frames` away
    long long runner_up_offset = 0;
    double neighbour = 0.0;            // better score at offset +/- 1
    long long overlap = 0;             // frames compared at best offset
    double content_share = 0.0;        // fraction of window frames passing content filter
    // Start frame of the highest-motion `confirm_frames` sub-window for PSNR confirmation (not serialized).
    long long confirm_first = 0;
};

// Luma PSNR confirmation check at an offset and its +/- 1 neighbors.
struct AlignmentCheck {
    std::string place;
    long long offset = 0;
    long long test_first = 0;
    long long frames = 0;
    double psnr = 0.0;
    std::optional<double> psnr_before;  // PSNR at offset - 1
    std::optional<double> psnr_after;   // PSNR at offset + 1
    bool passed = false;
    bool by_agreement = false;  // passed via peak + window agreement below `confirm_psnr` (different masters)
    bool flat = false;          // inconclusive (no peak over neighbors, e.g. still/logo)
};

struct Alignment {
    // aligned: offset 0 at both ends; offset: constant non-zero offset (scored with leads);
    // drift: offset changes across the video; uncertain: partial/unconfirmed match; no_match: none.
    enum class Outcome { aligned, offset, drift, uncertain, no_match };
    Outcome outcome = Outcome::no_match;
    long long offset = 0;                     // start offset (0 for aligned; candidate for uncertain)
    std::optional<long long> end_offset;      // end offset for `drift`
    // Frame range in the test video where `drift` occurs (last start-offset window to first end-offset window).
    std::optional<std::pair<long long, long long>> drift_between;
    long long reference_frames = 0;           // counted if EOF reached, else estimated
    long long test_frames = 0;
    bool reference_counted = false;           // true if reference EOF was observed
    bool test_counted = false;
    // Overlapping frame count after applying leads and trimming differing
    // head/tail frames (non-zero for aligned, offset, or common_length_safe uncertain).
    long long common_frames = 0;
    // Leading/trailing test frames excluded because their pictures differ (e.g. studio logos).
    long long head_frames = 0;
    long long tail_frames = 0;
    double fps = 0.0;
    std::vector<WindowMatch> windows;         // windows evaluated, in order
    std::vector<AlignmentCheck> checks;
    double seconds = 0.0;                     // elapsed wall time (0 when loaded from cache)
    // True if a full-reference search (find_in_reference) was performed.
    bool searched_whole = false;
    // For `uncertain`: candidate reference start frames when multiple matches exist.
    std::vector<long long> found_at;
    // For `uncertain`: reason full-reference search could not rule out a match.
    enum class NotRuledOut { no, too_short, no_index, other };
    NotRuledOut not_ruled_out = NotRuledOut::no;
};

std::string_view outcome_word(Alignment::Outcome outcome);          // "aligned", "offset", ...
std::string_view verdict_word(WindowMatch::Verdict verdict);
std::string_view not_ruled_out_word(Alignment::NotRuledOut why);    // "too_short", ...; "" for `no`

// True when reference and test differ only in length (known, equal, constant fps).
bool lengths_alone_differ(const VideoInfo& reference, const VideoInfo& test);

// True if scoring the common prefix from frame 0 is safe (always true for
// `aligned`; for `uncertain`, requires confirmed offset-0 match and no conflicts).
bool common_length_safe(const Alignment& alignment);

// True if local search found no trusted placement (no_match or untrusted uncertain).
bool found_no_place(const Alignment& alignment);

// Frame range [0, end) for scoring the common length, clamped to the shorter
// video's estimated frame count. Returns nullopt if !common_length_safe().
std::optional<ComparedRange> common_length_range(const Alignment& alignment, const VideoInfo& reference,
                                                 const VideoInfo& test);

// Frame leads pairing reference and test for aligned/offset outcomes (nullopt
// for drift, uncertain, or no_match).
std::optional<Leads> alignment_leads(const Alignment& alignment);

// Reference-based ComparedRange covering overlapping frames after leads (and
// any head/tail trim) for aligned/offset outcomes, or nullopt otherwise.
std::optional<ComparedRange> aligned_range(const Alignment& alignment, const VideoInfo& reference,
                                           const VideoInfo& test);

// True if alignment succeeded only via cross-master peak agreement (no encode-level PSNR).
bool compares_masters(const Alignment& alignment);

// True if an offset-aligned test is a strict sub-clip of the reference.
bool part_of_reference(const Alignment& alignment);

// Human-readable English summary of `alignment` (translated via tr_message in the GUI).
std::string alignment_message(const Alignment& alignment);

// Serializes/deserializes `Alignment` to/from JSON.
nlohmann::ordered_json alignment_json(const Alignment& alignment);
std::optional<Alignment> alignment_from_json(const nlohmann::json& json);

// Cache-invalidating schema/rules version:
// 2: offset scoring with leads; 3: cross-master agreement, head/tail trim, drift precedence.
inline constexpr int alignment_rules_version = 3;

// Cache key from content hashes, crop choices, rules version, and options.
std::string alignment_key(const std::string& reference_hash, const std::string& test_hash,
                          const CropChoice& crops, const AlignmentOptions& options);

// Returns `<base>/alignment` (sibling of the v2 score cache).
std::filesystem::path alignment_store_folder(const std::filesystem::path& base);

// Loads a cached alignment under `key`, or nullopt if missing/unreadable.
std::optional<Alignment> load_saved_alignment(const std::filesystem::path& base, const std::string& key);

// Atomically writes `alignment` under `key`; throws std::runtime_error on failure.
void save_alignment(const std::filesystem::path& base, const std::string& key, const Alignment& alignment);

}  // namespace vml
