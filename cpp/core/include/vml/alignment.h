// What lining up two videos by their content found (Alignment), what follows from
// it (the range and the leads a run is given, the message for the user), its JSON
// and the result saved for a pair. The check itself: alignment_reader.h's
// align_pair; how it works: content_alignment.h.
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

// What an alignment looks at and how sure it must be. The thresholds are in
// the units of WindowMatch's scores.
struct AlignmentOptions {
    double window_seconds = 20.0;      // each window of the test video
    double max_offset_seconds = 30.0;  // offsets looked at, either way
    double skip_seconds = 30.0;        // black or still frames looked past at either end
    int fingerprint_width = 64;
    int fingerprint_height = 36;
    std::vector<double> start_probes{0.10, 0.25};  // shares of the running time tried when the start says nothing sure
    std::vector<double> end_probes{0.90, 0.75};
    // Where an alignment found at both ends is looked for again before it is
    // trusted (shares of the shorter video's frames): a frame dropped and
    // another repeated later leave the two ends in step and the middle not.
    std::vector<double> interior_probes{0.25, 0.50, 0.75};
    int drift_probes = 6;              // windows to narrow down where a drift happens
    int confirm_frames = 48;
    int confirm_width = 640;           // the confirming PSNR's picture width, at most
    // A video's stretch that the windows can reach is read once where it is at
    // most this long, and the windows' fingerprints are cut from it (0: never).
    // About 2 x (window + skip + reach): shorter, the windows' own reads
    // cover most of it anyway. Speed only: the frames are the same, so it is
    // not part of the saved alignment's key.
    double whole_read_seconds = 160.0;

    // Trusted: the best score at least `good`, and `margin` ahead of the best
    // offset `far_frames` or more from it. Promising: at least `promising`.
    // Measured on the prototype (2026-11-30): true matches 0.930 (a grainy
    // 1080p film's end against its HEVC encode) to 1.000, the best offset
    // away from them at most 0.684; unrelated films at most 0.053; a window
    // whose first 8 of 20 s were shared, then other content, 0.778; a
    // periodic pattern (scrolling stripes) 1.000 with its next best 0.960.
    double good = 0.85;
    double margin = 0.10;
    double promising = 0.45;
    int far_frames = 3;
    // A frame is content (not black, not a still): its luma's standard
    // deviation at least `detail` and its RMS change from the frame before at
    // least `motion` (8-bit levels at the fingerprint's size), for half of a
    // second's frames.
    double detail = 6.0;
    double motion = 0.6;
    // The confirming PSNR (dB, of the luma at confirm_width) must be at least
    // this, and `confirm_peak` above both neighbouring offsets'. Measured: true
    // offsets 28.4 to 78 dB, their neighbours 3.7 to 34.4 dB and at least
    // 6.0 dB below.
    double confirm_psnr = 22.0;
    double confirm_peak = 0.5;
    // Another release (other masters): where `agreeing_windows` or more trusted
    // windows, the ends' and the middle ones', agree on one offset and none is
    // trusted at another, a check below confirm_psnr passes on its peak alone,
    // `agreeing_peak` above both neighbours'. Measured on two pressings of a
    // film (2026-12-01): 19.4 to 20.9 dB at the offset, its neighbours 2.2 to
    // 4.7 dB below. A check with no peak either way (`confirm_peak` of its
    // neighbours: a logo, a still) then doesn't count against the others.
    int agreeing_windows = 3;
    double agreeing_peak = 1.0;
    // A different opening or ending (another studio's logos): where only the
    // start's (or the end's) offset differs from the rest, and the change lies
    // in the first (last) `part_share` of the shorter video, the frames before
    // (after) it are left out and the rest is scored.
    double part_share = 0.10;
    // The opening and ending, frame by frame at the offset found (another
    // logo, a card, other pictures): a frame matches where its fingerprint's
    // spatial score is at least `frame_match`, and is judged only where both
    // pictures' luma standard deviation is at least `frame_detail` (a dim
    // scene or a fade in a low-bitrate encode is mostly its noise).
    double frame_match = 0.70;
    double frame_detail = 15.0;
};

// How one window of the test video matched the reference.
struct WindowMatch {
    enum class Verdict { trusted, ambiguous, no_match, no_content };
    std::string place;                 // "start", "end", "10%"...
    long long test_first = 0;          // the window's frames in the test video, [first, end)
    long long test_end = 0;
    long long reference_first = 0;     // the reference's frames looked in
    long long reference_end = 0;
    long long offset_min = 0;          // the offsets looked at
    long long offset_max = 0;
    Verdict verdict = Verdict::no_match;
    long long offset = 0;              // the best (test minus reference)
    double score = 0.0;                // its combined score
    double spatial = 0.0;
    double temporal = 0.0;
    double runner_up = 0.0;            // the best `far_frames` or more away
    long long runner_up_offset = 0;
    double neighbour = 0.0;            // the better of the two offsets beside the best
    long long overlap = 0;             // frames compared at the best
    double content_share = 0.0;        // of the window's frames that are content
    // Where its PSNR check is taken: the confirm_frames of the window with the
    // most motion (a still has the same PSNR at every offset). Not in the JSON.
    long long confirm_first = 0;
};

// PSNR of the luma at an offset and its neighbours.
struct AlignmentCheck {
    std::string place;
    long long offset = 0;
    long long test_first = 0;
    long long frames = 0;
    double psnr = 0.0;
    std::optional<double> psnr_before;  // at offset - 1
    std::optional<double> psnr_after;   // at offset + 1
    bool passed = false;
    bool by_agreement = false;  // passed on its peak alone, below confirm_psnr: the windows agree (other masters)
    bool flat = false;          // no peak either way: says nothing (a still, a logo)
};

struct Alignment {
    // aligned: the same pictures at the same frame numbers at both ends
    // (offset 0); offset: one other offset at both ends, scored with a lead
    // (alignment_leads); drift: the offset changes between them; uncertain:
    // something matched, not enough to be sure; no_match: nothing did.
    enum class Outcome { aligned, offset, drift, uncertain, no_match };
    Outcome outcome = Outcome::no_match;
    long long offset = 0;                     // the start's (aligned: 0); uncertain: the one found, if any
    std::optional<long long> end_offset;      // drift: the end's
    // drift: the test frames between which the offset changes: from the start
    // of the last window still at the start's offset to the end of the
    // first at the end's.
    std::optional<std::pair<long long, long long>> drift_between;
    long long reference_frames = 0;           // as found (counted at the end, else estimated)
    long long test_frames = 0;
    bool reference_counted = false;           // its end was reached
    bool test_counted = false;
    // The frames scored: both have them after the lead an offset gives one of
    // them (alignment_leads) and any opening or ending left out (head_frames,
    // tail_frames): the test's from max(its lead, head_frames), common_frames of
    // them, and the reference's beside them. Aligned and offset (and uncertain
    // where common_length_safe), else 0.
    long long common_frames = 0;
    // Aligned and offset: the test video's first and last frames left out, their
    // pictures not the reference's (another opening or logo, another ending).
    long long head_frames = 0;
    long long tail_frames = 0;
    double fps = 0.0;
    std::vector<WindowMatch> windows;         // in the order tried
    std::vector<AlignmentCheck> checks;
    double seconds = 0.0;                     // wall time; 0 for one read back from the saved results
    // The whole reference was searched for the test (find_in_reference), found there or not.
    bool searched_whole = false;
    // Uncertain alone: the reference's frames the test lines up from, where that is more than one place (a scene
    // that comes twice).
    std::vector<long long> found_at;
    // Uncertain alone: not found in all of the reference, and why it may be in it all the same: too short for the
    // reference's keyframes to rule every part out; no index in the reference's file to find them by; or another
    // reason (a rate that varies, black).
    enum class NotRuledOut { no, too_short, no_index, other };
    NotRuledOut not_ruled_out = NotRuledOut::no;
};

std::string_view outcome_word(Alignment::Outcome outcome);  // "aligned", "offset"...
std::string_view verdict_word(WindowMatch::Verdict verdict);
std::string_view not_ruled_out_word(Alignment::NotRuledOut why);  // "too_short"...; empty for no

// Whether two videos differ in length and in nothing else that stops a run of
// their whole lengths (frame rates known, equal and constant): the pairs an
// alignment check is made for.
bool lengths_alone_differ(const VideoInfo& reference, const VideoInfo& test);

// Whether scoring the common length is safe for an uncertain alignment, as
// "Score the common length anyway" offers it: what matched matched at offset
// 0 and was confirmed, nothing matched at another offset, and no check
// failed. Always true of `aligned`, false of every other outcome.
bool common_length_safe(const Alignment& alignment);

// Whether looking near one place found none for the test: no match, or not sure with no window trusted, only
// likenesses that any two videos have. Not so a drift, or a place one window is sure of.
bool found_no_place(const Alignment& alignment);

// The range of frames that scores the common length: [0, end) in frames, the
// end the frames both have (Alignment::common_frames), at most the shorter
// video's frames as its length holds them (estimated_frame_count, which
// pair_problem holds a range to). Nothing where common_length_safe is not.
std::optional<ComparedRange> common_length_range(const Alignment& alignment, const VideoInfo& reference,
                                                 const VideoInfo& test);

// The leads that pair the two as found: for an offset, the test video's
// first `offset` frames passed over where it is above 0 (it starts later),
// else the reference's first -offset; both 0 where they line up from the
// start. Nothing for a drift, no match or not sure.
std::optional<Leads> alignment_leads(const Alignment& alignment);

// The range that scores the frames both have after the leads (alignment_leads),
// in the reference's frames as a range counts them (frame_range.h): from the
// reference's lead to the end of the frames both have, held as
// common_length_range holds it. Aligned and offset; nothing otherwise.
std::optional<ComparedRange> aligned_range(const Alignment& alignment, const VideoInfo& reference,
                                           const VideoInfo& test);

// Whether a pair lined up compares two releases' masters: a check at its
// offset passed by agreement (below an encode's PSNR, a clear peak, the
// windows agreeing) and none at an encode's PSNR.
bool compares_masters(const Alignment& alignment);

// Whether a pair lined up at an offset is a part of the reference: the test starts in it, and the reference
// goes on past the test's end (a sample cut from it).
bool part_of_reference(const Alignment& alignment);

// What was found, in a plain sentence or two for the user (the window
// translates it: tr_message; the command line prints it as it is).
std::string alignment_message(const Alignment& alignment);

// The alignment as JSON (the align command's "alignment", compare's, the
// saved result's), with its plain message.
nlohmann::ordered_json alignment_json(const Alignment& alignment);
// Read back; nothing where it is not one.
std::optional<Alignment> alignment_from_json(const nlohmann::json& json);

// The version of the alignment's rules: a saved result of another is not used.
// 2: an offset is scored (its common_frames counted after the lead).
// 3: other releases confirmed by agreement, another opening or ending left out,
// a drift said as one before "not sure".
inline constexpr int alignment_rules_version = 3;

// What a pair's saved alignment is filed under: the two files by their
// content (sampled_file_hash: renamed, moved or copied they keep it), the
// black bars they are cut by, the rules' version and the options.
std::string alignment_key(const std::string& reference_hash, const std::string& test_hash,
                          const CropChoice& crops, const AlignmentOptions& options);

// <base>/alignment, beside the saved scores' v2 folder (metric_cache.h).
std::filesystem::path alignment_store_folder(const std::filesystem::path& base);

// The alignment saved under `key`; nothing where none is, or it cannot be read.
std::optional<Alignment> load_saved_alignment(const std::filesystem::path& base, const std::string& key);

// Saves `alignment` under `key` (written whole, then renamed into place).
// Throws std::runtime_error where it cannot be written.
void save_alignment(const std::filesystem::path& base, const std::string& key, const Alignment& alignment);

}  // namespace vml
