// Lining up a reference and a test video whose lengths differ, by their
// content (KI-28): whether the two show the same pictures at the same frame
// numbers from their start, or from a constant offset, so that the length they
// have in common can be scored as a range of frames, the offset passed over as
// one video's lead (VmafOptions::source_lead_frames, test_lead_frames). Other
// outcomes (a drift, no match, not sure) are found and said, not scored.
//
// A short window of the test video (20 s) near its start, and another near its
// end, is looked for in the reference over a generous range of offsets (30 s
// either way). Each frame is reduced to a fingerprint: its luma, cropped as
// the pair is compared (so a letterboxed reference meets an encode cut to its
// picture) and scaled to 64x36 (so a 4K reference meets a 1080p encode). Two
// frames' likeness is 2 a.b / (|a|^2 + |b|^2) of their fingerprints less their
// means (the picture: "spatial") and of their differences from the frame
// before (the motion: "temporal"), summed over the window weighted by
// energy: 1 for the same pictures, about 0 for unrelated ones. The temporal
// part is sharp to the frame where there is motion and a cut; the spatial
// part says whether the pictures are the same at all.
//
// An offset is trusted where its score is good in absolute terms and clearly
// ahead of the best offset more than a few frames away (a static shot, a
// logo, credits or a repeating pattern score alike at many offsets). An end
// that is not trusted (black, logos, credits, or nothing found) tries further
// windows placed by a share of the running time (10 % then 25 % for the
// start, 90 % then 75 % for the end), even when neither end found anything.
// Both ends in step is not enough (a frame dropped and another repeated later
// leave them so): windows at 25, 50 and 75 % of the shorter length must not
// be trusted at another offset. The offsets found are confirmed by PSNR of
// the luma at that offset, taken where the window moves most, which must be a
// peak against its two neighbours. All windows lie in the length both videos
// have; a video read from its start for want of a seek is decoded once for
// its end and middle windows, and once for the PSNR checks' frames.
//
// Offsets count frames as the runs do (frame_sync.h: from each video's first
// frame): test frame number minus reference frame number of one picture. A
// test with 36 frames more at its start has offset +36; a test cut 48 frames
// into the reference's start has offset -48. A window read from partway into
// a video is numbered as a run numbers it: from a seek only where the file
// proves its pictures' numbers (ffmpeg_range_seek, range_seek.h), otherwise
// decoded from the video's start, never guessed from a seek's timestamps.
#pragma once

#include <cstdint>
#include <filesystem>
#include <functional>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <nlohmann/json.hpp>

#include "vml/cancel.h"
#include "vml/compared_range.h"
#include "vml/hardware_decoding.h"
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
    // A video whose part the windows can reach is at most this long is read
    // once, whole, and the windows' fingerprints are cut from it (0: never).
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

// Fingerprints of a run of a video's frames, from frame `first`.
struct Fingerprints {
    int width = 0;
    int height = 0;
    long long first = 0;
    std::vector<std::uint8_t> luma;  // width x height bytes a frame
    bool reached_end = false;        // the video ended before the frames asked for

    long long count() const {
        const long long size = static_cast<long long>(width) * height;
        return size > 0 ? static_cast<long long>(luma.size()) / size : 0;
    }
    long long end() const { return first + count(); }
    const std::uint8_t* frame(long long number) const {
        return luma.data() + (number - first) * static_cast<long long>(width) * height;
    }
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
    // The whole reference was searched for the test (find_in_reference), found there or not: an answer of
    // not found without it, saved before that search was made, is asked again.
    bool searched_whole = false;
};

std::string_view outcome_word(Alignment::Outcome outcome);  // "aligned", "offset"...
std::string_view verdict_word(WindowMatch::Verdict verdict);

// The decisions, one rule for the window and the command line ---------------

// Whether two videos differ in length and in nothing else that stops a run of
// their whole lengths (frame rates known, equal and constant): the pairs an
// alignment check is made for.
bool lengths_alone_differ(const VideoInfo& reference, const VideoInfo& test);

// Whether scoring the common length is safe for an uncertain alignment, as
// "Score the common length anyway" offers it: what matched matched at offset
// 0 and was confirmed, nothing matched at another offset, and no check
// failed. Always true of `aligned`, false of every other outcome.
bool common_length_safe(const Alignment& alignment);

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
struct AlignmentLeads {
    long long source = 0;
    long long test = 0;
    bool operator==(const AlignmentLeads&) const = default;
};
std::optional<AlignmentLeads> alignment_leads(const Alignment& alignment);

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

// The pieces, pure, for tests ---------------------------------------------

// The best offset of the test frames [test_first, test_end) of `test` in
// `reference`, over offsets [offset_min, offset_max], judged by `options`.
WindowMatch match_window(const Fingerprints& test, long long test_first, long long test_end,
                         const Fingerprints& reference, long long offset_min, long long offset_max,
                         const AlignmentOptions& options);

// Each frame of `test` against the reference's at `offset` (test minus
// reference): 1 where the two pictures match (their fingerprints' spatial
// score at least AlignmentOptions::frame_match), -1 where they differ (that
// score under it, or a still or black frame against moving pictures), 0 where
// it says nothing (the reference has no frame there, both black or still, or
// too little detail to tell: AlignmentOptions::frame_detail).
std::vector<signed char> frame_states(const Fingerprints& test, const Fingerprints& reference, long long offset,
                                      const AlignmentOptions& options);

// Whether each frame of `prints` is content (AlignmentOptions::detail, motion).
std::vector<bool> content_frames(const Fingerprints& prints, const AlignmentOptions& options);
// The first frame from which content runs (half of a `run` frames content),
// and the frame after the last such; nothing where there is none.
std::optional<long long> content_start(const Fingerprints& prints, long long run, const AlignmentOptions& options);
std::optional<long long> content_end(const Fingerprints& prints, long long run, const AlignmentOptions& options);

// PSNR (dB) of the luma of the test's frames [test_first, test_first + frames)
// against the reference's at `offset`; nothing where they do not overlap. 100
// for identical pictures.
std::optional<double> luma_psnr(const Fingerprints& test, const Fingerprints& reference, long long test_first,
                                long long frames, long long offset);

// Reads the fingerprints of `max_frames` frames of a video from `first`
// (at `width` x `height`), stopping early once `enough` says so, and telling
// `progress` the share of the read done (0 to 1) as it goes.
enum class AlignSide { reference, test };
using FingerprintReader = std::function<Fingerprints(
    AlignSide side, long long first, long long max_frames, int width, int height,
    const std::function<bool(const Fingerprints&)>& enough, const std::function<void(double)>& progress)>;

// Several runs of frames of one video at once, [first, first + max_frames)
// each (in any order; they may overlap), each read as FingerprintReader reads
// one: a video read from its start for want of a seek is then decoded once
// for all of them. `enough` is of a single run only.
struct FrameSpan {
    long long first = 0;
    long long max_frames = 0;
};
using FingerprintSpansReader = std::function<std::vector<Fingerprints>(
    AlignSide side, const std::vector<FrameSpan>& spans, int width, int height,
    const std::function<bool(const Fingerprints&)>& enough, const std::function<void(double)>& progress,
    const CancelToken& cancel)>;
// A spans reader reading each run with `read`, one after another (`cancel` is read's own).
FingerprintSpansReader read_each(FingerprintReader read);

// The alignment of two videos of `fps` and about `reference_frames` and
// `test_frames` frames, read by `read`. `say` is told what it does (a line at
// a time), `progress` how far it is (0 to 1, never back). Throws Cancelled.
//
// `center`: the offsets looked at are center - max_offset to center + max_offset (test minus reference): 0 for a
// test that starts with the reference, -N for one that starts at the reference's frame N (a sample cut from
// it, where it was cut is known roughly, or found by find_in_reference).
Alignment align_with(const FingerprintSpansReader& read, double fps, long long reference_frames, long long test_frames,
                     int confirm_width, int confirm_height, const AlignmentOptions& options, const CancelToken& cancel,
                     const std::function<void(const std::string&)>& say = {},
                     const std::function<void(double)>& progress = {}, long long center = 0);

// Where a test video much shorter than the reference (a sample cut from it) may sit in it: the test's first
// seconds of content against every place in the reference, both read at a small size (the reference whole,
// once, by `read`'s run from its start). The offsets (test minus reference, so -N for the reference's frame
// N) of the few best places, best first and at least a few seconds apart, for align_with's `center` to
// confirm frame by frame; empty where nothing stands out. `progress` 0 to 1. Throws Cancelled.
std::vector<long long> find_in_reference(const FingerprintSpansReader& read, double fps, long long reference_frames,
                                         long long test_frames, const CancelToken& cancel,
                                         const std::function<void(double)>& progress = {});

// Whether to search the whole reference for a test (find_in_reference) that the search near the start found
// nothing sure for: one far shorter than the reference, which could sit anywhere past the offsets looked at.
bool may_be_a_sample(double fps, long long reference_frames, long long test_frames, const AlignmentOptions& options);

// With FFmpeg --------------------------------------------------------------

// The GPU decoder (FFmpeg's -hwaccel) each video's alignment reads may use;
// none: software.
struct AlignmentDecoders {
    std::optional<std::string> reference;
    std::optional<std::string> test;
};

// The decoders alignment_decoders gives only to videos larger than this
// (1280x720 in pixels; a Mac's VideoToolbox: larger than
// videotoolbox_read_pixels). Whole reads, lone, 8 P-cores of a 285K, software
// against an RTX 5090 (cuda) and the 285K's Intel GPU (d3d11va): 480p 0.19 s
// against 0.39 and 0.45 s; 720p 0.50 against 0.52 and 0.62 s; 1080p 1.01
// against 0.71 and 0.88 s. Below 1080p the GPU decoder's start-up costs more
// than it saves.
inline constexpr long long gpu_read_pixels = 1280LL * 720LL;

// A pair's two videos share one GPU decoder (a typical PC has one). Where
// either is no larger than this (1920x1080), only one of them is read on it
// (alignment_decoders). A 1080p pair's whole reads, both side by side: on an
// RTX 3070 with an i7-10700, software 1.54 s, both on the GPU 1.70 s (10 %
// slower), one on it 1.45 s (6 % faster); on a 285K's Intel GPU, software
// 1.89 s, both on it 1.71 s, the reference (H.264 at 19 Mb/s) on it 1.39 s.
// A 4K HEVC pair, both on the 3070's decoder: 25 % faster than software.
inline constexpr long long shared_decoder_pixels = 1920LL * 1080LL;

// The size a video must exceed for a Mac's VideoToolbox to read it
// (1920x1080 in pixels): on an M1 Pro, a 1080p 8-bit pair (H.264 and HEVC)
// was slower with it (1.79 s against 1.09 s): VideoToolbox decodes 8-bit
// 1080p at 145-290 pictures a second there, the CPU's cores at 350-565.
inline constexpr long long videotoolbox_read_pixels = 1920LL * 1080LL;

// The decoders of a pair's alignment reads: pick_decode's for each video
// (every rule of exact decoding applies; on a Mac, a video deeper than 8 bits
// only: MacGpuDecoding::deep), Intel's QSV replaced by D3D11VA
// (seek_safe_decoder: the reads start from seeks), kept where it is NVIDIA's
// (cuda), D3D11VA (Intel's and AMD's) or a Mac's (videotoolbox) and the video
// is large enough (gpu_read_pixels, videotoolbox_read_pixels). Where both get
// one and either is no larger than shared_decoder_pixels, only the video
// costlier to decode in software keeps it: the one with more pixels, then the
// higher bitrate, then the reference. The frames are downloaded and scaled on
// the CPU as in software: the same fingerprints, byte for byte (NVIDIA's,
// Intel's D3D11VA and Apple's decoders, also from a seek into an open-GOP HEVC
// film). On an M1 Pro, a 4K 10-bit HEVC film's two reads from a seek took
// 4.5 s with VideoToolbox against 16.6 s in software, with a tenth of the CPU
// (a 4K 8-bit pair, not measured, is decoded in software as on the libvmaf
// routes). vml-cli align on 8 P-cores of a 285K, software against its Intel
// GPU: a 4K HEVC 10-bit pair 16.0 s against 13.8 s; a 4K pair whose other
// video is 10-bit H.264 (which Intel's does not decode) 16.2 s against
// 18.0 s, slower but with a quarter of the CPU for the HEVC video's reads:
// kept on the GPU, as asked for. AMD's decoder is not measured yet (the same
// FFmpeg route as Intel's; a failed read is redone in software). A video
// whose size changes is decoded in software (plan_hardware_decoding).
AlignmentDecoders alignment_decoders(const DecodingCapabilities& capabilities, GpuVendor vendor,
                                     const VideoInfo& reference, const VideoInfo& test);

// A FingerprintSpansReader decoding with `ffmpeg`, each video cropped by its
// crop (none: the whole frame). A run read from partway in seeks only where
// the file proves its pictures' numbers (ffmpeg_range_seek, which reads with
// `ffprobe`); the runs it cannot seek to are decoded in one pass from the
// start, the frames between them dropped by number. A read FFmpeg ends with
// an error is not taken as the video's end. Throws std::runtime_error where
// FFmpeg fails with nothing read, Cancelled (each read by the token it is
// given: align_with stops one chain's reads when the other fails).
//
// With `whole_reads` false (Settings' "Align by reading whole videos where
// needed" off), a run it cannot seek to, and that starts where a seek would
// pay (seek_is_worthwhile: past a video's first half minute), is not decoded:
// WholeReadNeeded is thrown before anything of that video is read for it.
//
// A video with a decoder in `decoders` is decoded with it; a GPU read that
// fails (an error, or no frame) is read again in software, and that video's
// reads stay in software from then on.
FingerprintSpansReader ffmpeg_fingerprints(const std::string& ffmpeg, const std::string& ffprobe,
                                      const VideoInfo& reference, const VideoInfo& test,
                                      const std::optional<CropBox>& reference_crop,
                                      const std::optional<CropBox>& test_crop, bool whole_reads = true,
                                      const AlignmentDecoders& decoders = {});

// A pair that lining up would read from a video's start to a part well into
// it, with such reads turned off (ffmpeg_fingerprints' whole_reads). Its
// text names the video that can't be read from the middle.
class WholeReadNeeded : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

// align_with by FFmpeg (lengths_alone_differ is the caller's). The confirming
// PSNR is at the test's cropped shape. `whole_reads` as ffmpeg_fingerprints':
// false throws WholeReadNeeded where a video would be decoded from its start.
// `decoders` as ffmpeg_fingerprints'.
Alignment align_pair(const std::string& ffmpeg, const std::string& ffprobe, const VideoInfo& reference,
                     const VideoInfo& test, const std::optional<CropBox>& reference_crop,
                     const std::optional<CropBox>& test_crop, const AlignmentOptions& options,
                     const CancelToken& cancel, bool whole_reads,
                     const std::function<void(const std::string&)>& say = {},
                     const std::function<void(double)>& progress = {}, long long center = 0,
                     const AlignmentDecoders& decoders = {});

// JSON --------------------------------------------------------------------

// The alignment as JSON (the align command's "alignment", compare's, the
// saved result's), with its plain message.
nlohmann::ordered_json alignment_json(const Alignment& alignment);
// Read back; nothing where it is not one.
std::optional<Alignment> alignment_from_json(const nlohmann::json& json);

// The saved result -----------------------------------------------------------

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
