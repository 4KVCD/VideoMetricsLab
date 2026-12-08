// A pair whose lengths differ, lined up by content (content_alignment.h) by
// one set of rules for the window and the command line (KI-28, step 1): the
// saved result where there is one, else the check made and saved; what it
// found, said plainly; and, where the two line up from their start, the range
// of frames that scores their common length.
#pragma once

#include <filesystem>
#include <functional>
#include <optional>
#include <string>

#include "vml/cancel.h"
#include "vml/compared_range.h"
#include "vml/content_alignment.h"
#include "vml/video.h"

namespace vml {

struct PairAlignmentRequest {
    std::string ffmpeg;
    std::string ffprobe;
    VideoInfo reference;
    VideoInfo test;
    CropChoice crops;  // the pair's black bars, as its run cuts them
    std::string scale_algorithm;
    // The saved scores' folder, whose alignment folder keeps the result
    // (alignment_store_folder); read and written as the saved scores are.
    std::filesystem::path saved_folder;
    bool read_saved = true;
    bool save = true;
    // Settings' "Align by reading whole videos where needed" (the command
    // line's --align-whole-video): off, a pair whose videos can't be read
    // from the middle isn't lined up (WholeReadNeeded), and nothing is saved.
    // A result saved before is still taken: it costs no read.
    bool whole_reads = true;
    // Where the test starts in the reference, as given roughly (a lead typed as a time): the offset (test
    // minus reference) the search is centred on, refined there frame by frame. None: the search starts at
    // 0, and a test far shorter than the reference that isn't found near its start is looked for in the
    // whole reference (find_in_reference), where whole_reads allows reading it whole.
    std::optional<long long> center;
    AlignmentOptions options;
    // Settings' GPU decoding and GPU maker, as the pair's run takes them: the
    // alignment's reads of a video larger than 1080p decode on an NVIDIA GPU
    // where it decodes it exactly (alignment_decoders).
    bool gpu_decode = false;
    GpuVendor gpu_vendor = GpuVendor::automatic;
};

struct PairAlignment {
    Alignment alignment;
    bool from_saved = false;  // read back, not checked now
    // The range that scores the common length, counted after `leads`: aligned
    // and offset (aligned_range). (Uncertain and common_length_safe: offered,
    // not taken; common_length_range.)
    std::optional<ComparedRange> common;
    std::string message;  // alignment_message
    // Each video's lead, with `common`: both 0 for aligned (alignment_leads).
    AlignmentLeads leads;
    // Found by searching the whole reference (find_in_reference), not near its start or a given place.
    bool searched_whole = false;
    // Not found near the start, and far shorter than the reference: it may be a part of it from further in,
    // which wasn't searched for, whole reads being off (PairAlignmentRequest::whole_reads).
    bool whole_search_off = false;
};

// Whether a pair gets an alignment check before a run of its whole lengths
// (lengths_alone_differ, with no range of its own and no resolution test).
bool needs_alignment_check(const VideoInfo& reference, const VideoInfo& test, const ComparedRange& range,
                           bool resolution_test);

// What is said as the check starts: "Its length (0:00:12.000) differs from
// the reference's (0:00:13.000): checking how they line up, by their content."
std::string alignment_check_note(const VideoInfo& reference, const VideoInfo& test);

// Lines the pair up: the saved result, or a check (its black bars found as
// its run finds them, else none), saved once made. `say` and `progress` as
// align_pair's. Throws Cancelled, WholeReadNeeded (request.whole_reads off),
// and std::runtime_error where FFmpeg fails (nothing is saved then).
PairAlignment check_pair_alignment(const PairAlignmentRequest& request, const CancelToken& cancel,
                                   const std::function<void(const std::string&)>& say = {},
                                   const std::function<void(double)>& progress = {});

// The saved result alone (no check made); nothing where none is saved.
std::optional<PairAlignment> saved_pair_alignment(const PairAlignmentRequest& request);

}  // namespace vml
