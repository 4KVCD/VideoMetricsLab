// Shared content-alignment orchestration for GUI and CLI (KI-28): loads cached
// alignment when available, otherwise runs content_alignment.h, saves the
// result, and computes the common frame range and leads.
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
    CropChoice crops;  // Black-bar crop choice matching the comparison run.
    std::string scale_algorithm;
    // Cache root containing the alignment store (alignment_store_folder).
    std::filesystem::path saved_folder;
    bool read_saved = true;
    bool save = true;
    // Maps to Settings "Align by reading whole videos where needed" / CLI
    // `--align-whole-video`. When false, non-seekable codecs throw
    // WholeReadNeeded without saving; cached results are still reused.
    bool whole_reads = true;
    // Approximate test-minus-reference offset (from a time-based Lead) to search
    // around frame by frame. When unset, searches near frame 0 (and scans
    // reference keyframes for short clips via find_in_reference).
    std::optional<long long> center;
    AlignmentOptions options;
    // GPU decode preferences matching the comparison run (alignment_decoders).
    bool gpu_decode = false;
    GpuVendor gpu_vendor = GpuVendor::automatic;
};

struct PairAlignment {
    Alignment alignment;
    bool from_saved = false;  // Loaded from cache rather than freshly computed.
    // Common frame range after applying `leads` (set for aligned/offset;
    // uncertain pairs with common_length_safe leave this unset for prompting).
    std::optional<ComparedRange> common;
    std::string message;  // Plain-language summary from alignment_message.
    Leads leads;          // Per-video frame leads (both 0 for aligned).
};

// Returns true if a pair needs automatic content alignment (durations differ
// with matching CFR, no explicit range, and not a resolution test).
bool needs_alignment_check(const VideoInfo& reference, const VideoInfo& test, const ComparedRange& range,
                           bool resolution_test);

// Formats the initial progress notice when content alignment starts.
std::string alignment_check_note(const VideoInfo& reference, const VideoInfo& test);

// Returns cached alignment or runs and caches a new check (detecting black bars
// as configured). Throws Cancelled, WholeReadNeeded (when `whole_reads` is
// false), or std::runtime_error on FFmpeg failure (nothing is saved on error).
PairAlignment check_pair_alignment(const PairAlignmentRequest& request, const CancelToken& cancel,
                                   const std::function<void(const std::string&)>& say = {},
                                   const std::function<void(double)>& progress = {});

}  // namespace vml
