// Stable machine-readable error, metric-status, and note codes emitted in CLI
// JSON output (documented in docs/RESULTS_JSON.md). Codes are never renamed or
// repurposed; core metric-outcome codes live in run_record.h.
#pragma once

#include "vml/run_record.h"

namespace vml::cli::codes {

// Video/input/run failure codes (`error_code`).
inline constexpr const char* no_match = "no_match";      // Glob pattern matched no files.
inline constexpr const char* unreadable = "unreadable";  // FFmpeg/ffprobe could not read the video.
inline constexpr const char* no_metric = "no_metric";    // None of the requested metrics apply to this video.
// Mismatched duration aligned by content (note) vs failed to align from start (error).
inline constexpr const char* aligned_by_content = "aligned_by_content";
inline constexpr const char* not_aligned = "not_aligned";
inline constexpr const char* not_comparable = "not_comparable";  // Pair cannot be compared (e.g. mismatched lengths).
inline constexpr const char* run_failed = "run_failed";          // Whole-run failure not covered by a narrower code.
// Whole-run failure due to truncated stream or in-process decoder failure (FailureCause).
inline constexpr const char* cut_short = "cut_short";
inline constexpr const char* decode_failed = "decode_failed";
inline constexpr const char* timed_out = "timed_out";                    // Stopped by --video-timeout (also per-metric).
inline constexpr const char* reference_unreadable = "reference_unreadable";
inline constexpr const char* no_test_video = "no_test_video";            // Batch reference had no test video other than itself.
inline constexpr const char* batch_unreadable = "batch_unreadable";      // --batch CSV could not be read.
inline constexpr const char* list_unreadable = "list_unreadable";        // --list file could not be read or is invalid.
inline constexpr const char* settings_unreadable = "settings_unreadable";  // --settings file could not be read.
inline constexpr const char* no_packets = "no_packets";                  // `bitrate`: raw YUV has no encoded packets.
// `bdrate` input/overlap failures.
inline constexpr const char* rates_unreadable = "rates_unreadable";
inline constexpr const char* no_common_metric = "no_common_metric";
inline constexpr const char* no_common_sequence = "no_common_sequence";
// `target` and `diff` input failures.
inline constexpr const char* no_metric_scores = "no_metric_scores";
inline constexpr const char* no_sequence = "no_sequence";
inline constexpr const char* run_unreadable = "run_unreadable";

// CLI-level reasons a metric was skipped (`failed_metric_codes`, `metric_status`).
inline constexpr const char* needs_every_frame = "needs_every_frame";            // CVVDP with --subsample > 1.
inline constexpr const char* no_gpu = "no_gpu";                                  // GPU-only metric with no usable GPU.
inline constexpr const char* hdr_vmaf_colours = "hdr_vmaf_colours";              // HDR VMAF on non-PQ (non-HDR10) input.
inline constexpr const char* hdr_vmaf_resolution_test = "hdr_vmaf_resolution_test";  // HDR VMAF disabled in resolution test.

// Informational/warning note codes (`note_codes`).
inline constexpr const char* gpu_fallback = "gpu_fallback";              // GPU metric fell back to CPU or secondary engine.
// In-process decoder failed/declined and pass fell back to another decoder (fallback_note_code).
inline constexpr const char* decoder_fallback = "decoder_fallback";
// Withdrawn score file could not be deleted from disk (e.g. locked by another process).
inline constexpr const char* wrong_scores_saved = "wrong_scores_saved";
inline constexpr const char* metric_left_out = "metric_left_out";        // Default metric omitted as inapplicable.
inline constexpr const char* not_applicable = not_applicable_code;       // Metric does not apply to this pair.
inline constexpr const char* colours_taken = "colours_taken";            // Video inherited color tags from its partner.
inline constexpr const char* colours_guessed = "colours_guessed";        // Video color tags were inferred.
inline constexpr const char* film_grain_unknown = "film_grain_unknown";
inline constexpr const char* film_grain_left_out = "film_grain_left_out";
inline constexpr const char* sdr_display = "sdr_display";                // HDR video scored with CVVDP on an SDR display.
inline constexpr const char* near_miss_crop = "near_miss_crop";          // Nearly identical crops scaled to match.
inline constexpr const char* shifted_crop = "shifted_crop";              // Encode cropped a few lines off the picture.
inline constexpr const char* frame_counts = "frame_counts";              // Fewer frames scored than expected.
inline constexpr const char* long_cpu_run = "long_cpu_run";              // Long CPU SSIMULACRA2/Butteraugli run warning.
inline constexpr const char* resolution_test_width = "resolution_test_width";  // Scored at a resolution-test width.
inline constexpr const char* bitrate_unreadable = "bitrate_unreadable";  // Bitrate statistics could not be read.

}  // namespace vml::cli::codes
