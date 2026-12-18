// The `align` subcommand: checks content alignment between a test video and
// its reference (pair_alignment.h), matching `compare --align on`.
#pragma once

#include <optional>
#include <string>

#include "arguments.h"
#include "common.h"
#include "vml/pair_alignment.h"
#include "vml/video.h"

namespace vml::cli {

// Runs `align` and returns the CLI exit code: 0 if aligned from frame 0,
// 1 if offset/drifting/uncertain/no match/error/write failure, 2 for usage
// errors, 4 if a video cannot be read.
int align(const AlignArguments& arguments, const ChosenSettings& chosen);

// Builds the `--json` output document (docs/schemas/align.schema.json) with
// video metadata, black-bar mode, compared range/leads (when aligned), and
// alignment details including whether the result came from saved cache.
nlohmann::ordered_json align_document(const VideoInfo& reference, const VideoInfo& test, CropMode black_bars,
                                      const PairAlignment& found);

// Formats the human-readable alignment report (verdict, effective range/lead
// for `compare --align on`, tested windows, PSNR checks, and frame details).
// When `unchecked` is set, the pair's durations match within tolerance so
// `compare` would skip alignment checking; `*unchecked` holds the CLI flags
// needed to score the detected alignment instead (or empty if identical).
std::string alignment_text(const PairAlignment& found, const std::optional<std::string>& unchecked = std::nullopt);

// Returns a CLI hint for specifying a reference lead (e.g. " On the command
// line: --source-lead 8:00, say.") when alignment asks for one, else empty.
std::string lead_hint(const Alignment& found);

// For pairs whose lengths match within tolerance (skipped by `compare --align on`),
// returns CLI flags to score the detected alignment (e.g. "--test-lead 3 ..."
// or "--frames 0-1199 ..."), or empty if aligned from frame 0 in full. Clears
// `found`'s range since `compare --align on` would not apply one.
std::string unchecked_options(PairAlignment& found);

}  // namespace vml::cli
