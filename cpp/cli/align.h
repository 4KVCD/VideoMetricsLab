// The align command: whether a test video lines up with its reference, by
// content (pair_alignment.h), as compare --align auto checks a pair whose
// lengths differ.
#pragma once

#include <optional>
#include <string>

#include "arguments.h"
#include "common.h"
#include "vml/content_alignment.h"
#include "vml/pair_alignment.h"
#include "vml/video.h"

namespace vml::cli {

// Runs the align command; returns the exit code: 0 they line up from the
// start, 1 anything else (offset, drift, not sure, no match), the check
// failed or a file was not written, 2 a wrong command, 4 a video not read.
int align(const AlignArguments& arguments, const ChosenSettings& chosen);

// The command's --json document (docs/schemas/align.schema.json): the two
// videos, the black bars, the range compared and each video's lead where they
// line up (from the start or at an offset), and the alignment, with whether it was read from the saved results.
nlohmann::ordered_json align_document(const VideoInfo& reference, const VideoInfo& test, const std::string& black_bars,
                                      const PairAlignment& found);

// The alignment as the command prints it: what was found, what compare
// --align auto would compare (the range and lead), the windows tried, the PSNR
// checks and the frames.
// `unchecked`: the pair's lengths match within the tolerance, so compare
// pairs it from the start, unchecked; the leads found, which would score it.
std::string alignment_text(const PairAlignment& found, const std::optional<AlignmentLeads>& unchecked = std::nullopt);

}  // namespace vml::cli
