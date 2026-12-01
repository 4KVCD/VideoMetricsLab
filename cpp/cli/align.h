// The align command: whether a test video lines up with its reference, by
// content (pair_alignment.h), as compare --align auto checks a pair whose
// lengths differ.
#pragma once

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
// videos, the black bars, the range compared where they line up from the
// start, and the alignment, with whether it was read from the saved results.
nlohmann::ordered_json align_document(const VideoInfo& reference, const VideoInfo& test, const std::string& black_bars,
                                      const PairAlignment& found);

// The alignment as the command prints it: what was found, the windows tried,
// the PSNR checks and the frames.
std::string alignment_text(const Alignment& alignment);

}  // namespace vml::cli
