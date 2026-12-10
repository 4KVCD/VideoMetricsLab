// What the files of alignment.h, alignment_reader.h and aligner.h share. Private to
// vml_core: in a namespace of its own, so that no name here meets another file's own
// helper of the same name.
#pragma once

#include <functional>
#include <optional>
#include <string>

#include "vml/alignment.h"
#include "vml/alignment_reader.h"
#include "vml/app_log.h"
#include "vml/time_format.h"

namespace vml::alignment_parts {

inline const app_log::Logger logger("vml.content_alignment");

inline std::string time_text(long long frame, double fps) {
    return fps > 0 ? format_hms(static_cast<double>(frame) / fps) : std::to_string(frame);
}

inline bool trusted(const WindowMatch& match) { return match.verdict == WindowMatch::Verdict::trusted; }

// alignment_matching.cpp: frames of a read as a read of them alone gives them.
std::optional<Fingerprints> cut_frames(const Fingerprints& whole, long long first, long long end,
                                       const std::function<bool(const Fingerprints&)>& enough = nullptr);

}  // namespace vml::alignment_parts
