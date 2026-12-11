// The words of a running video (video_view.h), the same wherever it is shown. They are made from typed facts alone, so no
// text of the engine's can stand among them, and every one is in tests/reference/video_words.txt, for a person to read.
#pragma once

#include <cstddef>
#include <optional>
#include <string>
#include <vector>

#include "vml/run_status.h"
#include "vml/video_view.h"
#include "vml/wording.h"

namespace vml {

// A video's lines but for its name and bar:
//
//     38.2%   0:02:10 remaining
//     CPU metrics: PSNR, SSIM, XPSNR   52.0% (212.4 fps, 0:00:20 remaining)
//     GPU metrics 1–2 of 4: VMAF NEG, SSIMULACRA2   31.5% (158.9 fps, 0:00:41 remaining)
//     Decoder: Source: GPU, test video: GPU
//
// The numbers stand where a place makes its metrics in turns, not where all of them run side by side.
struct VideoWords {
    std::string percent;  // or, with its number of frames not known, "1,200 frames done"; empty: nothing scored yet
    std::string beside;   // the time left, or what happens; empty: not known
    std::vector<std::string> places;  // a line for the CPU and one for the GPU, as far as the video's metrics use them
    std::string decoder;              // empty: not known
    bool operator==(const VideoWords&) const = default;
};

// `source_only`: of a resolution test, which decodes the reference alone.
VideoWords video_words(const VideoView& view, bool source_only = false, const Wording& wording = english());

// The video `name` on one line of at most `width` characters, as the command line shows it. Where that is too narrow, the
// metrics' names, the places' times and the decoders are left out first, then the middle of the video's name, then the
// places' own figures.
std::string video_line(const std::string& name, const VideoView& view, std::size_t width, bool source_only = false);

// What was done instead where a GPU or a decoder failed, under a finished video's scores: "VMAF NEG: calculated on the CPU
// because of a GPU error (device lost)". Its reason in brackets is as `backup` has it: the window translates it first.
std::string backup_words(const BackupUsed& backup, const Wording& wording = english());

}  // namespace vml
