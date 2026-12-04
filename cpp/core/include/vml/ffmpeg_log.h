// FFmpeg's and ffprobe's log as a run reports it: without what differs from
// one run of the same videos to the next.
#pragma once

#include <cstddef>
#include <string>
#include <string_view>

namespace vml {

// A line of FFmpeg's log with each context before it named without its
// address ("[data @ 00000272b96cd040] " becomes "[data] "): the address
// differs from run to run, the name says which part of FFmpeg spoke.
std::string without_log_addresses(std::string_view line);

// FFmpeg's or ffprobe's output `text`, every line's contexts without their
// addresses (without_log_addresses), without FFmpeg's last progress line
// ("frame=... speed=...", its figures the run's), and the app's pipe names
// without their process and random part (platform::without_pipe_ids): as it
// goes into what a run reports, which two runs of the same videos must give
// alike.
std::string repeatable_ffmpeg_text(std::string_view text);

}  // namespace vml
