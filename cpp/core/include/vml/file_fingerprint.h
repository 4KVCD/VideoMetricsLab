// Recognising a video file by what it holds rather than where it is, for
// the saved scores (metric_cache.h): a file renamed, moved or copied, and a
// reference remuxed into another container, keep their saved scores.
//
// Three fingerprints, cheapest first:
// - sampled_file_hash: the file's size and bytes from its start, its end
//   and evenly between (a few megabytes read, whatever the file's size).
//   The same file wherever it is; a change to the bytes it reads (a remux,
//   a tag edit in its header) makes another, but a change between its
//   samples does not (a copy damaged in its middle, a frame patched in
//   place, the size kept): the saved scores take a file found by it at
//   another path or time only where its whole stream is the one recorded,
//   or, with none (or streams not read), where its size and time are those
//   saved (2 s apart at most: same_size_and_time). A change in place gives
//   the file a new time unless the tool that made it set the old one back;
//   with no stream to read, a damaged copy that kept the time still passes.
// - video_fingerprint: the first video stream as the app reads and decodes
//   it, whatever container holds it: its codec, picture size, pixel
//   format, frame rate, colour as read and length in whole seconds, and a
//   digest of five decoded pictures spread through it. A remux of the same
//   stream into MKV or MP4, with any other tracks, gives the same one. So
//   does another stream whose five pictures are the same (a lossless or
//   intra master exported again with other frames changed): a first check
//   only, which the stream fingerprint confirms. About a second or two: it
//   decodes a few pictures.
// - stream_fingerprint: the video's coded pictures (video_stream: never a
//   cover listed before it, as up to 3.1.1: forget_cover_streams), byte for
//   byte, whatever holds them: a raw stream (.264, .265, .266, .obu), MKV
//   or MP4. Only the units that carry pictures are hashed (H.264, HEVC and
//   VVC's VCL NAL units, in Annex B form; AV1's frame, frame header and
//   tile group OBUs), so that the parameter sets, SEI and temporal
//   delimiters a container moves, rewrites or drops change nothing; the
//   colour it is read with (the stream's tags, or its container's) is
//   added, as it changes the scores of the metrics that convert to RGB. Only
//   the pictures shown are hashed: an MP4 cut with an edit list keeps the
//   packets before its first picture shown, which a remux to MKV or a raw
//   stream shows, so the two are different videos. Any re-encode, of any
//   part, makes another. It reads the whole stream; its first packets alone
//   make a cheap first check.
#pragma once

#include <filesystem>
#include <functional>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "vml/cancel.h"
#include "vml/video.h"

namespace vml {

// The sampled file hash, or nothing when the file cannot be read.
std::optional<std::string> sampled_file_hash(const std::filesystem::path& file);

// The times (seconds from the stream's start) of the pictures
// video_fingerprint decodes: five, at a sixth of the length apart (the
// length in whole seconds, so that a container's rounding moves none), each
// in the middle of its picture's time, so that a container's millisecond
// rounding of timestamps lands on the same picture.
std::vector<double> fingerprint_times(double duration, double fps);

// The video fingerprint of `file`, read with `info` (probe_video's) and
// decoded by `ffmpeg`; nothing when it cannot be decoded or is cancelled.
std::optional<std::string> video_fingerprint(const std::filesystem::path& file, const VideoInfo& info,
                                             const std::string& ffmpeg, const CancelToken& cancel = {});

// The stream fingerprint of `file`, whose first video stream `info`
// describes (probe_video's: its codec, and the colour it is read with), read
// by `ffmpeg`: of its first `packets` packets, or of all of them for 0. Nothing when it cannot be read or is
// cancelled; empty for raw pictures (rawvideo: a .yuv or .y4m file), which
// have no coded stream to know them by. A codec other than H.264, HEVC, VVC and AV1 has its
// packets hashed as they are: the same in every container that keeps them
// so.
std::optional<std::string> stream_fingerprint(const std::filesystem::path& file, const VideoInfo& info,
                                              const std::string& ffmpeg, int packets = 0,
                                              const CancelToken& cancel = {});

// What stream_fingerprint hashes, in which form: a stream recorded with
// another (a saved comparison's identity.json) is read again, and never
// matched. 2: the packets an edit list leaves out are left out; 3: with the
// colour the stream is read with; 4: with the picture's size and pixel
// aspect ratio as read.
constexpr int stream_fingerprint_format = 4;

// The SHA-256 of no bytes: the command's where its filters kept nothing of
// what it read (a cover read as AV1), which knows no video.
inline constexpr std::string_view digest_of_nothing =
    "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855";

// The stream fingerprint of a stream whose pictures hash to `digest` (the
// command's SHA-256), `info` its video's (codec and colour as read).
std::string stream_fingerprint_of(const std::string& digest, const VideoInfo& info, int packets);

// FFmpeg's command that stream_fingerprint runs.
std::vector<std::string> stream_fingerprint_command(const std::filesystem::path& file, const std::string& codec,
                                                    const std::string& ffmpeg, int packets);

// A stream fingerprinter for the saved scores (set_stream_fingerprinter):
// each file probed by `ffprobe` and read with `ffmpeg`; nothing for one that
// cannot be read.
std::function<std::optional<std::string>(const std::filesystem::path&, int, const CancelToken&)>
stream_fingerprinter_using(std::string ffmpeg, std::string ffprobe);

// A fingerprinter for the saved scores (set_video_fingerprinter): each file
// probed by `ffprobe` and fingerprinted with `ffmpeg`; nothing for one that
// cannot be read.
std::function<std::optional<std::string>(const std::filesystem::path&, const CancelToken&)>
fingerprinter_using(std::string ffmpeg, std::string ffprobe);

}  // namespace vml
