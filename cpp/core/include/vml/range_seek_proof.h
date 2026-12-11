// Whether a range late in a video may be read from a seek (range_seek.h): the
// proofs that a file's pictures have the numbers their timestamps give.
#pragma once

#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "vml/cancel.h"
#include "vml/decode_plan.h"
#include "vml/frame_range.h"
#include "vml/frame_sync.h"
#include "vml/platform/paths.h"
#include "vml/range_seek.h"
#include "vml/video.h"

namespace vml {

// How far a file's pictures must be proved to have the numbers their timestamps give.
enum class GridReach {
    whole_file,    // FFmpeg's graph, which cuts the range by time at both ends; and many seeks in one video
    to_the_range,  // a decoded stream, which pairs the pictures in the range by their order
};

// Plans a seek into `plan` where a range starting at picture `decode_start` is
// late enough and the file proves its pictures can be numbered from their
// timestamps (range_seek.h): HEVC, VVC or H.264 opening at a picture that needs
// none before it, or AV1 at a shown key frame (VP9's container keyframes may be
// hidden ones). Where the grain scored is H.274's or AFGS1's, the picture the
// seek lands on must bring a message of its own, which starts the grain anew
// as a decode from the start has it there (AV1's own grain always does). A file
// that states no count of pictures is read from its start to the range for
// that (PicturesBeforeRange), not through. The file's checks are done once a
// process. Throws Cancelled. VML_RANGE_SEEK=0 turns seeking off.
void plan_range_seek(DecodePlan& plan, const VideoInfo& info, long long decode_start, const std::string& ffmpeg,
                     const std::string& ffprobe, const CancelToken& cancel,
                     GridReach reach = GridReach::to_the_range);

// Whether a range starting at picture `decode_start` may be read from a seek at all:
// seeking is on, and the range is late enough.
bool range_may_seek(long long decode_start, Rational frame_rate);

// The seek for FFmpeg's decoding of `info`, under plan_range_seek's conditions, and
// not for a video whose pictures the app feeds FFmpeg from its start (grain_feed.h).
// FFmpeg's graph cannot check each picture as a seeked
// stream does (SeekRefused), so the file's proof and a run's count of pictures are
// the guards: a run that comes up short calls turn_off_range_seek and starts again.
std::optional<RangeSeek> ffmpeg_range_seek(const VideoInfo& info, long long decode_start, const std::string& ffmpeg,
                                           const std::string& ffprobe, const CancelToken& cancel);

// plan_range_seek for a pass's two `plans`: the test video's, then the
// source's, each where its own frames of `range` start (moved by the leads:
// frame_range.h's video_frames).
void plan_pair_seek(std::vector<DecodePlan>& plans, const VideoInfo& test, const VideoInfo& source,
                    const FrameRange& range, const std::string& ffmpeg, const std::string& ffprobe,
                    const CancelToken& cancel);

// A file as its range-seek proofs read it: as it was, by the codec and frame rate they number its pictures with.
struct RangeProofFile {
    std::filesystem::path path;
    platform::FileStamp stamp;
    std::string codec;
    Rational frame_rate;
};
// Whether a file's pictures were proved to have the numbers their timestamps give (find_range_seek): read through
// (whole_file) or up to picture `proof_of` (whole_file: whether counting its packets paid, which the proof depends
// on); the first shown picture's timestamp and the time base where they were.
struct GridProof {
    RangeProofFile file;
    bool whole_file = false;
    long long proof_of = 0;
    std::optional<std::pair<long long, Rational>> grid;
};
// Whether a seek for a range from picture `decode_start` lands where it may: none where it does, else why not, as
// the log says it; and where it does, the film grain messages its access unit carries (film_grain_detect.h's
// kinds), which each pass checks against the grain it scores with.
struct LandingProof {
    RangeProofFile file;
    long long decode_start = 0;
    std::optional<std::string> refusal;
    unsigned grain = 0;
    double seconds = 0;    // the aim that landed
    long long landed = 0;  // the picture it landed on
};
// A process's range-seek proofs of some files, as they go from one of a run's processes to another, so that each
// file is proved once a run and not again in every pass.
struct RangeProofs {
    std::vector<GridProof> grids;
    std::vector<LandingProof> landings;
};
// This process's proofs of `files`: made here, or handed to it.
RangeProofs range_proofs_of(const std::vector<std::filesystem::path>& files);
// Proofs another process of the run made, kept as this process's own.
void note_range_proofs(const RangeProofs& proofs);

// Starts proving a ranged job's seeks in this process as the job starts, beside its black-bar detection, so that
// its passes' processes need not: each video up to the first frame its `ranges` compare (which answers every
// pass's decode start before it), and the landing for each range's decode start. Nothing for a video that would
// not seek (find_range_seek's codecs and its shortest seek, a raw stream, film grain that carries over). A pass
// waits for them (wait_range_proofs_ahead) and hands them to its process (run_isolated).
void prove_range_seeks_ahead(const VideoInfo& source, const VideoInfo& distorted, const std::vector<FrameRange>& ranges,
                             const std::string& ffmpeg, const std::string& ffprobe, const CancelToken& cancel);
// Waits until the proofs started ahead for `files`, if any, are done. Throws Cancelled.
void wait_range_proofs_ahead(const std::vector<std::filesystem::path>& files, const CancelToken& cancel);

}  // namespace vml
