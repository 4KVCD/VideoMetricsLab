// Which part of the test video a result's scores are of, that part's bitrate, and
// why a scored video has no rate to go with its scores. For BD-rates
// (rate_table.h), and for a run, which reads the part's bitrate as a video ends.
#pragma once

#include <optional>
#include <string>
#include <utility>

#include "vml/bitrate.h"
#include "vml/results.h"

namespace vml {

// Why a scored video gives no encode (rate_encode), or none where it gives
// one. Both programs say it, each video's reason as rate_refusal_reason
// words it: the window translated, grouped by reason (the BD-rate tab's
// note), the command line as it is (compare --scores-csv, bdrate's run
// files).
enum class RateRefusal {
    none,
    resolution_test,  // its test video is the reference resized, with no file or bitrate of its own
    range,            // scored over part of its length (scored_test_frames), that part's bitrate not read (yet), or 0
    no_bitrate,       // its test video's bitrate is not known
};
RateRefusal rate_refusal(const ComparisonResult& result);

// Whether scores of a range are of the whole test video all the same: from
// its first frame to its last, within durations_match's tolerance (KI-28: a
// pair lined up by content whose common length is the shorter test video's
// whole length). Its bitrate, the whole file's, then goes with them, and
// rate_refusal takes them as the whole video's. Scores with no range are too.
bool scores_cover_whole_test(const ComparisonResult& result);
// The same of one metric's scores: CVVDP's whole seconds of the test video
// (cvvdp_seconds) count as all of it, as in a run with no range.
bool metric_covers_whole_test(const ComparisonResult& result, const std::string& key);

// `refusal`'s reason, of one video, as the command line says it after the
// video's name ("crf20.mkv: not in the scores file: " + this); empty for
// none. The window's note says the same in its own sentence.
std::string rate_refusal_reason(RateRefusal refusal);

// The bits per second that go with `result`'s scores: its test video's bitrate,
// which is of the whole file, or for scores of a part of it that part's
// (ComparisonResult::scored_bit_rate); 0 where they have none (rate_refusal:
// a part whose bitrate was not read, no file of its own, a bitrate not known).
long long rate_of_scores(const ComparisonResult& result);

// The test video's own frames, [first, end), that `result`'s scores are of
// where they are of a part of it (KI-31): a range's frames (its frame
// metrics', else CVVDP's whole seconds), moved on by the test video's lead;
// an end of the test video's frames for a range to the end. Nothing where
// they are of the whole test video (scores_cover_whole_test, no lead), or of
// a resolution test.
std::optional<std::pair<long long, long long>> scored_test_frames(const ComparisonResult& result);
// The same, a resolution test's too: whether the scores are of all of the
// test video (the results JSON's "whole_file"), whatever BD-rate rates.
std::optional<std::pair<long long, long long>> frames_scored_of_test(const ComparisonResult& result);

// The bits per second of the video packets of frames [first, end) (in
// presentation order, counted from 0, as scoring counts them: every frame
// decoded, whatever its time) of a stream read as the Bitrate Viewer reads
// it: their bytes over their length, from the first frame's time to the
// next frame's (the last frame of the stream lasting 1/fps at a known rate,
// else its duration: a container's durations may be rounded, its times
// once over a part). Nothing where the stream has none of them.
// Without `first_frame_time`, `data` is the whole stream: each packet is the
// frame of its place in presentation order, the packets a file hides before
// its first frame (an MP4 cut by stream copy) left out, so a variable frame
// rate counts right. With it, `data` is some of the stream's packets: each
// is the frame its time is at (fps), counted from that time.
std::optional<long long> part_bit_rate(const BitrateData& data, long long first, long long end, double fps = 0,
                                       std::optional<double> first_frame_time = std::nullopt);

// How many of `data`'s packets (some of the stream's: part_bit_rate with
// `first_frame_time`) are at the times of frames [first, end) at `fps`:
// fewer or more than end - first where frames were dropped or added there
// (a variable frame rate), whose frames only the whole stream can number.
long long frames_at_times(const BitrateData& data, long long first, long long end, double fps,
                          double first_frame_time);

// The time of the first frame a stream shows, from its first packets: the
// first at 0 or after where some come before (a file's hidden packets have
// negative times), else the first.
double first_frame_time(const BitrateData& data);

}  // namespace vml
