// Starting to decode near a range late in a video, instead of decoding and
// passing over every picture before it.
//
// A range's frames are counted from each video's first shown picture
// (frame_range.h), so a seek must give exactly those pictures with exactly those
// numbers. That is proved of a file before it is used: its pictures' timestamps
// must lie on a grid of its frame rate from the first to the last with none
// missing (plan_range_seek, gpu_frames.h), so a picture's number follows from its
// timestamp. A stream that then shows otherwise refuses (SeekRefused), before
// anything is scored, and the pass is made again without seeking.
#pragma once

#include <array>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "vml/frame_sync.h"

namespace vml {

// Where a stream of a ranged run starts reading, and how its pictures are numbered.
// The timestamps are the file's own (FFmpeg's -copyts): a picture's stays what it
// is in a run from the start.
struct RangeSeek {
    double start = 0;         // the seek, in seconds of the video
    long long first_pts = 0;  // the first shown picture's timestamp: picture number 0
    Rational time_base;
    Rational frame_rate;
    long long landed = 0;  // the number of the picture it lands on

    bool operator==(const RangeSeek&) const = default;
};

// Thrown by a seeked stream whose pictures are not what the seek promised, or
// which failed before reaching the range (the decoder's failure is then nested
// in it: std::rethrow_if_nested). Nothing has been scored yet: the pass is made
// again (turn_off_range_seek), never by the GPU decoding fallbacks, as a run
// cannot tell whether the decoder did anything wrong.
class SeekRefused : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

// Whether a range starting at `decode_start` is far enough into a video of this
// rate to be worth the checks a seek takes.
bool seek_is_worthwhile(long long decode_start, Rational frame_rate);

// Where to seek for that range, in seconds from the file's start as FFmpeg's -ss
// counts them (`start_offset`: VideoInfo's), in the order to try: at the range's
// first picture, as a player seeks (the demuxer lands on the keyframe at or
// before it); then two seconds earlier, for a demuxer whose landing there is
// refused. Where it lands is checked (landing_of), never assumed; an open GOP's
// leading pictures come before their keyframe, so before the range.
std::array<double, 2> seek_aims(double start_offset, long long decode_start, Rational frame_rate);

// Whether a file of `file_bytes` is cheap enough to read through to count its
// packets, against decoding the `decode_start` pictures before the range.
bool counting_packets_pays(long long file_bytes, long long decode_start);

// A picture's number, from its timestamp; -1 when it is off the grid.
long long picture_number_at(long long pts, long long first_pts, Rational time_base, Rational frame_rate);

// Whether `pictures` shown pictures fill the grid from the first timestamp to the last.
bool pictures_fill_grid(long long first_pts, long long last_pts, long long pictures, Rational time_base,
                        Rational frame_rate);

// The proof of a file without a stated count of pictures, for a stream that is
// decoded and handed out picture by picture (plan_range_seek): its pictures
// from its start to the range's first, `last`, have the numbers their
// timestamps give. Only those are read, not the whole file. Given the packets
// in decode order as the decoding reader gives them, it proves that the
// numbers 0 to `last` each come exactly once (so the picture numbered `last`
// is the one a decode from the start would number so), then reads on through
// the pictures that could still be shown before it. Within the range the
// stream pairs pictures by their order, as from the start; FFmpeg's graph,
// which cuts a range by time, needs the whole-file proof. The origin is the
// lowest timestamp of the first `origin_packets` packets, as that proof's.
class PicturesBeforeRange {
public:
    enum class Verdict { reading, proved, refuted };

    PicturesBeforeRange(long long last, Rational time_base, Rational frame_rate, int origin_packets);

    // The next packet: its timestamp, and whether it is a picture that will be
    // shown (a hidden one only counts towards the origin's packets).
    Verdict add(long long pts, bool shown);
    // The file ended: proved when every picture up to `last` came.
    Verdict end();

    long long origin() const { return origin_; }

private:
    // Pictures fed after one in decode order but shown before it: more than any
    // decoder reorders (16 at most in H.264, HEVC and VVC).
    static constexpr long long reorder_pictures = 64;

    void take_origin();
    Verdict number(long long pts);

    long long last_;
    Rational time_base_;
    Rational frame_rate_;
    int origin_packets_;
    int packets_ = 0;
    std::vector<long long> before_origin_;  // the first packets' shown timestamps, until the origin is known
    bool has_origin_ = false;
    long long origin_ = 0;
    std::vector<bool> seen_;     // numbers 0 to last
    long long complete_to_ = 0;  // every number below it has come
    long long shown_after_ = 0;  // pictures read since every number to `last` came
    Verdict verdict_ = Verdict::reading;
};

// FFmpeg's options before a video's -i, with its reading from the seek added: every
// picture after the place it lands on comes through, on the file's own timestamps
// (range_trim_filter then keeps the range's).
std::vector<std::string> with_seek(std::vector<std::string> input_options, const std::optional<RangeSeek>& seek);

// Where a filter cuts, in the file's seconds, to keep picture `number` and not the
// one before it: half a picture early, which a container's rounded timestamps
// cannot cross.
double seconds_before_picture(const RangeSeek& seek, long long number);

}  // namespace vml
