// A video stream's packets read with ffprobe, and its bitrate graphs: per
// frame, per second and per group of pictures. A port of
// vmaf_app/core/bitrate.py.
//
// Only the first video stream is read. Audio, subtitles and the container's
// own bytes are left out on purpose: the Bitrate tab shows how the encoded
// video spends its bits, not how large the whole file is.
#pragma once

#include <filesystem>
#include <functional>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <nlohmann/json.hpp>

#include "vml/cancel.h"
#include "vml/video.h"

namespace vml {

// The video's packets could not be read; the message says why.
class BitrateError : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

// A video's average, lowest and highest bitrate, in kb/s (the lowest and
// highest per second).
struct BitrateSummary {
    double average_kbps = 0;
    double minimum_kbps = 0;
    double maximum_kbps = 0;
};

// A video stream's packets in presentation order: each one's time and
// duration in seconds, its size in bytes, and whether it is a keyframe.
// Made by bitrate_data, which works the summary out once: the table asks
// for it on every refresh, for every row.
struct BitrateData {
    std::filesystem::path path;
    std::vector<double> times;
    std::vector<double> durations;
    std::vector<long long> sizes;
    std::vector<bool> keyframes;
    BitrateSummary summary;

    long long frame_count() const { return static_cast<long long>(times.size()); }
    // The first packet's time.
    double start_time() const;
    // When the last packet ends.
    double end_time() const;
    // The stream's length.
    double duration() const;
    long long total_bytes() const;
    // The average over the whole stream.
    double average_kbps() const;
};

// The packets given, with their summary. Throws std::invalid_argument when
// the columns are not all as long.
BitrateData bitrate_data(std::filesystem::path path, std::vector<double> times, std::vector<double> durations,
                         std::vector<long long> sizes, std::vector<bool> keyframes);

// The summary of frames `first` to `last` (in presentation order, counted
// from 0, `last` cut at the stream's end) as if they were the whole stream:
// their average, and their lowest and highest second, counted from the first
// one's start (the Bitrate tab's frame range). Nothing when the stream has
// none of them.
std::optional<BitrateSummary> frames_summary(const BitrateData& data, long long first, long long last);

// The frames (in presentation order, counted from 0) shown from `from` to
// `to` seconds, both included, in the file's time: the first starting at
// `from` or after and the last starting at `to` or before. Nothing where no
// frame starts between them. The Bitrate tab's range in seconds, for videos
// whose frames are not the same moments (other frame rates).
std::optional<std::pair<long long, long long>> frames_between(const BitrateData& data, double from, double to);

// Whether `a` and `b` have other frame rates: their frames a second, from
// the first frame's start to the last's, more than 1% apart. A stream of
// fewer than 2 frames has none to differ by.
bool other_frame_rates(const BitrateData& a, const BitrateData& b);

// The one-second bins of a stream's bitrate: each one's start and end, and
// its kb/s. With adjust_start, the stream starts at 0; without, the bins
// fall on the file's whole seconds.
struct SecondBins {
    std::vector<double> starts;
    std::vector<double> ends;
    std::vector<float> rates;
};
SecondBins second_bins(const BitrateData& data, bool adjust_start);

// A graph line: its times and values, and the labels for its axis and its
// values.
struct BitratePlot {
    std::vector<double> times;
    std::vector<float> values;
    std::string axis_label;
    std::string value_label;
};

// Each frame's size, in kilobits.
BitratePlot frame_plot(const BitrateData& data, bool adjust_start = true);
// The bitrate in each second, in kb/s, as steps.
BitratePlot second_plot(const BitrateData& data, bool adjust_start = true);
// Each group of pictures' bitrate (keyframe to keyframe), in kb/s, as steps.
BitratePlot gop_plot(const BitrateData& data, bool adjust_start = true);

// Two graphs' difference, the first's values minus the second's (the Bitrate
// tab's Difference band), with the first's labels.
// - frame_difference_plot, of frame graphs: frame i with frame i (both in
//   presentation order), at the first's times; NaN for frames the second
//   does not have.
// - step_difference_plot, of stepped graphs (per second, per group of
//   pictures): the two steps subtracted over time, a step between each pair
//   of neighbouring boundaries of either, NaN before or after either's
//   steps. A step lasts until the next one starts, as its line is drawn (a
//   group of pictures' own end can be a little before or after that).
BitratePlot frame_difference_plot(const BitratePlot& first, const BitratePlot& second);
BitratePlot step_difference_plot(const BitratePlot& first, const BitratePlot& second);
// Each second's bitrate difference, from each stream's start, paired by the
// second's number (vml/difference.h's second_difference): at the first's
// seconds, NaN where the second has none. The command line's summary.
std::vector<double> seconds_difference(const BitrateData& first, const BitrateData& second);

// The groups of pictures: one starts at the first packet and at every later
// keyframe. Each one's start and end (as second_bins'), its frames, bytes
// and kb/s.
struct GopBins {
    std::vector<double> starts;
    std::vector<double> ends;
    std::vector<long long> frames;
    std::vector<long long> bytes;
    std::vector<double> rates;
};
GopBins gop_bins(const BitrateData& data, bool adjust_start);

// The graphs' figures as CSV text, rows ended CR LF as the app's other CSV
// files: each frame's number, time, size in bytes and whether it is a
// keyframe (1 or 0); each second's start, end and kb/s; each group of
// pictures' start, end, frames, bytes and kb/s. Times in seconds, from the
// stream's start with adjust_start (as the graphs), else from the file's.
std::string frames_csv(const BitrateData& data, bool adjust_start);
std::string seconds_csv(const BitrateData& data, bool adjust_start);
std::string gops_csv(const BitrateData& data, bool adjust_start);
// The same three tables as JSON (the Bitrate Viewer's quick save): an object
// with "frames", "seconds" and "gops", each {"columns": [the CSV's
// headings], "rows": [[a row's values]...]}, times rounded to the
// microsecond and kb/s to a tenth as the CSV files have them, a kb/s that
// cannot be worked out null.
nlohmann::ordered_json figures_json(const BitrateData& data, bool adjust_start);
// Two videos' difference as CSV text (the command line's bitrate
// --difference): each of the first's frames' number, time and size in bytes
// minus the size of the second's frame of that number (empty where it has
// none); and a stepped graphs' difference (step_difference_plot): each step's
// start, end and kb/s (empty where there is none).
std::string frame_difference_csv(const BitrateData& first, const BitrateData& second, bool adjust_start);
std::string step_difference_csv(const BitratePlot& difference);

// ffprobe's lines of packets, read one at a time as they come
// (-show_packets in compact form), into the stream's packets in
// presentation order.
class PacketList {
public:
    // A packet with no duration is given one frame's at `fps` (none if 0).
    // With `frame_rate_only` (a raw stream timed by its frame rate,
    // VideoInfo::timed_raw) each packet is a frame at that rate, timed by
    // its number in decode order: ffprobe gives such a stream's packets no
    // times, and its HEVC parser most of them 1 microsecond (all but one in
    // 12).
    explicit PacketList(double fps, bool frame_rate_only = false);
    // Reads one line; a line that is not a packet (no whole size) is left.
    void add(std::string_view line);
    std::size_t size() const { return packets_.size(); }
    // The packets in presentation order: B-frames come in decode order.
    // Throws BitrateError when there are none.
    BitrateData finish(const std::filesystem::path& path) const;

private:
    struct Packet {
        std::optional<double> pts;
        std::optional<double> dts;
        double duration;
        long long size;
        long long position;
        bool keyframe;
    };
    double fps_;
    double fallback_duration_;
    bool frame_rate_only_;
    std::vector<Packet> packets_;
};

// The command reading a video's packets: its first video stream's, each
// one's times, size, position and flags; a timed raw stream at its frame
// rate (VideoInfo::probe_options), which ffprobe would otherwise take as 25
// frames a second.
// `read_intervals`: ffprobe's -read_intervals, to read some of the packets
// only (empty: all).
std::vector<std::string> bitrate_command(const std::string& ffprobe, const VideoInfo& info,
                                         const std::string& read_intervals = {});

struct PacketFacts;  // gpu_frames.h

// A packet's line as `ffprobe -show_packets -show_entries
// packet=pts_time,dts_time,duration_time,size,pos,flags -of compact=p=0:nk=0`
// prints it, from its facts read in this process (software_read_packets)
// and its stream's time base: times as ffprobe's print_time gives them
// (seconds, 6 decimals, a point in any locale; N/A for none, and for a
// duration of 0), pos N/A where unknown, the flags' K for a keyframe.
// Written into `line`, which is returned.
const std::string& ffprobe_packet_line(const PacketFacts& packet, int time_base_num, int time_base_den,
                                       std::string& line);

// Reads the first video stream's packets, ordered by presentation time: in
// this process by the bundled libavformat where it reads them as `ffprobe`
// does (software_read_packets: whole files without input options), else
// with `ffprobe`; `on_progress` hears the packets read so far and the
// frames expected, every 500 packets and at the end. An AV2 video, which
// ffprobe cannot read, has its temporal units read by the app instead
// (av2_stream.h). Throws BitrateError when they cannot be read, Cancelled
// once `cancel` is.
BitrateData analyze_video_bitrate(const std::string& ffprobe, const VideoInfo& info, const CancelToken& cancel,
                                  const std::function<void(long long, long long)>& on_progress = nullptr,
                                  const std::string& read_intervals = {});

}  // namespace vml
