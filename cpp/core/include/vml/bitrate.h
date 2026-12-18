// Video-stream packet reading (first video stream only, excluding audio,
// subtitles, and container overhead) and per-frame, per-second, and per-GOP
// bitrate analysis, plotting, and CSV/JSON export.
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

// Thrown when video packets cannot be read or parsed.
class BitrateError : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

// Whole-stream average and per-second min/max bitrates in kbps.
struct BitrateSummary {
    double average_kbps = 0;
    double minimum_kbps = 0;
    double maximum_kbps = 0;
};

// Presentation-ordered packet data for the first video stream, with a
// precomputed summary (constructed via bitrate_data()).
struct BitrateData {
    std::filesystem::path path;
    std::vector<double> times;
    std::vector<double> durations;
    std::vector<long long> sizes;
    std::vector<bool> keyframes;
    BitrateSummary summary;

    long long frame_count() const { return static_cast<long long>(times.size()); }
    double start_time() const;
    double end_time() const;
    double duration() const;
    long long total_bytes() const;
    double average_kbps() const;
};

// Constructs BitrateData and computes its summary (throws std::invalid_argument on mismatched vector sizes).
BitrateData bitrate_data(std::filesystem::path path, std::vector<double> times, std::vector<double> durations,
                         std::vector<long long> sizes, std::vector<bool> keyframes);

// Computes BitrateSummary over 0-based presentation frame range [first, last]
// (clamped to stream length), or nullopt if empty.
std::optional<BitrateSummary> frames_summary(const BitrateData& data, long long first, long long last);

// Finds the 0-based presentation frame range starting within [from, to] seconds
// (file timestamps), or nullopt if none fall in that interval.
std::optional<std::pair<long long, long long>> frames_between(const BitrateData& data, double from, double to);

// True if `a` and `b` differ in average frame rate by more than 1% (false if < 2 frames).
bool other_frame_rates(const BitrateData& a, const BitrateData& b);

// One-second bitrate bins (`adjust_start = true` shifts stream start to 0).
struct SecondBins {
    std::vector<double> starts;
    std::vector<double> ends;
    std::vector<float> rates;
};
SecondBins second_bins(const BitrateData& data, bool adjust_start);

// Plot series for bitrate charts with axis and value labels.
struct BitratePlot {
    std::vector<double> times;
    std::vector<float> values;
    std::string axis_label;
    std::string value_label;
};

// Per-frame size (kb), stepped per-second bitrate (kbps), and stepped per-GOP bitrate (kbps).
BitratePlot frame_plot(const BitrateData& data, bool adjust_start = true);
BitratePlot second_plot(const BitrateData& data, bool adjust_start = true);
BitratePlot gop_plot(const BitrateData& data, bool adjust_start = true);

// Pointwise difference (`first - second`) for frame plots (by frame index) or
// stepped plots (over the union of step boundaries), using NaN where one series ends.
BitratePlot frame_difference_plot(const BitratePlot& first, const BitratePlot& second);
BitratePlot step_difference_plot(const BitratePlot& first, const BitratePlot& second);
// Per-second bitrate difference aligned from stream start (NaN past the shorter stream).
std::vector<double> seconds_difference(const BitrateData& first, const BitrateData& second);

// Per-GOP (keyframe-to-keyframe) bitrate bins.
struct GopBins {
    std::vector<double> starts;
    std::vector<double> ends;
    std::vector<long long> frames;
    std::vector<long long> bytes;
    std::vector<double> rates;
};
GopBins gop_bins(const BitrateData& data, bool adjust_start);

// CSV (CRLF) and JSON exporters for frame, per-second, per-GOP, and difference tables.
std::string frames_csv(const BitrateData& data, bool adjust_start);
std::string seconds_csv(const BitrateData& data, bool adjust_start);
std::string gops_csv(const BitrateData& data, bool adjust_start);
nlohmann::ordered_json figures_json(const BitrateData& data, bool adjust_start);
std::string frame_difference_csv(const BitrateData& first, const BitrateData& second, bool adjust_start);
std::string step_difference_csv(const BitratePlot& difference);

// Incremental parser for ffprobe `-show_packets -of compact` lines, sorting
// decode-ordered packets into presentation order on finish().
class PacketList {
public:
    // Uses `1/fps` as fallback duration when missing; `frame_rate_only` assigns
    // synthetic decode-order timestamps for raw streams whose ffprobe timestamps are absent/1us.
    explicit PacketList(double fps, bool frame_rate_only = false);
    void add(std::string_view line);
    std::size_t size() const { return packets_.size(); }
    // Sorts into presentation order and returns BitrateData (throws BitrateError if empty).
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

// Builds the ffprobe command to list first-video-stream packets (with optional `-read_intervals`).
std::vector<std::string> bitrate_command(const std::string& ffprobe, const VideoInfo& info,
                                         const std::string& read_intervals = {});

// Reads presentation-ordered video packets via bundled libavformat (when supported),
// native AV2 reader (for AV2), or `ffprobe` subprocess. Reports progress every 500
// packets and throws BitrateError or Cancelled.
BitrateData analyze_video_bitrate(const std::string& ffprobe, const VideoInfo& info, const CancelToken& cancel,
                                  const std::function<void(long long, long long)>& on_progress = nullptr,
                                  const std::string& read_intervals = {});

}  // namespace vml
