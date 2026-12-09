#include "vml/bitrate.h"

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <deque>
#include <memory>
#include <mutex>
#include <numeric>
#include <utility>

#include "vml/app_log.h"
#include "vml/append.h"
#include "vml/av2_stream.h"
#include "vml/difference.h"
#include "vml/ffmpeg_log.h"
#include "vml/ffmpeg_tools.h"
#include "vml/ffprobe.h"
#include "vml/gpu_frames.h"
#include "vml/number_format.h"
#include "vml/platform/process.h"
#include "vml/platform/system.h"
#include "vml/python_text.h"

namespace vml {

namespace {

// One line of ffprobe's compact output: the value of `key`, the last one
// given, or nothing when the line has none.
std::optional<std::string_view> field(std::string_view line, std::string_view key) {
    std::optional<std::string_view> found;
    line = python_strip(line);
    std::size_t start = 0;
    while (start <= line.size()) {
        const std::size_t end = std::min(line.find('|', start), line.size());
        const std::string_view item = line.substr(start, end - start);
        const std::size_t equals = item.find('=');
        if (equals != std::string_view::npos && item.substr(0, equals) == key) {
            found = item.substr(equals + 1);
        }
        start = end + 1;
    }
    return found;
}

// A number as ffprobe printed it, or nothing for none ("N/A") or one that is
// not finite.
std::optional<double> number(std::optional<std::string_view> value) {
    if (!value || value->empty() || *value == "N/A") {
        return std::nullopt;
    }
    const std::optional<double> parsed = python_float(*value);
    return parsed && std::isfinite(*parsed) ? parsed : std::nullopt;
}

// Turns (start, end, value) spans into the points of a stepped line.
void step_points(const std::vector<double>& starts, const std::vector<double>& ends, const std::vector<float>& values,
                 BitratePlot& plot) {
    plot.times.reserve(values.size() * 2);
    plot.values.reserve(values.size() * 2);
    for (std::size_t index = 0; index < values.size(); ++index) {
        plot.times.push_back(starts[index]);
        plot.times.push_back(ends[index]);
        plot.values.push_back(values[index]);
        plot.values.push_back(values[index]);
    }
}

}  // namespace

// ------------------------------------------------------------------ the data

double BitrateData::start_time() const { return times.empty() ? 0.0 : times.front(); }

double BitrateData::end_time() const {
    double end = 0.0;
    for (std::size_t index = 0; index < times.size(); ++index) {
        const double packet_end = times[index] + durations[index];
        end = index == 0 ? packet_end : std::max(end, packet_end);
    }
    return end;
}

double BitrateData::duration() const { return std::max(0.0, end_time() - start_time()); }

long long BitrateData::total_bytes() const { return std::accumulate(sizes.begin(), sizes.end(), 0LL); }

double BitrateData::average_kbps() const {
    const double length = duration();
    return length > 0 ? static_cast<double>(total_bytes() * 8) / length / 1000 : 0.0;
}

namespace {

// The packets' average bitrate, and their lowest and highest second's
// (seconds counted from their first packet's start).
BitrateSummary summary_of(const BitrateData& data) {
    BitrateSummary summary;
    summary.average_kbps = data.average_kbps();
    const std::vector<float> rates = second_bins(data, true).rates;
    if (!rates.empty()) {
        summary.minimum_kbps = *std::min_element(rates.begin(), rates.end());
        summary.maximum_kbps = *std::max_element(rates.begin(), rates.end());
    }
    return summary;
}

}  // namespace

BitrateData bitrate_data(std::filesystem::path path, std::vector<double> times, std::vector<double> durations,
                         std::vector<long long> sizes, std::vector<bool> keyframes) {
    if (durations.size() != times.size() || sizes.size() != times.size() || keyframes.size() != times.size()) {
        throw std::invalid_argument("Bitrate packet columns must have the same length");
    }
    BitrateData data{std::move(path), std::move(times), std::move(durations), std::move(sizes), std::move(keyframes),
                     {}};
    data.summary = summary_of(data);
    return data;
}

std::optional<BitrateSummary> frames_summary(const BitrateData& data, long long first, long long last) {
    first = std::max(0LL, first);
    last = std::min(last, data.frame_count() - 1);
    if (first > last) {
        return std::nullopt;
    }
    const auto begin = static_cast<std::ptrdiff_t>(first);
    const auto end = static_cast<std::ptrdiff_t>(last) + 1;
    BitrateData frames;
    frames.times.assign(data.times.begin() + begin, data.times.begin() + end);
    frames.durations.assign(data.durations.begin() + begin, data.durations.begin() + end);
    frames.sizes.assign(data.sizes.begin() + begin, data.sizes.begin() + end);
    return summary_of(frames);  // keyframes play no part in it
}

std::optional<std::pair<long long, long long>> frames_between(const BitrateData& data, double from, double to) {
    // A time typed to the millisecond is a frame's within half of one, as the
    // tab's time boxes show it.
    constexpr double half_a_millisecond = 0.0005;
    // The times are in presentation order: found by halving, not read
    // through at each redraw (#221's review).
    const auto first = std::lower_bound(data.times.begin(), data.times.end(), from - half_a_millisecond);
    const auto end = std::upper_bound(first, data.times.end(), to + half_a_millisecond);
    if (first == end) {
        return std::nullopt;
    }
    return std::pair(static_cast<long long>(first - data.times.begin()),
                     static_cast<long long>(end - data.times.begin()) - 1);
}

bool other_frame_rates(const BitrateData& a, const BitrateData& b) {
    const auto rate = [](const BitrateData& data) -> std::optional<double> {
        if (data.frame_count() < 2) {
            return std::nullopt;
        }
        const double span = data.times.back() - data.times.front();  // in presentation order
        return span > 0 ? std::optional(static_cast<double>(data.frame_count() - 1) / span) : std::nullopt;
    };
    const std::optional<double> first = rate(a);
    const std::optional<double> second = rate(b);
    return first && second && std::abs(*first - *second) > 0.01 * std::max(*first, *second);
}

// ------------------------------------------------------------------ the graphs

SecondBins second_bins(const BitrateData& data, bool adjust_start) {
    SecondBins bins;
    if (data.times.empty()) {
        return bins;
    }
    const double offset = adjust_start ? data.start_time() : std::floor(data.start_time());
    const double relative_start = data.start_time() - offset;
    const double relative_end = data.end_time() - offset;
    const auto first_bin = static_cast<long long>(std::floor(relative_start));
    const auto last_bin = static_cast<long long>(std::ceil(relative_end));
    for (long long bin = first_bin; bin < last_bin; ++bin) {
        bins.starts.push_back(static_cast<double>(bin));
        bins.ends.push_back(static_cast<double>(bin) + 1.0);
    }
    // Packets that all start and end at one whole second have no bin: the
    // Python app fails there (an index into nothing), and no ffprobe output
    // seen gives such packets.
    if (bins.starts.empty()) {
        return bins;
    }
    const auto last_index = static_cast<long long>(bins.starts.size()) - 1;
    std::vector<double> byte_counts(bins.starts.size(), 0.0);
    for (std::size_t packet = 0; packet < data.times.size(); ++packet) {
        const double start = data.times[packet] - offset;
        const double duration = data.durations[packet];
        const auto size = static_cast<double>(data.sizes[packet]);
        const double end = start + duration;
        if (duration <= 0) {
            const long long index =
                std::min(last_index, std::max(0LL, static_cast<long long>(std::floor(start)) - first_bin));
            byte_counts[static_cast<std::size_t>(index)] += size;
            continue;
        }
        // Shared between the seconds it spans, in proportion.
        const long long begin_index = std::max(0LL, static_cast<long long>(std::floor(start)) - first_bin);
        const long long end_index = std::min(last_index, static_cast<long long>(std::ceil(end)) - 1 - first_bin);
        for (long long index = begin_index; index <= end_index; ++index) {
            const auto at = static_cast<std::size_t>(index);
            const double overlap = std::max(0.0, std::min(end, bins.ends[at]) - std::max(start, bins.starts[at]));
            byte_counts[at] += size * overlap / duration;
        }
    }
    // The first and last seconds count only the part the stream covers.
    bins.rates.reserve(byte_counts.size());
    for (std::size_t index = 0; index < byte_counts.size(); ++index) {
        const double coverage = std::max(
            1e-12, std::min(bins.ends[index], relative_end) - std::max(bins.starts[index], relative_start));
        bins.rates.push_back(static_cast<float>(byte_counts[index] * 8 / coverage / 1000));
    }
    if (!adjust_start) {
        // The file's own timeline on the axis.
        for (std::size_t index = 0; index < bins.starts.size(); ++index) {
            bins.starts[index] += offset;
            bins.ends[index] += offset;
        }
    }
    return bins;
}

BitratePlot frame_plot(const BitrateData& data, bool adjust_start) {
    const double offset = adjust_start ? data.start_time() : 0.0;
    BitratePlot plot{{}, {}, "Frame size (kbit)", "kbit"};
    plot.times.reserve(data.times.size());
    plot.values.reserve(data.sizes.size());
    for (std::size_t index = 0; index < data.times.size(); ++index) {
        plot.times.push_back(data.times[index] - offset);
        plot.values.push_back(static_cast<float>(static_cast<double>(data.sizes[index]) * 8 / 1000));
    }
    return plot;
}

BitratePlot second_plot(const BitrateData& data, bool adjust_start) {
    const SecondBins bins = second_bins(data, adjust_start);
    BitratePlot plot{{}, {}, "Video bitrate (kb/s)", "kb/s"};
    step_points(bins.starts, bins.ends, bins.rates, plot);
    return plot;
}

GopBins gop_bins(const BitrateData& data, bool adjust_start) {
    GopBins bins;
    if (data.times.empty()) {
        return bins;
    }
    std::vector<std::size_t> group_starts{0};
    for (std::size_t index = 1; index < data.keyframes.size(); ++index) {
        if (data.keyframes[index]) {
            group_starts.push_back(index);
        }
    }
    const double offset = adjust_start ? data.start_time() : 0.0;
    for (std::size_t group = 0; group < group_starts.size(); ++group) {
        const std::size_t begin = group_starts[group];
        const std::size_t finish = group + 1 < group_starts.size() ? group_starts[group + 1] : data.times.size();
        const double start = data.times[begin];
        double end = data.times[begin] + data.durations[begin];
        long long size = 0;
        for (std::size_t index = begin; index < finish; ++index) {
            end = std::max(end, data.times[index] + data.durations[index]);
            size += data.sizes[index];
        }
        const double duration = end - start;
        bins.starts.push_back(start - offset);
        bins.ends.push_back(end - offset);
        bins.frames.push_back(static_cast<long long>(finish - begin));
        bins.bytes.push_back(size);
        bins.rates.push_back(duration > 0 ? static_cast<double>(size * 8) / duration / 1000 : 0.0);
    }
    return bins;
}

BitratePlot gop_plot(const BitrateData& data, bool adjust_start) {
    BitratePlot plot{{}, {}, "GOP bitrate (kb/s)", "kb/s"};
    const GopBins bins = gop_bins(data, adjust_start);
    if (bins.starts.empty()) {
        return plot;
    }
    std::vector<float> rates;
    rates.reserve(bins.rates.size());
    for (const double rate : bins.rates) {
        rates.push_back(static_cast<float>(rate));
    }
    step_points(bins.starts, bins.ends, rates, plot);
    return plot;
}

// ------------------------------------------------------------ the difference

namespace {

// A stepped graph's steps (step_points' start and end pairs), each ending
// where the next one starts, as its line is drawn: a group of pictures ends
// where its last frame ends, which rounding puts a little before or after the
// next one's start (5.296 s and 5.297 s in a VVC film), so that they neither
// overlap nor leave gaps.
struct Steps {
    std::vector<double> starts;
    std::vector<double> ends;
    std::vector<float> values;
};

Steps steps_of(const BitratePlot& plot) {
    Steps steps;
    for (std::size_t index = 0; index + 1 < plot.times.size(); index += 2) {
        steps.starts.push_back(plot.times[index]);
        steps.ends.push_back(plot.times[index + 1]);
        steps.values.push_back(plot.values[index]);
    }
    for (std::size_t index = 0; index + 1 < steps.starts.size(); ++index) {
        steps.ends[index] = steps.starts[index + 1];
    }
    return steps;
}

// The value of the step covering the time `from` (NaN for none), for times
// that only rise: `index`, the step looked at, moves forward between calls.
double step_value(const Steps& steps, std::size_t& index, double from) {
    while (index < steps.starts.size() && steps.ends[index] <= from) {
        ++index;
    }
    return index < steps.starts.size() && steps.starts[index] <= from ? static_cast<double>(steps.values[index])
                                                                       : std::nan("");
}

}  // namespace

BitratePlot frame_difference_plot(const BitratePlot& first, const BitratePlot& second) {
    BitratePlot plot{first.times, {}, first.axis_label, first.value_label};
    plot.values.reserve(first.values.size());
    for (std::size_t index = 0; index < first.values.size(); ++index) {
        plot.values.push_back(index < second.values.size() ? first.values[index] - second.values[index]
                                                           : std::nanf(""));
    }
    return plot;
}

BitratePlot step_difference_plot(const BitratePlot& first, const BitratePlot& second) {
    const Steps a = steps_of(first);
    const Steps b = steps_of(second);
    // Every step's start and end: between two neighbours, each graph is one
    // step or none.
    std::vector<double> bounds;
    bounds.reserve(2 * (a.starts.size() + b.starts.size()));
    for (const Steps* steps : {&a, &b}) {
        append(bounds, steps->starts);
        append(bounds, steps->ends);
    }
    std::ranges::sort(bounds);
    bounds.erase(std::unique(bounds.begin(), bounds.end()), bounds.end());
    BitratePlot plot{{}, {}, first.axis_label, first.value_label};
    std::size_t a_index = 0;
    std::size_t b_index = 0;
    for (std::size_t index = 0; index + 1 < bounds.size(); ++index) {
        const double difference = step_value(a, a_index, bounds[index]) - step_value(b, b_index, bounds[index]);
        plot.times.push_back(bounds[index]);
        plot.times.push_back(bounds[index + 1]);
        plot.values.push_back(static_cast<float>(difference));
        plot.values.push_back(static_cast<float>(difference));
    }
    return plot;
}

std::vector<double> seconds_difference(const BitrateData& first, const BitrateData& second) {
    const SecondBins mine = second_bins(first, true);
    const SecondBins theirs = second_bins(second, true);
    return second_difference(mine.starts, mine.rates, theirs.starts, theirs.rates);
}

// ------------------------------------------------------------- the CSV files

namespace {

// kb/s in a CSV cell: to a tenth, finer than the tab shows (1 kb/s at most) and coarser than a float's rates are
// exact at film bitrates.
std::string kbps_cell(double kbps) { return format_fixed(kbps, 1); }

}  // namespace

std::string frames_csv(const BitrateData& data, bool adjust_start) {
    const double offset = adjust_start ? data.start_time() : 0.0;
    std::string text = "frame,time_s,size_bytes,keyframe\r\n";
    for (std::size_t index = 0; index < data.times.size(); ++index) {
        text += std::to_string(index) + "," + format_fixed(data.times[index] - offset, 6) + "," +
                std::to_string(data.sizes[index]) + "," + (data.keyframes[index] ? "1" : "0") + "\r\n";
    }
    return text;
}

std::string seconds_csv(const BitrateData& data, bool adjust_start) {
    const SecondBins bins = second_bins(data, adjust_start);
    std::string text = "start_s,end_s,kbps\r\n";
    for (std::size_t index = 0; index < bins.starts.size(); ++index) {
        text += format_fixed(bins.starts[index], 6) + "," + format_fixed(bins.ends[index], 6) + "," +
                kbps_cell(bins.rates[index]) + "\r\n";
    }
    return text;
}

std::string gops_csv(const BitrateData& data, bool adjust_start) {
    const GopBins bins = gop_bins(data, adjust_start);
    std::string text = "start_s,end_s,frames,bytes,kbps\r\n";
    for (std::size_t index = 0; index < bins.starts.size(); ++index) {
        text += format_fixed(bins.starts[index], 6) + "," + format_fixed(bins.ends[index], 6) + "," +
                std::to_string(bins.frames[index]) + "," + std::to_string(bins.bytes[index]) + "," +
                kbps_cell(bins.rates[index]) + "\r\n";
    }
    return text;
}

namespace {

// A figure rounded as the CSV files write it (`places` decimals), or null.
nlohmann::ordered_json rounded_to(double value, int places) {
    if (!std::isfinite(value)) {
        return nullptr;
    }
    const double scale = std::pow(10.0, places);
    return std::round(value * scale) / scale;
}

}  // namespace

nlohmann::ordered_json figures_json(const BitrateData& data, bool adjust_start) {
    using Json = nlohmann::ordered_json;
    const double offset = adjust_start ? data.start_time() : 0.0;
    Json frames = Json::array();
    for (std::size_t index = 0; index < data.times.size(); ++index) {
        frames.push_back(Json::array({index, rounded_to(data.times[index] - offset, 6), data.sizes[index],
                                      data.keyframes[index] ? 1 : 0}));
    }
    const SecondBins seconds = second_bins(data, adjust_start);
    Json second_rows = Json::array();
    for (std::size_t index = 0; index < seconds.starts.size(); ++index) {
        second_rows.push_back(Json::array({rounded_to(seconds.starts[index], 6), rounded_to(seconds.ends[index], 6),
                                           rounded_to(seconds.rates[index], 1)}));
    }
    const GopBins gops = gop_bins(data, adjust_start);
    Json gop_rows = Json::array();
    for (std::size_t index = 0; index < gops.starts.size(); ++index) {
        gop_rows.push_back(Json::array({rounded_to(gops.starts[index], 6), rounded_to(gops.ends[index], 6),
                                        gops.frames[index], gops.bytes[index], rounded_to(gops.rates[index], 1)}));
    }
    return Json{
        {"frames", Json{{"columns", {"frame", "time_s", "size_bytes", "keyframe"}}, {"rows", std::move(frames)}}},
        {"seconds", Json{{"columns", {"start_s", "end_s", "kbps"}}, {"rows", std::move(second_rows)}}},
        {"gops", Json{{"columns", {"start_s", "end_s", "frames", "bytes", "kbps"}}, {"rows", std::move(gop_rows)}}},
    };
}

std::string frame_difference_csv(const BitrateData& first, const BitrateData& second, bool adjust_start) {
    const double offset = adjust_start ? first.start_time() : 0.0;
    std::string text = "frame,time_s,size_bytes\r\n";
    for (std::size_t index = 0; index < first.times.size(); ++index) {
        text += std::to_string(index) + "," + format_fixed(first.times[index] - offset, 6) + "," +
                (index < second.sizes.size() ? std::to_string(first.sizes[index] - second.sizes[index]) : "") + "\r\n";
    }
    return text;
}

std::string step_difference_csv(const BitratePlot& difference) {
    std::string text = "start_s,end_s,kbps\r\n";
    // A step's start and end are its two points (step_points)
    for (std::size_t index = 0; index + 1 < difference.times.size(); index += 2) {
        const float kbps = difference.values[index];
        text += format_fixed(difference.times[index], 6) + "," + format_fixed(difference.times[index + 1], 6) + "," +
                (std::isnan(kbps) ? "" : kbps_cell(kbps)) + "\r\n";
    }
    return text;
}

// ------------------------------------------------------------- the packets

PacketList::PacketList(double fps, bool frame_rate_only)
    : fps_(fps), fallback_duration_(fps > 0 ? 1.0 / fps : 0.0), frame_rate_only_(frame_rate_only && fps > 0) {}

void PacketList::add(std::string_view line) {
    const std::optional<long long> size = python_int(field(line, "size").value_or(""));
    if (!size) {
        return;
    }
    // A duration of nothing, or of 0, is one frame's.
    const std::optional<double> given = number(field(line, "duration_time"));
    const double duration = !frame_rate_only_ && given && *given != 0.0 ? *given : fallback_duration_;
    const auto count = static_cast<long long>(packets_.size());
    const std::optional<std::string_view> pos = field(line, "pos");
    const long long position = pos ? python_int(*pos).value_or(count) : count;
    const std::string_view flags = field(line, "flags").value_or("");
    // A stream that has only its frame rate: each packet a frame, at its number over the rate (not the sum of the
    // durations before it, whose rounding grew a 5 s stream at 120 fps into a sixth second)
    const std::optional<double> pts =
        frame_rate_only_ ? std::optional(static_cast<double>(count) / fps_) : number(field(line, "pts_time"));
    const std::optional<double> dts = frame_rate_only_ ? std::nullopt : number(field(line, "dts_time"));
    packets_.push_back({pts, dts, std::max(0.0, duration), *size, position, flags.find('K') != std::string_view::npos});
}

BitrateData PacketList::finish(const std::filesystem::path& path) const {
    if (packets_.empty()) {
        throw BitrateError("ffprobe returned no packets for the first video stream.");
    }
    struct Resolved {
        double time;
        double duration;
        long long size;
        long long position;
        bool keyframe;
    };
    // A packet without a presentation time takes its decode time, and one
    // with neither follows the packets before it.
    std::vector<Resolved> resolved;
    resolved.reserve(packets_.size());
    double next_time = 0.0;
    for (const Packet& packet : packets_) {
        const double time = packet.pts ? *packet.pts : packet.dts ? *packet.dts : next_time;
        resolved.push_back({time, packet.duration, packet.size, packet.position, packet.keyframe});
        next_time = std::max(next_time, time + packet.duration);
    }
    // Packets come in decode order. The graphs and the groups of pictures go
    // in presentation order, so B-frames are put back in place.
    std::stable_sort(resolved.begin(), resolved.end(), [](const Resolved& a, const Resolved& b) {
        return a.time != b.time ? a.time < b.time : a.position < b.position;
    });
    std::vector<double> times;
    std::vector<double> durations;
    std::vector<long long> sizes;
    std::vector<bool> keyframes;
    for (const Resolved& packet : resolved) {
        times.push_back(packet.time);
        durations.push_back(packet.duration);
        sizes.push_back(packet.size);
        keyframes.push_back(packet.keyframe);
    }
    return bitrate_data(path, std::move(times), std::move(durations), std::move(sizes), std::move(keyframes));
}

// ------------------------------------------------------------- reading a video

std::vector<std::string> bitrate_command(const std::string& ffprobe, const VideoInfo& info,
                                         const std::string& read_intervals) {
    std::vector<std::string> command = ffprobe_command_start(ffprobe);
    const std::vector<std::string> input = info.probe_options();
    append(command, input);
    if (!read_intervals.empty()) {
        command.insert(command.end(), {"-read_intervals", read_intervals});
    }
    command.insert(command.end(), {"-select_streams", std::string(video_stream), "-show_packets", "-show_entries",
                                   "packet=pts_time,dts_time,duration_time,size,pos,flags", "-of",
                                   "compact=p=0:nk=0", platform::path_text(info.path)});
    return command;
}

namespace {

// An AV2 video's temporal units as packets: each one's size, and a frame's
// time at its number. That is its place in decoding order: a unit's picture
// may be shown a few frames from it, as a B-frame's would, but AV2's files
// do not say where (an AV2 video's display order is known only by decoding).
BitrateData av2_bitrate(const VideoInfo& info, const CancelToken& cancel,
                        const std::function<void(long long, long long)>& on_progress) {
    if (info.fps <= 0) {
        throw BitrateError("This AV2 video has no frame rate.");
    }
    std::optional<av2::Reader> reader;
    try {
        reader.emplace(info.path);
    } catch (const av2::Av2StreamError& error) {
        throw BitrateError(std::string("The AV2 video could not be read: ") + error.what());
    }
    const double frame = 1.0 / info.fps;
    const long long total = std::max(1LL, info.estimated_frame_count());
    std::vector<double> times;
    std::vector<double> durations;
    std::vector<long long> sizes;
    std::vector<bool> keyframes;
    while (const std::optional<av2::TemporalUnit> unit = reader->next()) {
        times.push_back(static_cast<double>(unit->number) * frame);
        durations.push_back(frame);
        sizes.push_back(static_cast<long long>(unit->data.size()));
        keyframes.push_back(unit->kind.closed_key);
        if (times.size() % 500 == 0) {
            cancel.throw_if_cancelled();
            if (on_progress) {
                on_progress(static_cast<long long>(times.size()), total);
            }
        }
    }
    if (times.empty()) {
        throw BitrateError("The AV2 video has no picture VideoMetricsLab could read.");
    }
    BitrateData data = bitrate_data(info.path, std::move(times), std::move(durations), std::move(sizes),
                                    std::move(keyframes));
    if (on_progress) {
        on_progress(data.frame_count(), total);
    }
    return data;
}

// A time as ffprobe's print_time prints it: `ts` in time_base_num /
// time_base_den seconds, as "%f" gives it in the C locale; N/A for none,
// and for a duration of 0.
void append_ffprobe_time(std::string& line, long long ts, int time_base_num, int time_base_den, bool is_duration) {
    if ((!is_duration && ts == no_timestamp) || (is_duration && ts == 0)) {
        line += "N/A";
        return;
    }
    // av_q2d's division, then the product, as ffprobe works it out
    const double seconds =
        static_cast<double>(ts) * (static_cast<double>(time_base_num) / static_cast<double>(time_base_den));
    std::array<char, 512> text{};  // room for any double's 6 decimals
    const std::to_chars_result written =
        std::to_chars(text.data(), text.data() + text.size(), seconds, std::chars_format::fixed, 6);
    line.append(text.data(), written.ptr);
}

// The packets read in this process (software_read_packets), each put in the
// line ffprobe prints for it and read as its lines are. Nothing where the
// read is left to ffprobe.
std::optional<BitrateData> bitrate_read_here(const VideoInfo& info, const CancelToken& cancel,
                                             const std::function<void(long long, long long)>& on_progress) {
    PacketList packets(info.fps, info.timed_raw);
    const long long total = std::max(1LL, info.estimated_frame_count());
    std::string line;
    const auto sink = [&](const PacketFacts* batch, int count, int time_base_num, int time_base_den) {
        for (int i = 0; i < count; i++) {
            packets.add(ffprobe_packet_line(batch[i], time_base_num, time_base_den, line));
            if (on_progress && packets.size() % 500 == 0) {
                on_progress(static_cast<long long>(packets.size()), total);
            }
        }
        return true;
    };
    std::string why;
    switch (software_read_packets(info.path, info.format_name, [&cancel] { return cancel.cancelled(); }, sink,
                                  why)) {
    case PacketsRead::read:
        break;
    case PacketsRead::stopped:
        cancel.throw_if_cancelled();
        [[fallthrough]];
    case PacketsRead::refused:
        app_log::Logger("vml.bitrate")
            .info(platform::path_text(info.path.filename()) + ": its packets read by ffprobe: " + why);
        return std::nullopt;
    }
    BitrateData data = packets.finish(info.path);
    if (on_progress) {
        on_progress(data.frame_count(), total);
    }
    return data;
}

}  // namespace

const std::string& ffprobe_packet_line(const PacketFacts& packet, int time_base_num, int time_base_den,
                                       std::string& line) {
    line.assign("pts_time=");
    append_ffprobe_time(line, packet.pts, time_base_num, time_base_den, false);
    line += "|dts_time=";
    append_ffprobe_time(line, packet.dts, time_base_num, time_base_den, false);
    line += "|duration_time=";
    append_ffprobe_time(line, packet.duration, time_base_num, time_base_den, true);
    line += "|size=" + std::to_string(packet.size);
    line += "|pos=" + (packet.pos == -1 ? std::string("N/A") : std::to_string(packet.pos));
    line += packet.key ? "|flags=K__" : "|flags=___";
    return line;
}

BitrateData analyze_video_bitrate(const std::string& ffprobe, const VideoInfo& info, const CancelToken& cancel,
                                  const std::function<void(long long, long long)>& on_progress,
                                  const std::string& read_intervals) {
    std::error_code error;
    if (!std::filesystem::is_regular_file(info.path, error)) {
        throw BitrateError("Video file is missing: " + platform::path_text(info.path));
    }
    cancel.throw_if_cancelled();
    if (info.codec_name == "av2") {
        return av2_bitrate(info, cancel, on_progress);
    }
    if (read_intervals.empty() && info.probe_options().empty()) {
        if (std::optional<BitrateData> data = bitrate_read_here(info, cancel, on_progress)) {
            return std::move(*data);
        }
    }
    // ffprobe's complaints, read as they come, the last 200 lines kept: a
    // damaged file can report one for every packet.
    struct Complaints {
        std::mutex mutex;
        std::deque<std::string> lines;
    };
    const auto complaints = std::make_shared<Complaints>();
    platform::ProcessOptions options;
    options.on_error_line = [complaints](std::string_view line) {
        const std::lock_guard lock(complaints->mutex);
        complaints->lines.push_back(std::string(line) + "\n");
        if (complaints->lines.size() > 200) {
            complaints->lines.pop_front();
        }
    };
    std::optional<platform::ChildProcess> process;
    try {
        process.emplace(platform::ChildProcess::start(bitrate_command(ffprobe, info, read_intervals), options));
    } catch (const platform::ProcessError& failure) {
        throw BitrateError(std::string("Could not start ffprobe: ") + failure.what());
    }
    PacketList packets(info.fps, info.timed_raw);
    const long long total = std::max(1LL, info.estimated_frame_count());
    int exit_code = 0;
    {
        const CancelToken::Attached attached = cancel.attach(*process);
        while (const std::optional<std::string> line = process->read_line()) {
            const std::size_t before = packets.size();
            packets.add(*line);
            if (on_progress && packets.size() != before && packets.size() % 500 == 0) {
                on_progress(static_cast<long long>(packets.size()), total);
            }
        }
        exit_code = process->wait();
    }
    if (exit_code != 0) {
        cancel.throw_if_cancelled();
        std::string said;
        {
            const std::lock_guard lock(complaints->mutex);
            for (const std::string& line : complaints->lines) {
                said += line;
            }
        }
        // As a run reports it: two runs of the same file give it alike (ffmpeg_log.h).
        const std::string detail(python_strip(repeatable_ffmpeg_text(replace_invalid_utf8(said))));
        throw BitrateError(detail.empty() ? "ffprobe exited with code " + platform::exit_code_text(exit_code) + "."
                                          : last_characters(detail, 2000));
    }
    BitrateData data = packets.finish(info.path);
    if (on_progress) {
        on_progress(data.frame_count(), total);
    }
    return data;
}

}  // namespace vml
