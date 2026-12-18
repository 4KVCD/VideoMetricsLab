#include "vml/bitrate.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <deque>
#include <memory>
#include <mutex>
#include <numeric>
#include <utility>

#include "vml/append.h"
#include "vml/av2_stream.h"
#include "vml/difference.h"
#include "vml/ffmpeg_log.h"
#include "vml/ffmpeg_tools.h"
#include "vml/ffprobe.h"
#include "vml/frame_times.h"
#include "vml/number_format.h"
#include "vml/packet_listing.h"
#include "vml/platform/process.h"
#include "vml/platform/system.h"
#include "vml/python_text.h"

namespace vml {

namespace {

// Extracts the last value of `key` from an ffprobe compact-format line, or nullopt.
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

// Parses a finite double from an ffprobe field (nullopt for empty or "N/A").
std::optional<double> number(std::optional<std::string_view> value) {
    if (!value || value->empty() || *value == "N/A") {
        return std::nullopt;
    }
    const std::optional<double> parsed = python_float(*value);
    return parsed && std::isfinite(*parsed) ? parsed : std::nullopt;
}

// Expands (start, end, value) intervals into stepped polyline points.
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

// ------------------------------------------------------------------ BitrateData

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

// Computes average, minimum, and maximum per-second bitrates (relative to start_time).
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
    return summary_of(frames);  // keyframes are not used by summary_of()
}

std::optional<std::pair<long long, long long>> frames_between(const BitrateData& data, double from, double to) {
    // Times are in presentation order: binary search avoids linear scans on every redraw.
    const std::size_t first = first_at(data.times, from);
    const std::size_t end = end_at(data.times, to);
    if (end <= first) {
        return std::nullopt;
    }
    return std::pair(static_cast<long long>(first), static_cast<long long>(end) - 1);
}

bool other_frame_rates(const BitrateData& a, const BitrateData& b) {
    const auto rate = [](const BitrateData& data) -> std::optional<double> {
        if (data.frame_count() < 2) {
            return std::nullopt;
        }
        const double span = data.times.back() - data.times.front();  // presentation order
        return span > 0 ? std::optional(static_cast<double>(data.frame_count() - 1) / span) : std::nullopt;
    };
    const std::optional<double> first = rate(a);
    const std::optional<double> second = rate(b);
    return first && second && std::abs(*first - *second) > 0.01 * std::max(*first, *second);
}

// ------------------------------------------------------------------ Plots & bins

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
    // Guard against zero-span streams where all packets have duration 0 at an integer second.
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
        // Prorate packet bytes across all 1-second bins it overlaps.
        const long long begin_index = std::max(0LL, static_cast<long long>(std::floor(start)) - first_bin);
        const long long end_index = std::min(last_index, static_cast<long long>(std::ceil(end)) - 1 - first_bin);
        for (long long index = begin_index; index <= end_index; ++index) {
            const auto at = static_cast<std::size_t>(index);
            const double overlap = std::max(0.0, std::min(end, bins.ends[at]) - std::max(start, bins.starts[at]));
            byte_counts[at] += size * overlap / duration;
        }
    }
    // Normalize partial first/last bins by their actual stream coverage.
    bins.rates.reserve(byte_counts.size());
    for (std::size_t index = 0; index < byte_counts.size(); ++index) {
        const double coverage = std::max(
            1e-12, std::min(bins.ends[index], relative_end) - std::max(bins.starts[index], relative_start));
        bins.rates.push_back(static_cast<float>(byte_counts[index] * 8 / coverage / 1000));
    }
    if (!adjust_start) {
        // Shift bins back to the file's original timeline.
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

// ------------------------------------------------------------------ Differences

namespace {

// Extracts contiguous step intervals from a stepped BitratePlot, snapping each
// step's end to the next step's start to eliminate sub-millisecond rounding gaps/overlaps.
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

// Sweeps `index` forward to return the step value covering `from` (or NaN if none).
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
    // Union of all step boundaries so each sub-interval has constant values in both plots.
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

// ------------------------------------------------------------------ CSV & JSON

namespace {

// Formats kb/s to 0.1 kb/s precision for CSV export.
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

// Rounds finite `value` to `places` decimal digits for JSON, or returns null.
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
    // Each step is stored as two consecutive points (start, end).
    for (std::size_t index = 0; index + 1 < difference.times.size(); index += 2) {
        const float kbps = difference.values[index];
        text += format_fixed(difference.times[index], 6) + "," + format_fixed(difference.times[index + 1], 6) + "," +
                (std::isnan(kbps) ? "" : kbps_cell(kbps)) + "\r\n";
    }
    return text;
}

// ------------------------------------------------------------------ PacketList

PacketList::PacketList(double fps, bool frame_rate_only)
    : fps_(fps), fallback_duration_(fps > 0 ? 1.0 / fps : 0.0), frame_rate_only_(frame_rate_only && fps > 0) {}

void PacketList::add(std::string_view line) {
    const std::optional<long long> size = python_int(field(line, "size").value_or(""));
    if (!size) {
        return;
    }
    // Fall back to 1/fps when duration is missing or zero.
    const std::optional<double> given = number(field(line, "duration_time"));
    const double duration = !frame_rate_only_ && given && *given != 0.0 ? *given : fallback_duration_;
    const auto count = static_cast<long long>(packets_.size());
    const std::optional<std::string_view> pos = field(line, "pos");
    const long long position = pos ? python_int(*pos).value_or(count) : count;
    const std::string_view flags = field(line, "flags").value_or("");
    // For frame-rate-only streams, derive PTS as count/fps to avoid cumulative rounding drift.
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
    // Resolve missing timestamps: fall back to DTS, then end of previous packet.
    std::vector<Resolved> resolved;
    resolved.reserve(packets_.size());
    double next_time = 0.0;
    for (const Packet& packet : packets_) {
        const double time = packet.pts ? *packet.pts : packet.dts ? *packet.dts : next_time;
        resolved.push_back({time, packet.duration, packet.size, packet.position, packet.keyframe});
        next_time = std::max(next_time, time + packet.duration);
    }
    // Sort packets from decode order into presentation order for plotting and GOP bins.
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

// ------------------------------------------------------------------ Video reading

namespace {

// ffprobe packet fields requested by bitrate_command() and parsed by PacketList.
constexpr std::array<std::string_view, 6> bitrate_entries{"pts_time", "dts_time", "duration_time",
                                                          "size",     "pos",      "flags"};

}  // namespace

std::vector<std::string> bitrate_command(const std::string& ffprobe, const VideoInfo& info,
                                         const std::string& read_intervals) {
    std::vector<std::string> command = ffprobe_command_start(ffprobe);
    const std::vector<std::string> input = info.probe_options();
    append(command, input);
    if (!read_intervals.empty()) {
        command.insert(command.end(), {"-read_intervals", read_intervals});
    }
    std::string entries = "packet=";
    for (const std::string_view entry : bitrate_entries) {
        entries.append(entry).append(entry == bitrate_entries.back() ? "" : ",");
    }
    command.insert(command.end(), {"-select_streams", std::string(video_stream), "-show_packets", "-show_entries",
                                   entries, "-of", "compact=p=0:nk=0", platform::path_text(info.path)});
    return command;
}

namespace {

// Reads AV2 temporal units directly in decode order (display order requires
// decoding, which AV2 containers don't expose in packet headers).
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

// Attempts in-process packet listing via list_packets_here(); returns nullopt to fall back to ffprobe.
std::optional<BitrateData> bitrate_read_here(const VideoInfo& info, const CancelToken& cancel,
                                             const std::function<void(long long, long long)>& on_progress,
                                             const std::string& read_intervals) {
    PacketListing listing;
    listing.read_intervals = read_intervals;
    listing.entries.assign(bitrate_entries.begin(), bitrate_entries.end());
    listing.compact = true;
    PacketList packets(info.fps, info.timed_raw);
    const long long total = std::max(1LL, info.estimated_frame_count());
    const PacketsRead read = list_packets_here(
        info.path, info.format_name, listing, [&cancel] { return cancel.cancelled(); },
        [&](std::string_view line) {
            packets.add(line);
            if (on_progress && packets.size() % 500 == 0) {
                on_progress(static_cast<long long>(packets.size()), total);
            }
            return true;
        });
    if (read == PacketsRead::stopped) {
        cancel.throw_if_cancelled();
    }
    if (read != PacketsRead::read) {
        return std::nullopt;
    }
    BitrateData data = packets.finish(info.path);
    if (on_progress) {
        on_progress(data.frame_count(), total);
    }
    return data;
}

}  // namespace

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
    if (info.probe_options().empty()) {
        if (std::optional<BitrateData> data = bitrate_read_here(info, cancel, on_progress, read_intervals)) {
            return std::move(*data);
        }
    }
    // Keep only the last 200 stderr lines (corrupt files can log per packet).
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
        // Strip non-deterministic FFmpeg text for consistent error messages.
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
