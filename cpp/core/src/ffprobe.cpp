#include "vml/ffprobe.h"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <exception>
#include <filesystem>
#include <functional>
#include <future>
#include <limits>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "ffprobe_parts.h"
#include "vml/append.h"
#include "vml/av2_probe.h"
#include "vml/ffmpeg_log.h"
#include "vml/ffmpeg_tools.h"
#include "vml/keyframe_previews.h"
#include "vml/matroska.h"
#include "vml/packet_listing.h"
#include "vml/platform/process.h"
#include "vml/platform/system.h"
#include "vml/python_text.h"

namespace vml {

using namespace ffprobe_parts;

namespace ffprobe_parts {

// Runs ffprobe with timeout and cancellation; throws ProbeError on failure or Cancelled.
std::string run_ffprobe(const std::vector<std::string>& command, const std::filesystem::path& path,
                        std::chrono::seconds limit, const CancelToken& cancel) {
    const std::string& ffprobe = command.front();
    platform::ProcessOutput output;
    try {
        output = platform::run_program(command, limit, {}, [&cancel] { return cancel.cancelled(); });
    } catch (const platform::ProcessError& error) {
        if (!platform::find_on_path(ffprobe) && !std::filesystem::exists(platform::path_from_text(ffprobe))) {
            throw ProbeError(
                "ffprobe was not found. Make sure FFmpeg is installed and on PATH, or set a custom FFmpeg folder in "
                "Settings.");
        }
        throw ProbeError("Could not start ffprobe for " + text(path) + ": " + error.what());
    }
    if (output.stopped) {
        throw Cancelled();
    }
    if (output.timed_out) {
        throw ProbeError("ffprobe timed out while reading " + text(path));
    }
    if (output.exit_code != 0) {
        std::string error = output.standard_error;
        while (!error.empty() && std::isspace(static_cast<unsigned char>(error.back()))) {
            error.pop_back();
        }
        const std::size_t start = error.find_first_not_of(" \t\r\n");
        // It says nothing where it crashed. Without what differs from run to
        // run: a video's error says it.
        const std::string said = start == std::string::npos
                                     ? "it ended with exit code " + platform::exit_code_text(output.exit_code)
                                     : repeatable_ffmpeg_text(error.substr(start));
        throw ProbeError("ffprobe failed for " + text(path) + ":\n" + said);
    }
    return output.standard_output;
}

}  // namespace ffprobe_parts

int packet_sample_seconds(long long bits_per_second) {
    constexpr double sample_bytes = 16.0 * 1024 * 1024;
    constexpr double shortest = 5;
    constexpr double longest = 120;
    if (bits_per_second <= 0) {
        return static_cast<int>(longest);
    }
    return static_cast<int>(std::clamp(std::round(sample_bytes * 8 / static_cast<double>(bits_per_second)),
                                       shortest, longest));
}

PacketSample packet_sample_from_csv(std::string_view packets, double seconds) {
    // Cap estimated container overhead at 50% (anything higher reflects gaps in
    // sampled packets rather than container framing).
    constexpr double most_overhead = 0.5;
    PacketSample sample;
    sample.seconds = seconds;
    long long all_bytes = 0;
    long long first_byte = std::numeric_limits<long long>::max();  // the span of the packets with a place
    long long past_last_byte = 0;
    int placed = 0;
    for (const std::string_view line : python_splitlines(packets)) {
        // ffprobe CSV columns are fixed in stream_index, size, pos order (plus optional side data).
        const std::size_t first = line.find(',');
        const std::size_t second = first == line.npos ? line.npos : line.find(',', first + 1);
        if (second == line.npos) {
            continue;
        }
        const std::size_t third = line.find(',', second + 1);
        const std::optional<long long> index = python_int(line.substr(0, first));
        const std::optional<long long> bytes = python_int(line.substr(first + 1, second - first - 1));
        if (!index || !bytes || *bytes < 0) {
            continue;
        }
        sample.bytes[static_cast<int>(*index)] += *bytes;
        all_bytes += *bytes;
        const std::string_view place_text =
            python_strip(third == line.npos ? line.substr(second + 1) : line.substr(second + 1, third - second - 1));
        if (const std::optional<long long> place = python_int(place_text); place && *place >= 0) {
            first_byte = std::min(first_byte, *place);
            past_last_byte = std::max(past_last_byte, *place + *bytes);
            ++placed;
        }
    }
    if (placed >= 2 && past_last_byte > first_byte + all_bytes) {
        const double span = static_cast<double>(past_last_byte - first_byte);
        sample.overhead = std::min(most_overhead, 1 - static_cast<double>(all_bytes) / span);
    }
    return sample;
}

VideoInfo probe_video(const std::filesystem::path& path, const std::string& ffprobe) {
    return probe_video(path, ffprobe, CancelToken());
}

namespace {

// Lists packets in-process when possible, otherwise shells out to ffprobe.
std::string listed_packets_text(const PacketListing& listing, const std::vector<std::string>& command,
                                const std::filesystem::path& path, const std::string& format_name,
                                std::chrono::seconds limit, const CancelToken& cancel) {
    if (std::optional<std::string> listed =
            packets_listed_here(path, format_name, listing, [&cancel] { return cancel.cancelled(); })) {
        return std::move(*listed);
    }
    cancel.throw_if_cancelled();
    return run_ffprobe(command, path, limit, cancel);
}

// Samples packets from the start of the file (packet_sample_seconds) to
// estimate non-video stream bitrates and container overhead without scanning
// the whole file. Returns nullopt on failure.
std::optional<PacketSample> sampled_packets(const std::filesystem::path& path, const std::string& format_name,
                                            long long bits_per_second, const std::string& ffprobe,
                                            const CancelToken& cancel) {
    const int seconds = packet_sample_seconds(bits_per_second);
    // Without the stream analysis first; with it where that reads nothing
    for (const bool analysed : {false, true}) {
        PacketListing listing;
        listing.streams = PacketStreams::all;
        listing.analysed = analysed;
        listing.read_intervals = "%+" + std::to_string(seconds);
        listing.entries = {"stream_index", "size", "pos"};
        std::vector<std::string> command = ffprobe_command_start(ffprobe);
        if (!analysed) {
            append(command, no_stream_analysis());
        }
        command.insert(command.end(), {"-read_intervals", listing.read_intervals, "-show_entries",
                                       "packet=stream_index,size,pos", "-of", "csv=p=0", text(path)});
        try {
            PacketSample sample = packet_sample_from_csv(
                listed_packets_text(listing, command, path, format_name, std::chrono::seconds(60), cancel), seconds);
            if (!sample.bytes.empty()) {
                return sample;
            }
        } catch (const ProbeError&) {
            // tried again with the analysis; after that, the rate stays as without the sample
        }
    }
    return std::nullopt;
}

}  // namespace

std::vector<std::string> ffprobe_command_start(const std::string& ffprobe) {
    return {ffprobe, "-v", "error", "-export_side_data", "film_grain"};
}

std::vector<std::string> no_stream_analysis() {
    return {"-probesize", "32", "-analyzeduration", "0"};  // 32: FFmpeg's least
}

bool listed_sizes_differ(std::string_view listed, int width, int height) {
    const std::string header = std::to_string(width) + "," + std::to_string(height);
    for (const std::string_view line : python_splitlines(listed)) {
        std::string_view size = python_strip(line);
        // Width and height, then a column for each kind of side data a frame has (HDR videos' do).
        const std::size_t after_width = size.find(',');
        if (const std::size_t end = after_width == size.npos ? size.npos : size.find(',', after_width + 1);
            end != size.npos) {
            size = size.substr(0, end);
        }
        if (!size.empty() && size != header) {
            return true;
        }
    }
    return false;
}

namespace {

// Detects 3:2 soft pulldown from the first 12 frames' repeat_pict flags,
// returning 24 or 24000/1001 fps (or nullopt if not soft pulldown).
std::optional<double> soft_pulldown_rate(const VideoInfo& info, const std::string& ffprobe, const CancelToken& cancel) {
    if (!may_have_soft_pulldown(info, info.field_order)) {
        return std::nullopt;
    }
    std::string listed;
    try {
        listed = run_ffprobe({ffprobe, "-v", "error", "-select_streams", std::string(video_stream), "-read_intervals",
                              "%+#12", "-show_entries", "frame=repeat_pict", "-of", "csv=p=0", text(info.path)},
                             info.path, std::chrono::seconds(30), cancel);
    } catch (const ProbeError&) {
        return std::nullopt;
    }
    if (!lists_soft_pulldown(listed)) {
        return std::nullopt;
    }
    const auto whole = [](double rate) { return rate <= 0 || std::abs(rate - std::round(rate)) < 0.001; };
    return whole(info.nominal_fps) && whole(info.average_fps) ? 24.0 : 24000.0 / 1001;
}

// The packets and pictures read to judge a file's timestamps: enough to pass
// a group of reordered pictures several times over.
constexpr const char* stamps_judged = "%+#32";

// Whether the video stream in ffprobe's JSON says its pictures are reordered
// (has_b_frames). Some H.264 files say 0 until decoded: those are not judged.
bool reorders_pictures(std::string_view probe_json) {
    const Json data = Json::parse(replace_invalid_utf8(probe_json), nullptr, false);
    const Json* streams = data.is_discarded() ? nullptr : member(data, "streams");
    const Json* video = streams != nullptr ? video_of(*streams) : nullptr;
    return video != nullptr && integer_member(*video, "has_b_frames") > 0;
}

// The listing of the video's first packets (stamps_judged; its stream is
// PacketListing's default, video_stream), as first_timestamps and
// first_shown_lead_in ask ffprobe for it, with `entry`.
PacketListing first_packets(const char* entry = "pts") {
    PacketListing listing;
    listing.read_intervals = stamps_judged;
    listing.entries = {entry};
    return listing;
}

// The first packets' or pictures' timestamps (`entry`: packet=pts or
// frame=pts); nothing when ffprobe cannot list them.
std::optional<std::vector<long long>> first_timestamps(const VideoInfo& info, const char* entry,
                                                       const std::string& ffprobe, const CancelToken& cancel) {
    // Begun as every ffprobe is (ffprobe_command_start): listing pictures decodes them.
    std::vector<std::string> command = ffprobe_command_start(ffprobe);
    command.insert(command.end(), {"-select_streams", std::string(video_stream), "-read_intervals", stamps_judged,
                                   "-show_entries", entry, "-of", "csv=p=0", text(info.path)});
    try {
        if (std::string_view(entry) == "packet=pts") {
            return listed_timestamps(listed_packets_text(first_packets(), command, info.path, info.format_name,
                                                         std::chrono::seconds(30), cancel));
        }
        return listed_timestamps(run_ffprobe(command, info.path, std::chrono::seconds(30), cancel));
    } catch (const ProbeError&) {
        return std::nullopt;
    }
}

// Detects files whose container timestamps are stored in decoding order (DTS)
// rather than display order (PTS): packet PTS strictly rises while decoded frame
// PTS goes backwards. Skipped for raw streams and non-reordered streams.
bool stamped_in_decoding_order(const VideoInfo& info, std::string_view probe_json, const std::string& ffprobe,
                               const CancelToken& cancel) {
    if (info.is_raw_stream() || !reorders_pictures(probe_json)) {
        return false;
    }
    const auto packets = first_timestamps(info, "packet=pts", ffprobe, cancel);
    if (!packets || !stamps_rise_as_stored(*packets)) {
        return false;
    }
    const auto pictures = first_timestamps(info, "frame=pts", ffprobe, cancel);
    return pictures && stamps_go_back_as_shown(*pictures);
}

}  // namespace

std::optional<std::vector<long long>> listed_timestamps(std::string_view listed) {
    std::vector<long long> stamps;
    for (const std::string_view line : python_splitlines(listed)) {
        const std::string_view stamp = python_strip(line);
        if (stamp.empty()) {
            continue;
        }
        const std::optional<long long> value = python_int(std::string(stamp));
        if (!value) {
            return std::nullopt;  // N/A: no stamp to judge by
        }
        stamps.push_back(*value);
    }
    return stamps;
}

bool stamps_rise_as_stored(const std::vector<long long>& packet_stamps) {
    constexpr std::size_t fewest_judged = 16;
    return packet_stamps.size() >= fewest_judged &&
           std::adjacent_find(packet_stamps.begin(), packet_stamps.end(), std::greater_equal<>()) ==
               packet_stamps.end();
}

bool stamps_go_back_as_shown(const std::vector<long long>& picture_stamps) {
    return std::adjacent_find(picture_stamps.begin(), picture_stamps.end(), std::greater<>()) != picture_stamps.end();
}

namespace {

// ffprobe's JSON of the file's format and streams.
std::string format_and_streams(const std::filesystem::path& path, const std::string& ffprobe,
                               const CancelToken& cancel) {
    std::vector<std::string> command = ffprobe_command_start(ffprobe);
    command.insert(command.end(), {"-print_format", "json", "-show_format", "-show_streams", text(path)});
    return run_ffprobe(command, path, std::chrono::seconds(60), cancel);
}

// Adjusts Matroska lead_in when the first stored packet isn't the earliest
// displayed picture (e.g. VVenC open-GOP leading pictures before the keyframe).
double first_shown_lead_in(const VideoInfo& info, const std::string& ffprobe, const CancelToken& cancel) {
    std::vector<std::string> command = ffprobe_command_start(ffprobe);
    command.insert(command.end(), {"-select_streams", std::string(video_stream), "-read_intervals", stamps_judged,
                                   "-show_entries", "packet=pts_time", "-of", "csv=p=0", text(info.path)});
    std::optional<double> earliest;
    try {
        earliest = earliest_listed_time(listed_packets_text(first_packets("pts_time"), command, info.path,
                                                            info.format_name, std::chrono::seconds(30), cancel));
    } catch (const ProbeError&) {
        return info.lead_in;
    }
    return earliest ? std::clamp(*earliest, 0.0, info.lead_in) : info.lead_in;
}

// Runs follow-up head probes (rate sample, timestamp order, lead-in, AV1 coded
// size, soft pulldown) concurrently to overlap ffprobe startup latency (~50 ms each).
class HeadReads {
public:
    // `sample_rate`: the packet sample for the video's rate is read too (RateSample::now).
    HeadReads(const VideoInfo& probed, std::string_view probe, const std::string& ffprobe, bool sample_rate)
        : lead_in(probed.lead_in), probed_(probed), probe_(probe), ffprobe_(ffprobe), sample_rate_(sample_rate) {}

    // One after another, as far as the stamps allow (decoding order ends the reading).
    void read_one_by_one(const CancelToken& cancel) {
        for (const Read& read : reads()) {
            read(cancel);
            if (decoding_order) {
                return;
            }
        }
    }

    // Runs all probe tasks (plus caller's `alongside` callbacks) in parallel, cancelling the rest immediately
    // if decoding-order timestamps are detected. Rethrows Cancelled or the first worker exception once joined.
    void read_at_once(const CancelToken& cancel, const std::vector<AlongsideProbe>& alongside) {
        CancelToken reading = cancel.child();
        std::vector<Read> work = reads();
        for (const AlongsideProbe& also : alongside) {
            work.emplace_back([this, &also](const CancelToken& token) { also(probed_, token); });
        }
        std::vector<std::exception_ptr> failures(work.size());
        const auto run = [&](std::size_t index) {
            try {
                work[index](reading);
                if (decoding_order) {
                    reading.cancel();
                }
            } catch (...) {
                failures[index] = std::current_exception();
            }
        };
        std::vector<std::future<void>> others;
        for (std::size_t index = 0; index + 1 < work.size(); ++index) {
            others.push_back(std::async(std::launch::async, run, index));
        }
        if (!work.empty()) {
            run(work.size() - 1);
        }
        for (const std::future<void>& other : others) {
            other.wait();
        }
        cancel.throw_if_cancelled();
        if (decoding_order) {
            return;  // the others were ended for it: what they threw says nothing
        }
        for (const std::exception_ptr& failure : failures) {
            if (failure) {
                std::rethrow_exception(failure);
            }
        }
    }

    // The answers, as probe_video takes them.
    std::atomic<bool> decoding_order = false;
    std::optional<PacketSample> sample;
    double lead_in;
    bool coded_at_another_size = false;
    bool lcevc = false;
    std::optional<double> soft_pulldown_fps;

private:
    using Read = std::function<void(const CancelToken&)>;

    // The reads this video needs, in the order they were made one by one.
    std::vector<Read> reads() {
        std::vector<Read> needed;
        if (sample_rate_) {
            needed.emplace_back([this](const CancelToken& cancel) {
                sample = sampled_packets(probed_.path, probed_.format_name, probed_.bit_rate, ffprobe_, cancel);
            });
        }
        needed.emplace_back([this](const CancelToken& cancel) {
            decoding_order = stamped_in_decoding_order(probed_, probe_, ffprobe_, cancel);
        });
        if (probed_.lead_in > 0.0) {
            needed.emplace_back([this](const CancelToken& cancel) { lead_in = first_shown_lead_in(probed_, ffprobe_, cancel); });
        }
        const auto codec = ascii_lower(probed_.codec_name);
        if (codec == "h264" || codec == "hevc" || codec == "vvc" || codec == "av1") {
            needed.emplace_back([this](const CancelToken& cancel) {
                try {
                    // Container headers often describe only the base layer. Look at decoded SEI
                    // before choosing a decoder, scale, cache identity or comparison size.
                    const auto listed = run_ffprobe(
                        {ffprobe_, "-v", "error", "-threads", "1", "-select_streams", std::string(video_stream),
                         "-read_intervals", probed_.codec_name == "av1" ? "%+#8" : "%+#4", "-show_entries",
                         "frame=width,height:frame_side_data=side_data_type:stream_group=type",
                         "-of", "csv=p=0", text(probed_.path)}, probed_.path, std::chrono::seconds(30), cancel);
                    lcevc = listed.find("LCEVC") != std::string::npos;
                    if (probed_.codec_name == "av1") {
                        coded_at_another_size = listed_sizes_differ(listed, probed_.width, probed_.height);
                    }
                } catch (const ProbeError&) {
                    cancel.throw_if_cancelled();  // Native-only codecs may not decode in ffprobe.
                }
            });
        }
        if (may_have_soft_pulldown(probed_, probed_.field_order)) {
            needed.emplace_back(
                [this](const CancelToken& cancel) { soft_pulldown_fps = soft_pulldown_rate(probed_, ffprobe_, cancel); });
        }
        return needed;
    }

    const VideoInfo& probed_;
    std::string_view probe_;
    const std::string& ffprobe_;
    bool sample_rate_;
};

}  // namespace

std::optional<double> earliest_listed_time(std::string_view listed) {
    std::optional<double> earliest;
    for (const std::string_view line : python_splitlines(listed)) {
        const std::optional<double> time = python_float(python_strip(line));
        if (time && std::isfinite(*time) && (!earliest || *time < *earliest)) {
            earliest = time;
        }
    }
    return earliest;
}

bool needs_rate_sample(const VideoInfo& info) {
    return (info.bit_rate_whole_file || info.bit_rate_estimated) && !info.is_raw_stream();
}

std::optional<VideoInfo> sampled_video_rate(const std::filesystem::path& path, const ProbeForRateSample& read,
                                            const std::string& ffprobe, const CancelToken& cancel) {
    if (is_av2_file(path)) {
        return std::nullopt;  // ffprobe cannot read AV2
    }
    try {
        const VideoInfo info = video_info_from_probe(path, read.probe, std::nullopt, read.writer);
        if (const std::optional<PacketSample> sample =
                sampled_packets(path, info.format_name, info.bit_rate, ffprobe, cancel)) {
            return video_info_from_probe(path, read.probe, sample, read.writer);
        }
    } catch (const ProbeError&) {
        // The file changed or went since it was read: its rate stays.
    }
    return std::nullopt;
}

VideoInfo probe_video(const std::filesystem::path& path, const std::string& ffprobe, const CancelToken& cancel,
                      RateSample rate_sample, ProbeForRateSample* for_sample,
                      const std::vector<AlongsideProbe>& alongside) {
    if (is_av2_file(path)) {
        return probe_av2(path, cancel);  // ffprobe cannot read AV2
    }
    const auto native = raw_metadata(path, cancel);
    const std::string probe = native ? *native : format_and_streams(path, ffprobe, cancel);
    const std::optional<std::string> writer = matroska_writing_app(path);
    const VideoInfo probed = video_info_from_probe(path, probe, std::nullopt, writer);
    const bool sampled_now = rate_sample == RateSample::now && needs_rate_sample(probed);
    if (!sampled_now && for_sample != nullptr && needs_rate_sample(probed)) {
        *for_sample = {probe, writer};
    }
    HeadReads reads(probed, probe, ffprobe, sampled_now);
    // Raw streams run sequentially so soft-pulldown fps is detected before the caller applies --fps.
    if (probed.is_raw_stream()) {
        reads.read_one_by_one(cancel);
    } else {
        reads.read_at_once(cancel, alongside);
    }
    if (reads.decoding_order) {
        throw ProbeError(text(path) +
                         " has its timestamps in decoding order, not in the order its pictures are shown (a raw "
                         "stream copied into a container with no timestamps of its own), so its pictures cannot be "
                         "placed. Add the raw stream instead, or mux it with a tool that writes the pictures' "
                         "display times.");
    }
    // If the container omits video bitrate, apply the packet-sampled bitrate estimate.
    VideoInfo info = reads.sample ? video_info_from_probe(path, probe, reads.sample, writer) : probed;
    if (reads.lcevc) {
        std::vector<unsigned char> luma;
        std::string why;
        const auto picture = software_keyframe_luma(
            path, 0, [&] { return cancel.cancelled(); },
            [&](int width, int height, std::string_view format) {
                info.width = width;
                info.height = height;
                info.pix_fmt = format;
                luma.resize(static_cast<std::size_t>(width) * height);
                return luma.data();
            }, why);
        cancel.throw_if_cancelled();
        if (picture != KeyframeLuma::picture) {
            throw ProbeError("Cannot reconstruct the LCEVC enhancement layer of " + text(path) + ": " + why);
        }
        info.lcevc = true;
    }
    info.lead_in = reads.lead_in;
    info.coded_at_another_size = reads.coded_at_another_size;
    if (reads.soft_pulldown_fps) {
        info.fps = *reads.soft_pulldown_fps;
        info.soft_pulldown = true;
    }
    return info;
}

bool may_have_soft_pulldown(const VideoInfo& info, std::string_view field_order) {
    const std::string codec = ascii_lower(info.codec_name);
    const bool flagged =
        codec == "mpeg2video" || codec == "vc1" ||
        (codec == "h264" && !field_order.empty() && field_order != "progressive" && field_order != "unknown");
    // A stream with soft pulldown states 29.97 (or 30); its 3:2-spaced times
    // read as 59.94 (r_frame_rate in MPEG-TS, MPEG-PS and MP4).
    const auto field_rate = [](double rate) {
        for (const double field_pairs : {30.0, 30000.0 / 1001}) {
            if (std::abs(rate - field_pairs) < 0.01 || std::abs(rate - 2 * field_pairs) < 0.01) {
                return true;
            }
        }
        return false;
    };
    return flagged && !info.is_raw_stream() && (field_rate(info.nominal_fps) || field_rate(info.average_fps));
}

bool lists_soft_pulldown(std::string_view listed) {
    int pictures = 0;
    int repeating = 0;
    for (const std::string_view line : python_splitlines(listed)) {
        // "1," or "0": a picture's repeat_pict, with a comma for any side data.
        const std::string_view field = python_strip(line.substr(0, line.find(',')));
        if (field.empty()) {
            continue;
        }
        const std::optional<long long> repeat = python_int(field);
        if (!repeat || *repeat < 0 || *repeat > 1) {
            return false;  // frame doubling or tripling, or no number: not 3:2 pulldown
        }
        ++pictures;
        repeating += static_cast<int>(*repeat);
    }
    return pictures >= 6 && 3 * repeating >= pictures && 3 * repeating <= 2 * pictures;
}

}  // namespace vml
