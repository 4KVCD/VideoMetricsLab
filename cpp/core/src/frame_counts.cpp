// How many frames a video has and when they start and end, as its file states them
// or its packets count (ffprobe.h).

#include "vml/ffprobe.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "ffprobe_parts.h"
#include "vml/app_log.h"
#include "vml/ffmpeg_tools.h"
#include "vml/number_format.h"
#include "vml/python_text.h"

namespace vml {

using namespace ffprobe_parts;

std::optional<long long> stated_frame_count(const std::filesystem::path& path, const std::string& ffprobe,
                                            const CancelToken& cancel) {
    std::vector<std::string> command = ffprobe_command_start(ffprobe);
    command.insert(command.end(),
                   {"-select_streams", std::string(video_stream), "-print_format", "json", "-show_entries",
                    "stream=nb_frames:stream_tags=NUMBER_OF_FRAMES,NUMBER_OF_FRAMES-eng", text(path)});
    const Json probe = Json::parse(run_ffprobe(command, path, std::chrono::seconds(60), cancel));
    const Json* streams = member(probe, "streams");
    if (streams == nullptr || streams->empty()) {
        return std::nullopt;
    }
    const auto count_in = [](const Json& holder, const char* key) -> std::optional<long long> {
        const Json* value = member(holder, key);
        return value != nullptr && value->is_string() ? python_int(value->get_ref<const std::string&>())
                                                      : std::optional<long long>();
    };
    const Json& stream = streams->at(0);
    if (const std::optional<long long> count = count_in(stream, "nb_frames"); count && *count > 0) {
        return count;
    }
    const Json* tags = member(stream, "tags");
    if (tags == nullptr) {
        return std::nullopt;
    }
    for (const char* key : {"NUMBER_OF_FRAMES", "NUMBER_OF_FRAMES-eng"}) {
        if (const std::optional<long long> count = count_in(*tags, key); count && *count > 0) {
            return count;
        }
    }
    return std::nullopt;
}

long long count_video_packets(const std::filesystem::path& path, const std::string& ffprobe,
                              const CancelToken& cancel) {
    std::vector<std::string> command = ffprobe_command_start(ffprobe);
    command.insert(command.end(), {"-select_streams", std::string(video_stream), "-count_packets", "-print_format",
                                   "json", "-show_entries", "stream=nb_read_packets", text(path)});
    const Json probe = Json::parse(run_ffprobe(command, path, std::chrono::minutes(5), cancel));
    const Json* streams = member(probe, "streams");
    const Json* packets = streams != nullptr && !streams->empty() ? member(streams->at(0), "nb_read_packets") : nullptr;
    return packets != nullptr && packets->is_string()
               ? python_int(packets->get_ref<const std::string&>()).value_or(0)
               : 0;
}

std::optional<double> latest_packet_end(std::string_view listed) {
    std::optional<double> latest;
    for (const std::string_view line : python_splitlines(listed)) {
        const std::string_view row = python_strip(line);
        const std::size_t comma = row.find(',');
        const std::optional<double> pts = python_float(row.substr(0, comma));
        if (!pts) {
            continue;  // N/A: a picture no decoder shows
        }
        const std::optional<double> duration =
            comma == std::string_view::npos ? std::nullopt : python_float(python_strip(row.substr(comma + 1)));
        const double end = *pts + duration.value_or(0.0);
        latest = std::max(latest.value_or(end), end);
    }
    return latest;
}

std::optional<double> last_frame_end(const std::filesystem::path& path, double stated_end, const std::string& ffprobe,
                                     const CancelToken& cancel) {
    // From ten seconds before the end: a seek there, then a few hundred
    // packets read, for a film as for a clip.
    std::vector<std::string> command = ffprobe_command_start(ffprobe);
    command.insert(command.end(), {"-select_streams", std::string(video_stream), "-read_intervals",
                                   format_fixed(std::max(0.0, stated_end - 10.0), 3) + "%", "-show_entries",
                                   "packet=pts_time,duration_time", "-of", "csv=p=0", text(path)});
    try {
        const std::string listed = run_ffprobe(command, path, std::chrono::seconds(60), cancel);
        const std::optional<double> latest = latest_packet_end(listed);
        if (!latest) {
            logger.warning("The last frame of " + text(path) + " could not be read: ffprobe listed " +
                           (listed.empty() ? std::string("no packets") : "no packet with a time") + " from " +
                           format_fixed(std::max(0.0, stated_end - 10.0), 3) + " s");
        }
        return latest;
    } catch (const ProbeError& error) {
        logger.warning("The last frame of " + text(path) + " could not be read: " + error.what());
        return std::nullopt;
    }
}

std::optional<double> video_start_time(const std::filesystem::path& path, const std::string& ffprobe,
                                       const CancelToken& cancel) {
    std::vector<std::string> command = ffprobe_command_start(ffprobe);
    command.insert(command.end(), {"-select_streams", std::string(video_stream), "-show_entries", "stream=start_time",
                                   "-of", "default=noprint_wrappers=1:nokey=1", text(path)});
    try {
        const std::optional<double> start =
            python_float(python_strip(run_ffprobe(command, path, std::chrono::seconds(60), cancel)));
        return start && std::isfinite(*start) ? start : std::nullopt;
    } catch (const ProbeError& error) {
        logger.warning("The start time of " + text(path) + " could not be read: " + error.what());
        return std::nullopt;
    }
}

std::optional<double> length_counts_from(const VideoInfo& video, std::optional<double> start_time) {
    if (video.format_name.find("matroska") != std::string::npos) {
        return video.lead_in;
    }
    return start_time;
}

namespace {

// In ffprobe's listing of packets (listed_packets), those flagged to be
// discarded, those with neither a presentation nor a decoding time, and the
// rest; and whether the file is Matroska. A stream cut by copying can begin
// with pictures that refer to ones before the cut (an open GOP's leading
// pictures): MP4 gives them a time before the start and the discard flag,
// Matroska neither time, and no decoder delivers them. Matroska gives a
// track stored as AVI stores it (VFW mode: from an AVI, or a Blu-ray's VC-1)
// a decoding time alone on its pictures before their B-frames, and AVI and
// bare elementary streams give some or all packets no time at all: each of
// those is a picture shown.
struct PacketTally {
    long long timed = 0;
    long long untimed = 0;
    long long discarded = 0;
    bool matroska = false;

    long long unshown() const { return discarded + (matroska ? untimed : 0); }
    long long shown() const { return timed + (matroska ? 0 : untimed); }
};

PacketTally tally_packets(std::string_view listed) {
    PacketTally tally;
    std::size_t start = 0;
    while (start < listed.size()) {
        std::size_t end = listed.find('\n', start);
        end = end == std::string_view::npos ? listed.size() : end;
        std::string_view line(listed.data() + start, end - start);
        while (!line.empty() && (line.back() == '\r' || line.back() == ' ')) {
            line.remove_suffix(1);
        }
        start = end + 1;
        if (line.starts_with("format,")) {
            tally.matroska = line.find("matroska") != std::string_view::npos;
            continue;
        }
        if (line.starts_with("packet,")) {
            line.remove_prefix(7);
        }
        if (line.empty()) {
            continue;
        }
        // "pts,dts,flags"
        std::array<std::string_view, 3> fields{};
        for (std::string_view& field : fields) {
            const std::size_t comma = line.find(',');
            field = line.substr(0, comma);
            line = comma == std::string_view::npos ? std::string_view() : line.substr(comma + 1);
        }
        const auto no_time = [](std::string_view time) { return time.empty() || time == "N/A"; };
        if (fields[2].find('D') != std::string_view::npos) {
            ++tally.discarded;
        } else if (no_time(fields[0]) && no_time(fields[1])) {
            ++tally.untimed;
        } else {
            ++tally.timed;
        }
    }
    return tally;
}

// The packets' "pts,dts,flags" listing of `path`'s video (video_stream), the
// first `first_packets` of them when above 0, otherwise all, then its
// "format_name": each line with its section's name (csv=p=1).
std::string listed_packets(const std::filesystem::path& path, const std::string& ffprobe, int first_packets,
                           const CancelToken& cancel) {
    std::vector<std::string> command = ffprobe_command_start(ffprobe);
    command.insert(command.end(), {"-select_streams", std::string(video_stream)});
    if (first_packets > 0) {
        command.insert(command.end(), {"-read_intervals", "%+#" + std::to_string(first_packets)});
    }
    command.insert(command.end(),
                   {"-show_entries", "packet=pts,dts,flags:format=format_name", "-print_format", "csv=p=1", text(path)});
    // A film on a network drive is read through: minutes, not seconds
    return run_ffprobe(command, path, first_packets > 0 ? std::chrono::seconds(60) : std::chrono::minutes(30),
                       cancel);
}

}  // namespace

std::optional<long long> trusted_frame_count_in(std::string_view probe_json) {
    const Json probe = Json::parse(probe_json, nullptr, false);
    if (probe.is_discarded()) {
        return std::nullopt;
    }
    const Json* streams = member(probe, "streams");
    if (streams == nullptr || streams->empty()) {
        return std::nullopt;
    }
    const auto count_in = [](const Json& holder, const char* key) -> std::optional<long long> {
        const Json* value = member(holder, key);
        return value != nullptr && value->is_string() ? python_int(value->get_ref<const std::string&>())
                                                      : std::optional<long long>();
    };
    const Json& stream = streams->at(0);
    const Json* format = member(probe, "format");
    // An MP4's (or MOV's) samples, each a picture. AVI's count includes the
    // empty frames that stand for a variable rate's gaps, which no decoder
    // delivers, and other containers' are not checked: not stated.
    const bool mp4 = format != nullptr && string_member(*format, "format_name").find("mov") != std::string::npos;
    std::optional<long long> stated = mp4 ? count_in(stream, "nb_frames") : std::nullopt;
    if (!stated || *stated <= 0) {
        stated.reset();
        // FFmpeg copies a stream's tags into what it writes as they were
        const Json* format_tags = format != nullptr ? member(*format, "tags") : nullptr;
        if (format_tags != nullptr) {
            for (const char* key : {"encoder", "ENCODER"}) {
                const Json* encoder = member(*format_tags, key);
                if (encoder != nullptr && encoder->is_string() &&
                    encoder->get_ref<const std::string&>().starts_with("Lavf")) {
                    return std::nullopt;
                }
            }
        }
        if (const Json* tags = member(stream, "tags")) {
            for (const char* key : {"NUMBER_OF_FRAMES", "NUMBER_OF_FRAMES-eng"}) {
                if (const std::optional<long long> count = count_in(*tags, key); count && *count > 0) {
                    stated = count;
                    break;
                }
            }
        }
    }
    return stated;
}

std::optional<long long> trusted_frame_count(const std::filesystem::path& path, const std::string& ffprobe,
                                             const CancelToken& cancel) {
    std::vector<std::string> command = ffprobe_command_start(ffprobe);
    command.insert(command.end(),
                   {"-select_streams", std::string(video_stream), "-print_format", "json", "-show_entries",
                    "stream=nb_frames:stream_tags=NUMBER_OF_FRAMES,NUMBER_OF_FRAMES-eng:"
                    "format=format_name:format_tags=encoder,ENCODER",
                    text(path)});
    const std::optional<long long> stated =
        trusted_frame_count_in(run_ffprobe(command, path, std::chrono::seconds(60), cancel));
    if (!stated) {
        return std::nullopt;
    }
    return stated_count_shown(*stated, listed_packets(path, ffprobe, 64, cancel));
}

std::optional<long long> stated_count_shown(long long stated, std::string_view first_listed) {
    // A count states every picture stored: less the leading pictures a cut
    // left, which are only at the start, read from its first packets.
    const PacketTally first = tally_packets(first_listed);
    if (first.shown() == 0) {
        // All of them unshown (an MP4 cut by copying far from a keyframe):
        // more may follow, so what the count holds is not known.
        return std::nullopt;
    }
    return stated - first.unshown();
}

long long shown_video_packets_in(std::string_view listed) {
    return tally_packets(listed).shown();
}

long long count_shown_video_packets(const std::filesystem::path& path, const std::string& ffprobe,
                                    const CancelToken& cancel) {
    return shown_video_packets_in(listed_packets(path, ffprobe, 0, cancel));
}

}  // namespace vml
