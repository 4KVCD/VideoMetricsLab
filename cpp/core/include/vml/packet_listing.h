// A video's packets as an ffprobe packet listing prints them (-show_packets
// with -show_entries packet=...), read in this process by the software
// decoder's libavformat where it reads them as ffprobe does: no program
// started. The callers keep their ffprobe commands for what is left to
// ffprobe, and read both the same way, as ffprobe's text.
#pragma once

#include <cstdint>
#include <filesystem>
#include <functional>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "packet_facts.h"

namespace vml {

// The software decoder library's own types (native/packet_facts.h): one packet, the streams listed, and an
// ffprobe packet listing's options.
using ::PacketFacts;
using ::PacketQuery;
using ::PacketStreams;

inline constexpr long long no_timestamp = INT64_MIN;  // FFmpeg's AV_NOPTS_VALUE
// FFmpeg's AV_PKT_FLAG_KEY, _CORRUPT and _DISCARD
inline constexpr int packet_flag_key = 0x1, packet_flag_corrupt = 0x2, packet_flag_discard = 0x4;

// How software_list_packets went: every packet given; left to ffprobe (why
// says why); stopped by `stop` or by `sink`.
enum class PacketsRead { read, refused, stopped };

// The packets an ffprobe packet listing with `query`'s options lists for
// `path`, read in this process by the software decoder's libavformat as
// fftools/ffprobe.c reads them: no program started, no text. `sink` gets
// them in batches, in the file's order; false stops. `stop` is asked
// between packets. Refused where ffprobe would fail (it is asked then, for
// its own error) or where FFmpeg here might read the file otherwise:
// `format_name` (ffprobe's name of its format; empty: not known, then
// Matroska, MP4 and MPEG-TS only) not the demuxer here, a stream FFmpeg
// here has no parser for, every stream or a seek asked of a file other
// than Matroska or MP4, libavformat not bundled, or VML_SOFTWARE_DECODE
// set to ffmpeg (nvf_list_packets in native/software_frames.cpp).
PacketsRead software_list_packets(const std::filesystem::path& path, const std::string& format_name,
                                  const PacketQuery& query, const std::function<bool()>& stop,
                                  const std::function<bool(const PacketFacts*, int)>& sink, std::string& why);

// An ffprobe packet listing's options, as its command gives them.
struct PacketListing {
    // -select_streams: none (every stream), v:0 or V:0
    PacketStreams streams = PacketStreams::first_video_not_picture;
    // false: no_stream_analysis() (-probesize 32 -analyzeduration 0)
    bool analysed = true;
    // ffprobe_command_start's -export_side_data film_grain
    bool film_grain_option = true;
    // -read_intervals, one interval as the app writes them ("[S]%[+][#]E",
    // S and E in seconds), or none: the whole file
    std::string read_intervals;
    // -show_entries packet=..., in any order (ffprobe prints them in its
    // own): stream_index, pts, pts_time, dts, dts_time, duration,
    // duration_time, size, pos, flags
    std::vector<std::string> entries;
    // -of compact=p=0:nk=0 ("key=value|..."), else -of csv=p=0 ("value,...")
    bool compact = false;
};

// `listing`'s options as nvf_list_packets takes them: its interval as
// ffprobe's parse_read_interval reads it (av_parse_time's microseconds).
// Nothing for an interval or entry the app does not write.
std::optional<PacketQuery> packet_query(const PacketListing& listing);

// A packet's line as `listing` has ffprobe print it (show_packet in
// fftools/ffprobe.c): times as print_time gives them (seconds, "%f" in the
// C locale; N/A for none, and for a duration of 0), timestamps N/A where
// none, pos N/A where unknown, flags K, D and C, and a separator at the end
// where the packet carries side data (its list, empty). Written into
// `line`, which is returned.
const std::string& packet_line(const PacketFacts& packet, const PacketListing& listing, std::string& line);

// The lines `listing` has ffprobe print for `path`, each given to `on_line`
// as it is read here (software_list_packets; `format_name`: ffprobe's name
// of the file's format, or empty where not known). How it went: read;
// refused, left to ffprobe (logged with why); or stopped by `stop` or by
// `on_line` returning false.
PacketsRead list_packets_here(const std::filesystem::path& path, const std::string& format_name,
                              const PacketListing& listing, const std::function<bool()>& stop,
                              const std::function<bool(std::string_view)>& on_line);

// Every line list_packets_here gives, each ended by '\n' (as ffprobe's
// output is read); nothing where the listing is left to ffprobe or stopped.
std::optional<std::string> packets_listed_here(const std::filesystem::path& path, const std::string& format_name,
                                               const PacketListing& listing, const std::function<bool()>& stop);

}  // namespace vml
