// In-process packet listing via the bundled software decoder's libavformat,
// formatting output identically to `ffprobe -show_packets` without spawning a
// subprocess (falls back to ffprobe on unsupported containers/queries).
#pragma once

#include <cstdint>
#include <filesystem>
#include <functional>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "../../../../native/packet_facts.h"

namespace vml {

// Re-exported native packet inspection types from native/packet_facts.h.
using ::PacketFacts;
using ::PacketQuery;
using ::PacketStreams;

inline constexpr long long no_timestamp = INT64_MIN;  // FFmpeg AV_NOPTS_VALUE
// FFmpeg AV_PKT_FLAG_KEY, AV_PKT_FLAG_CORRUPT, AV_PKT_FLAG_DISCARD.
inline constexpr int packet_flag_key = 0x1, packet_flag_corrupt = 0x2, packet_flag_discard = 0x4;

// Result of in-process packet listing: completed, declined (fall back to ffprobe), or stopped.
enum class PacketsRead { read, refused, stopped };

// Streams PacketFacts batches for `path` in file order via bundled libavformat
// (returning false from `sink` or true from `stop` aborts). Returns `refused`
// with `why` when the container/query is unsupported or VML_SOFTWARE_DECODE=ffmpeg.
PacketsRead software_list_packets(const std::filesystem::path& path, const std::string& format_name,
                                  const PacketQuery& query, const std::function<bool()>& stop,
                                  const std::function<bool(const PacketFacts*, int)>& sink, std::string& why);

// Equivalent of an `ffprobe -show_packets` command's options.
struct PacketListing {
    // Stream selection (`-select_streams`: all, v:0, or V:0).
    PacketStreams streams = PacketStreams::first_video_not_picture;
    // False matches no_stream_analysis() (`-probesize 32 -analyzeduration 0`).
    bool analysed = true;
    // Passes `-export_side_data film_grain` (matching ffprobe_command_start).
    bool film_grain_option = true;
    // Optional `-read_intervals` specification ("[S]%[+][#]E", empty = full file).
    std::string read_intervals;
    // Requested `-show_entries packet=...` fields (printed in ffprobe's canonical order).
    std::vector<std::string> entries;
    // True for `-of compact=p=0:nk=0`, false for `-of csv=p=0`.
    bool compact = false;
};

// Converts `listing` into a native PacketQuery, or std::nullopt if unsupported.
std::optional<PacketQuery> packet_query(const PacketListing& listing);

// Resolve the selected fields once per listing. Reuse the caller's buffer across packets.
class PacketFormatter {
public:
    explicit PacketFormatter(const PacketListing& listing);
    const std::string& format(const PacketFacts& packet, std::string& line) const;

private:
    unsigned bits_;
    bool compact_;
};

// Reads `path` in-process and delivers each formatted ffprobe line to `on_line`.
PacketsRead list_packets_here(const std::filesystem::path& path, const std::string& format_name,
                              const PacketListing& listing, const std::function<bool()>& stop,
                              const std::function<bool(std::string_view)>& on_line);

// Convenience wrapper collecting all lines from list_packets_here() into one
// newline-delimited string, or std::nullopt if refused or stopped.
std::optional<std::string> packets_listed_here(const std::filesystem::path& path, const std::string& format_name,
                                               const PacketListing& listing, const std::function<bool()>& stop);

}  // namespace vml
