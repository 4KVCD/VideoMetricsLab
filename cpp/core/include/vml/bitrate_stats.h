// A video's bitrate statistics, the Bitrate Viewer's table's figures of the
// whole stream: its length, frames, bytes, and its average, lowest and
// highest bitrate (the lowest and highest per second). One block, written
// the same way into every report that has it: the results JSON (each
// video's and the reference's "bitrate"), the score summary, saved runs, and
// the command line's bitrate --json.
#pragma once

#include <map>
#include <optional>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

namespace vml {

struct BitrateData;

struct BitrateStats {
    double duration_s = 0;  // the stream's length, from its first packet's start to its last's end
    long long frames = 0;   // its packets: one a frame
    long long bytes = 0;    // the video stream's bytes, without the container's
    double average_kbps = 0;
    double minimum_kbps = 0;  // the lowest one-second bitrate
    double maximum_kbps = 0;  // the highest

    bool operator==(const BitrateStats&) const = default;
};

// The statistics of `data`'s packets.
BitrateStats bitrate_stats(const BitrateData& data);

// The block: {"duration_s", "frames", "bytes", "average_kbps",
// "minimum_kbps", "maximum_kbps"}, kb/s to a tenth (the rates come from
// float bins, exact to a tenth at film bitrates and no finer); null for none
// (not read, or it could not be).
nlohmann::ordered_json bitrate_stats_json(const std::optional<BitrateStats>& stats);

// The block's keys, in its order.
const std::vector<std::string>& bitrate_stats_keys();

// The block read back; nothing for null or a block of another shape.
std::optional<BitrateStats> bitrate_stats_from_json(const nlohmann::json& block);

// Statistics already worked out from saved bitrates, by the file's content
// (its sampled hash, bitrate_store.h) and its size and time.
using SavedBitrateStats = std::map<std::string, std::optional<BitrateStats>>;

}  // namespace vml
