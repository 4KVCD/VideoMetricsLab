// On-disk cache (`<base>/bitrate/<sampled_hash>.npz`) for per-video packet
// bitrate data and optional frame types, validated by sampled hash plus file
// size/mtime so renamed/moved files hit cache while modified files re-scan.
#pragma once

#include <cstdint>
#include <filesystem>
#include <functional>
#include <optional>
#include <string>
#include <vector>

#include "vml/bitrate.h"
#include "vml/cancel.h"
#include "vml/video.h"

namespace vml {

struct SavedBitrate {
    VideoInfo info;
    BitrateData data;
    // Per-frame picture types (I/P/B) if fully scanned, or nullopt if not yet read.
    std::optional<std::vector<std::uint8_t>> frame_types;
};

// Returns `<base>/bitrate`.
std::filesystem::path bitrate_store_folder(const std::filesystem::path& base);

// Loads cached bitrate data for `sampled_hash` if it matches one of `identities`
// (size/mtime). Set `older_readings = true` to accept legacy entries lacking
// size/mtime (for archived comparisons whose source files may be gone).
std::optional<SavedBitrate> load_saved_bitrate(const std::filesystem::path& base, const std::string& sampled_hash,
                                               const std::filesystem::path& path,
                                               const std::vector<std::string>& identities,
                                               bool older_readings = false);

// Saves `bitrate` under `<base>/bitrate/<sampled_hash>.npz` (throws on write error).
void save_bitrate(const std::filesystem::path& base, const std::string& sampled_hash, const SavedBitrate& bitrate);

// Returns cached bitrate data if `read` is true and valid, else analyzes via
// analyze_video_bitrate() and caches if `save` is true (raw streams are never cached).
struct StoredBitrate {
    BitrateData data;
    bool from_saved = false;
};
StoredBitrate saved_or_read_bitrate(const std::string& ffprobe, const VideoInfo& info,
                                    const std::filesystem::path& base, bool read, bool save, const CancelToken& cancel,
                                    const std::function<void(long long, long long)>& on_progress = nullptr);

}  // namespace vml
