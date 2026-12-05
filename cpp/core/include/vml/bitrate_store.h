// The bitrate saved with the saved scores (metric_cache.h): each video file's
// packets as the Bitrate tab reads them (bitrate.h), so that a file read
// once is not read again, and its bitrate graphs can be drawn after the file
// has gone. A file is known by its content (sampled_file_hash) with its size
// and modification time: renamed, moved, or copied keeping its time, it keeps
// its saved bitrate; a remux, whose packets are its container's, and a file
// written or touched since (the sampled hash cannot tell a change between its
// samples), are read again.
//
// <base>/bitrate/<sampled hash>.npz, beside the scores' v2 folder (the Python
// app does not read it): the packets' times, durations, sizes and keyframes,
// the frame types where they were read (the window reads them; the command
// line does not), and the video's details.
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
    // A type per frame, or none where the file, read to its end, gives none
    // that match; not read to its end, or not read at all (the command
    // line's reading): nothing, and the app reads them again.
    std::optional<std::vector<std::uint8_t>> frame_types;
};

// The folder the bitrate is saved in under `base`.
std::filesystem::path bitrate_store_folder(const std::filesystem::path& base);

// The bitrate saved for the file of `sampled_hash`, its data's path `path`
// (the file's as it is named now); nothing when none is saved or it cannot
// be read, and where the file it was read from had another size or time
// than each of `identities` (file_identity's texts of the file wanted: the
// one at a path now, or those a comparison was scored with or confirmed
// since; none that names a readable file: not compared). A reading saved
// without them (an older version's) is taken only with `older_readings`:
// for a comparison's file, which may be gone and not read again; a file
// there now is read again.
std::optional<SavedBitrate> load_saved_bitrate(const std::filesystem::path& base, const std::string& sampled_hash,
                                               const std::filesystem::path& path,
                                               const std::vector<std::string>& identities,
                                               bool older_readings = false);

// Saves `bitrate` for the file of `sampled_hash`. Throws when the file
// cannot be written.
void save_bitrate(const std::filesystem::path& base, const std::string& sampled_hash, const SavedBitrate& bitrate);

// A file's packets as the Bitrate tab reads them (analyze_video_bitrate),
// for the command line: those saved under `base` for it where `read`, else
// read with ffprobe and saved there where `save` (one that cannot be saved
// is read again next time); no folder: neither. A raw stream, whose times
// come from the frame rate it is read at, is always read and never saved.
// `from_saved` says which. Throws BitrateError when they cannot be read,
// Cancelled once `cancel` is.
struct StoredBitrate {
    BitrateData data;
    bool from_saved = false;
};
StoredBitrate saved_or_read_bitrate(const std::string& ffprobe, const VideoInfo& info,
                                    const std::filesystem::path& base, bool read, bool save, const CancelToken& cancel,
                                    const std::function<void(long long, long long)>& on_progress = nullptr);

}  // namespace vml
