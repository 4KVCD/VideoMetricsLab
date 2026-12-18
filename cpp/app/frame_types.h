// Parses per-frame picture types (I, P, B) from packets using FFmpeg's codec parsers without
// decoding frames (~180x faster than ffprobe frame=pict_type, which decodes).
#pragma once

#include <atomic>
#include <cstdint>
#include <span>
#include <thread>
#include <optional>
#include <vector>

#include "vml/bitrate.h"
#include "vml/cancel.h"
#include "vml/video.h"

namespace vml::app {

enum FrameType : std::uint8_t { frame_type_unknown, frame_type_i, frame_type_p, frame_type_b };

// A packet as it was read.
struct ReadFrame {
    double time = 0;
    long long position = 0;
    long long size = 0;
    std::uint8_t type = frame_type_unknown;
};

// Aligns parsed packet types with BitrateData::sizes (sorting by time then file position unless
// `keep_read_order` for raw streams). Returns empty if packet counts or sizes don't match exactly.
std::vector<std::uint8_t> types_matching_frames(std::vector<ReadFrame> frames, bool keep_read_order,
                                                std::span<const long long> sizes);

// Reads packet picture types on a background thread concurrently with ffprobe so both share OS
// page cache on large remux files.
class FrameTypeReader {
public:
    // `cancel` must outlive this reader.
    FrameTypeReader(VideoInfo info, const CancelToken& cancel);
    ~FrameTypeReader();
    FrameTypeReader(const FrameTypeReader&) = delete;
    FrameTypeReader& operator=(const FrameTypeReader&) = delete;

    // Joins the reader thread and returns per-frame types matching `data`, empty vector if the
    // file completed but didn't match `data`, or std::nullopt if reading was incomplete/cancelled.
    std::optional<std::vector<std::uint8_t>> types_of(const BitrateData& data);

    bool stopping() const { return stop_ || cancel_.cancelled(); }

private:
    VideoInfo info_;
    const CancelToken& cancel_;
    std::atomic<bool> stop_ = false;
    std::vector<ReadFrame> frames_;
    [[maybe_unused]] bool read_whole_ = false;  // Unused in non-native-playback stub build
    std::thread thread_;
};

}  // namespace vml::app
