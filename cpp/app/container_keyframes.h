// Lazy per-process keyframe index for containerized HEVC/VVC/H.264 files with
// repeated packet timestamps (`always_counted_`). Counts frames from NAL
// headers without decoding so backward seeks don't re-decode from frame 0.
#pragma once

#include <cstdint>
#include <filesystem>
#include <functional>
#include <map>
#include <mutex>
#include <optional>
#include <vector>

#include "vml/raw_keyframes.h"

namespace vml::app {

enum class CountedCodec { hevc, vvc, h264 };

class ContainerKeyframes {
public:
    struct Start {
        std::int64_t place = 0;  // Packet byte offset in the file.
        std::int64_t time = 0;   // Packet PTS in stream time base.
        std::int64_t first_output = 0;
    };

    ContainerKeyframes(std::filesystem::path path, CountedCodec codec);
    ContainerKeyframes(const ContainerKeyframes&) = delete;
    ContainerKeyframes& operator=(const ContainerKeyframes&) = delete;

    // Find the last keyframe whose output reaches `frame`, scanning further
    // packets on demand. Returns nullopt on error or if `stop()` triggers.
    std::optional<Start> start_for(std::int64_t frame, const std::function<bool()>& stop);

    // Look up the first output frame number for an indexed keyframe at byte offset `place`.
    std::optional<std::int64_t> first_output_at(std::int64_t place);

private:
    const std::vector<RawKeyframe>& found_keys() const;
    bool usable() const;
    struct Scan;
    bool open(Scan& scan) const;
    bool open_file(Scan& scan) const;
    bool read_packet(Scan& scan);
    void count_h264(const Scan& scan);

    std::filesystem::path path_;
    std::mutex mutex_;
    RawKeyframes counting_;
    H264Keyframes h264_;
    CountedCodec codec_;
    std::map<std::int64_t, std::int64_t> times_;  // Keyframe PTS indexed by packet byte offset.
    // Last scanned packet position and preceding keyframe PTS for resuming.
    std::int64_t last_place_ = -1;
    std::int64_t last_key_time_ = 0;
    bool ended_ = false;
    bool failed_ = false;
};

}  // namespace vml::app
