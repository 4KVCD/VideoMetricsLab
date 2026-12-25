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

struct AVFormatContext;
struct AVPacket;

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
    ~ContainerKeyframes();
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
    void close();
    bool open();
    bool open_file();
    static int interrupted(void* self);
    bool read_packet();
    void count_h264();

    std::filesystem::path path_;
    std::mutex mutex_;
    const std::function<bool()>* stop_ = nullptr;  // Active caller's stop predicate during start_for().
    RawKeyframes counting_;
    H264Keyframes h264_;
    CountedCodec codec_;
    AVFormatContext* format_ = nullptr;
    AVPacket* packet_ = nullptr;
    int stream_ = -1;
    int length_size_ = 4;
    std::map<std::int64_t, std::int64_t> times_;  // Keyframe PTS indexed by packet byte offset.
    // Last scanned packet position and preceding keyframe PTS for resuming.
    std::int64_t last_place_ = -1;
    std::int64_t last_key_time_ = 0;
    bool ended_ = false;
    bool failed_ = false;
};

}  // namespace vml::app
