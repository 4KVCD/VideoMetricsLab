// Incremental keyframe indexer for raw Annex B VVC/HEVC bitstreams (and
// container streams with repeated timestamps), enabling exact frame-number
// seeking without decoding.
//
// Counts base-layer (layer 0) pictures from NAL headers alone, tracking each
// IRAP access unit's byte offset and first deliverable frame index (accounting
// for dropped RASL and shown RADL leading pictures).
#pragma once

#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

#include "vml/platform/paths.h"

namespace vml {

enum class RawCodec { vvc, hevc };

struct RawKeyframe {
    std::int64_t offset = 0;        // byte offset of the access unit start
    std::int64_t first_output = 0;  // 0-based index of the first frame delivered when starting here
};

class RawKeyframes {
public:
    RawKeyframes(std::filesystem::path path, RawCodec codec);

    // Returns the latest keyframe with `first_output <= frame`, scanning the
    // file incrementally as needed. Returns std::nullopt on I/O error or `stop()`.
    std::optional<RawKeyframe> start_for(std::int64_t frame, const std::function<bool()>& stop);

    // Feeds raw Annex B bytes directly (unlocked; used by unit tests).
    void scan(const std::uint8_t* bytes, std::size_t size);
    const std::vector<RawKeyframe>& keyframes() const { return keyframes_; }

    // Feeds length-prefixed container packets (MP4/MKV) tagged with `offset`,
    // followed by finish() at EOF (mutually exclusive with start_for()).
    void add_packet(std::int64_t offset, const std::uint8_t* packet, std::size_t size, int length_size);
    void finish() { close_keyframe(); }
    // False if the stream begins with non-keyframe pictures that decoders drop.
    bool usable() const { return usable_; }

private:
    // Reads the next chunk of `file` into buffer_ and scans it; returns false at EOF.
    bool read_block(std::FILE* file);
    // Scans carried prefix bytes plus `added` newly read bytes in buffer_.
    void scan_buffer(std::size_t added);
    // Processes a NAL unit at `offset` given its 2-byte header and first payload byte.
    void on_header(std::int64_t offset, const std::uint8_t* header, std::uint8_t first_payload_byte);
    void on_nal(std::int64_t offset, int type, std::uint8_t first_payload_byte);
    void on_picture(std::int64_t offset, int type);
    // Finalizes the pending IRAP keyframe once its leading pictures end.
    void close_keyframe();

    std::filesystem::path path_;
    RawCodec codec_;
    std::mutex mutex_;
    std::int64_t scanned_to_ = 0;  // bytes scanned from file so far
    bool file_ended_ = false;
    // Read buffer retaining boundary-straddling tail bytes between blocks.
    std::vector<std::uint8_t> buffer_;
    std::size_t carried_ = 0;
    std::int64_t pictures_ = 0;          // base-layer pictures seen in decode order
    std::optional<std::int64_t> unit_;   // start offset of current access unit
    bool picture_header_ = false;        // VVC: picture header NAL started current picture
    // Open IRAP keyframe whose leading RASL/RADL pictures are being counted.
    std::optional<std::int64_t> open_offset_;
    std::int64_t open_before_ = 0;
    std::int64_t open_rasl_ = 0;
    std::int64_t open_radl_ = 0;
    // True when RASL pictures are discarded (first keyframe, HEVC BLA, or post-EOS).
    bool open_drops_rasl_ = false;
    bool after_end_of_sequence_ = false;
    bool seen_keyframe_ = false;
    bool usable_ = true;
    std::vector<RawKeyframe> keyframes_;  // completed keyframes with known first_output
};

// Container-packet keyframe indexer for H.264 files with repeated timestamps:
// identifies clean random-access points (IDR or exact recovery-point I-frames)
// and counts leading pictures by timestamp. Requires an IDR first picture.
class H264Keyframes {
public:
    void add_packet(std::int64_t offset, std::int64_t time, const std::vector<std::uint8_t>& annex_b);
    void finish() { close_keyframe(); }
    bool usable() const { return usable_; }
    const std::vector<RawKeyframe>& keyframes() const { return keyframes_; }

private:
    void close_keyframe();

    std::int64_t pictures_ = 0;
    bool usable_ = true;
    // Pending keyframe whose leading pictures are being counted.
    std::optional<std::int64_t> open_offset_;
    std::int64_t open_time_ = 0;
    std::int64_t open_before_ = 0;
    std::int64_t open_leading_ = 0;
    bool open_idr_ = false;
    bool open_unclear_ = false;
    std::vector<RawKeyframe> keyframes_;
};

// Process-wide cache of keyframe maps keyed by file identity (path/size/mtime) and codec.
template <class Map, class Codec>
std::shared_ptr<Map> shared_keyframes(const std::filesystem::path& path, Codec codec) {
    const std::string key = platform::file_key(path) + '|' + std::to_string(static_cast<int>(codec));
    static std::mutex mutex;
    static std::map<std::string, std::shared_ptr<Map>> maps;
    const std::lock_guard lock(mutex);
    std::shared_ptr<Map>& map = maps[key];
    if (!map) {
        map = std::make_shared<Map>(path, codec);
    }
    return map;
}

}  // namespace vml
