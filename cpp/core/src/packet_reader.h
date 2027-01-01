// Packet sources for in-app decoders (GpuFrameStream) and range-seek verification.
// Private to vml_core (in vml::frames_parts). Implementations live in packet_reader.cpp.
#pragma once

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <exception>
#include <filesystem>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include "vml/av2_stream.h"
#include "vml/cancel.h"
#include "vml/frame_sync.h"
#include "vml/picture_checks.h"
#include "vml/platform/pipe.h"
#include "vml/platform/process.h"
#include "vml/range_seek.h"

namespace vml {

// Builds the FFmpeg command that stream-copies the first video stream: raw packet
// payloads go to stdout (-f data) and per-packet metadata goes to `listing_pipe` (-f framecrc).
// `input_options` precede -i (e.g. frame rate for raw bitstreams).
std::vector<std::string> packet_reader_command(const std::string& ffmpeg, const std::filesystem::path& video,
                                               std::string_view codec, const std::string& listing_pipe,
                                               const std::vector<std::string>& input_options = {});

}  // namespace vml

struct AVPacket;

namespace vml::frames_parts {

// Packet flags (matching AV_PKT_FLAG_KEY / DISCARD) plus an internal flag for
// packets decoded for reference/state that produce no output picture (LeadingPictures::hide).
constexpr int key_flag = 0x1, discard_flag = 0x4, no_picture_flag = 0x10000;
// Buffer sizes for the raw packet stdout pipe and the framecrc metadata pipe.
constexpr std::size_t packet_pipe_bytes = 8 * 1024 * 1024;
constexpr std::size_t listing_pipe_bytes = 1024 * 1024;

// Abstract source of decode-order elementary packets for the decoder feeder thread:
// in-process elementary streams, FFmpeg stream-copy or the built-in AV2 reader.
class PacketSource {
public:
    virtual ~PacketSource() = default;
    // Starts reading. Throws platform::ProcessError.
    virtual void start() = 0;
    // Reads the next packet into `data`, `pts`, and `flags` (key_flag, discard_flag,
    // no_picture_flag). Returns false at EOF; throws GpuDecodeFailedError on error.
    virtual bool next(std::vector<std::uint8_t>& data, long long& pts, int& flags) = 0;
    // A direct reader can lend its packet until the next read.
    virtual std::span<const std::uint8_t> payload(const std::vector<std::uint8_t>& data) const { return data; }
    // The packet itself, where payload() is just its data, so that a decoder can take a reference to it instead of a
    // copy; nullptr otherwise.
    virtual const AVPacket* packet() const { return nullptr; }
    // Container configuration for a direct decoder, available as soon as the source opens.
    virtual std::span<const std::uint8_t> decoder_header() const { return {}; }
    // Some containers supply only decode timestamps. Pair those ticks in display order.
    virtual bool decode_order_ticks() const { return false; }
    // Stops reading; safe to call from another thread or more than once.
    // Subsequent next() calls return false without error.
    virtual void close() = 0;
    // The last call of the thread that calls next(): ends what still reads for it, waiting for a read under way.
    virtual void finish() {}
    // Waits up to 60 s for the stream's packet time base; returns nullopt if unknown.
    // Throws Cancelled if cancelled while waiting.
    virtual std::optional<Rational> wait_time_base(const CancelToken& cancel) = 0;
};

// Returns an opened reader, or nullptr to keep the FFmpeg stream-copy path.
std::unique_ptr<PacketSource> direct_packets(const VideoInfo& info, const std::optional<RangeSeek>& seek,
                                             std::optional<double> window = std::nullopt);

// Helpers implemented in packet_reader.cpp (extradata and Annex B parameter-set handling).
std::vector<unsigned char> extradata(const std::string& ffprobe, const std::filesystem::path& video);
bool is_annex_b(std::span<const std::uint8_t> extradata);
bool has_parameter_sets(std::string_view codec, std::span<const std::uint8_t> packet);
std::vector<unsigned char> annex_b_parameter_sets(std::string_view codec, const std::vector<unsigned char>& extradata);
std::vector<unsigned char> configuration(const std::string& ffprobe, const std::filesystem::path& video,
                                         std::string_view codec);

// Streams video packets out of a container via FFmpeg stream-copy: payloads arrive
// on stdout (-f data) while timestamps, sizes, and flags arrive on a separate
// framecrc pipe drained by a background thread so neither pipe deadlocks the other.
class PacketReader : public PacketSource {
public:
    // `untimed`: raw bitstream read with synthetic timestamps from packet durations.
    PacketReader(const std::string& ffmpeg, const std::filesystem::path& video, std::string_view codec,
                 const std::vector<std::string>& input_options = {}, bool untimed = false);
    ~PacketReader() override;

    PacketReader(const PacketReader&) = delete;
    PacketReader& operator=(const PacketReader&) = delete;

    // Enables stream parameter-set normalization (matching FFmpeg's own decoding:
    // start from container extradata, then preserve newer in-band sets; issue #23).
    // Uses `ffprobe` lazily to inspect extradata when needed.
    void decode_with_stream_parameter_sets(const std::string& ffprobe) { ffprobe_ = ffprobe; }

    // Launches FFmpeg and the background framecrc listing thread. Throws platform::ProcessError.
    void start() override;

    // Starts FFmpeg attached to `cancel` so pause/cancel controls the child process.
    // On cancellation, next() fails and the caller checks `cancel`.
    void start_within(const CancelToken& cancel);

    // Number of leading-picture packets skipped or hidden so far (LeadingPictures).
    int leading_passed_over() const { return leading_.skipped(); }

    // Reads the next decode-order packet into `data`, `pts`, and `flags`, skipping
    // leading RASL pictures that FFmpeg's decoder drops. Returns false at EOF once
    // FFmpeg exits cleanly without rewriting timestamps. Throws GpuDecodeFailedError.
    bool next(std::vector<std::uint8_t>& data, long long& pts, int& flags) override;

    // Terminates FFmpeg and unblocks the listing thread; thread-safe and idempotent.
    void close() override;

    // Waits up to 60 s for the framecrc header's "#tb" line; returns nullopt if absent.
    // Throws Cancelled if cancelled while waiting.
    std::optional<Rational> wait_time_base(const CancelToken& cancel) override;

private:
    struct Listed {
        long long pts;
        long long duration;
        long long size;
        int flags;
    };

    // Stream extradata summary from the framecrc header: "#extradata 0: 84, 0x31ed0d9d".
    struct ListedConfiguration {
        std::size_t size;
        std::uint32_t adler;  // Adler-32 seeded with 0 (matching framecrc)
    };

    void keep_stream_parameter_sets(std::vector<std::uint8_t>& data);
    std::optional<Listed> next_listed();
    void read_packet(const Listed& item, std::vector<std::uint8_t>& data);
    LeadingPictures::Verdict leading_verdict(const std::vector<std::uint8_t>& data);
    void read_listing();
    void take_listing_line(std::string_view line, std::optional<long long>& last_dts);
    void take_header_line(std::string_view line);
    void note_error_line(std::string_view written);
    std::optional<std::string> timestamp_warning();
    std::string error_text();
    bool end_of_packets();

    platform::InboundPipe listing_pipe_;
    std::vector<std::string> command_;
    std::mutex mutex_;
    std::condition_variable listed_;
    std::deque<Listed> listing_;
    bool listing_ended_ = false;
    std::optional<Rational> time_base_;  // parsed from the framecrc "#tb" header
    std::exception_ptr listing_error_;
    std::vector<std::string> error_lines_;
    std::optional<std::string> timestamp_warning_;
    bool first_ = true;
    std::filesystem::path video_;
    std::string codec_;
    std::string ffprobe_;  // empty unless decode_with_stream_parameter_sets() was called
    std::optional<ListedConfiguration> listed_configuration_;  // from "#extradata" header
    std::optional<bool> configuration_inserted_;  // cached check: true if mp4toannexb injected extradata
    std::string file_name_;  // for log messages
    LeadingPictures leading_;  // tracks skipped/hidden leading pictures at stream start
    bool untimed_ = false;
    long long untimed_time_ = 0;  // synthetic PTS accumulator for raw bitstreams
    std::atomic<bool> closed_{false};
    // Declared after members accessed by note_error_line() so ChildProcess destroys first.
    std::optional<platform::ChildProcess> ffmpeg_;
    std::optional<CancelToken::Attached> within_run_;  // declared after ffmpeg_ so it detaches first
    std::thread listing_thread_;
};

// Implemented in packet_reader.cpp: last closed-loop AV2 keyframe at or before `picture`.
std::optional<av2::TemporalUnit> av2_keyframe_at_or_before(const std::filesystem::path& video, long long picture);

// Built-in AV2 temporal-unit reader (av2_stream.h), used because FFmpeg 9 lacks AV2
// demuxing/keyframe flags. Each unit is stamped with its sequence index (using 1/fps
// as the time base because avmenc IVF/WebM containers pack multiple units per timed block).
// When `start` is set, seeks to the last closed-loop keyframe at or before `start` and
// shifts timestamps so `start` is 0 (matching FFmpeg -ss stream-copy behavior).
class Av2PacketSource : public PacketSource {
public:
    Av2PacketSource(const std::filesystem::path& video, Rational frame_time, std::optional<double> start);

    void start() override;
    bool next(std::vector<std::uint8_t>& data, long long& pts, int& flags) override;
    void close() override { closed_ = true; }
    std::optional<Rational> wait_time_base(const CancelToken&) override { return time_base_; }

private:
    void seek(double seconds);

    std::filesystem::path video_;
    Rational time_base_;  // frame duration (1/fps), so unit index == frame tick
    std::optional<double> start_;
    std::optional<av2::Reader> reader_;
    long long start_ticks_ = 0;
    bool first_ = true;
    std::atomic<bool> closed_{false};
};

}  // namespace vml::frames_parts
