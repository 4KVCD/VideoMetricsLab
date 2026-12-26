// Packet sources for in-app decoders (GpuFrameStream) and range-seek verification.
// Private to vml_core (in vml::frames_parts). Hot-path packet methods are inline here.
#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <climits>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <exception>
#include <filesystem>
#include <memory>
#include <mutex>
#include <numeric>
#include <optional>
#include <regex>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include "framecrc_listing.h"
#include "gpu_frames_parts.h"
#include "vml/av2_stream.h"
#include "vml/cancel.h"
#include "vml/decode_errors.h"
#include "vml/ffmpeg_log.h"
#include "vml/frame_sync.h"
#include "vml/picture_checks.h"
#include "vml/range_seek.h"
#include "vml/platform/pipe.h"
#include "vml/platform/process.h"
#include "vml/platform/system.h"
#include "vml/python_text.h"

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

inline long long listing_int(std::string_view text) {
    if (const std::optional<long long> value = python_int(text)) {
        return *value;
    }
    throw std::invalid_argument("invalid literal for int() with base 10: '" + std::string(text) + "'");
}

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
std::unique_ptr<PacketSource> direct_packets(const VideoInfo& info, const std::optional<RangeSeek>& seek);

// Helpers implemented in packet_reader.cpp (extradata and Annex B parameter-set handling).
std::vector<unsigned char> extradata(const std::string& ffprobe, const std::filesystem::path& video);
bool is_annex_b(const std::vector<unsigned char>& extradata);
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
                 const std::vector<std::string>& input_options = {}, bool untimed = false)
        : listing_pipe_("gpu-frames", listing_pipe_bytes),
          command_(packet_reader_command(ffmpeg, video, codec, listing_pipe_.path(), input_options)),
          video_(video),
          codec_(codec),
          file_name_(platform::path_text(video.filename())),
          leading_(codec),
          untimed_(untimed) {}

    // Enables stream parameter-set normalization (matching FFmpeg's own decoding:
    // start from container extradata, then preserve newer in-band sets; issue #23).
    // Uses `ffprobe` lazily to inspect extradata when needed.
    void decode_with_stream_parameter_sets(const std::string& ffprobe) { ffprobe_ = ffprobe; }

    ~PacketReader() override {
        close();
        if (listing_thread_.joinable()) {
            listing_thread_.join();
        }
    }

    PacketReader(const PacketReader&) = delete;
    PacketReader& operator=(const PacketReader&) = delete;

    // Launches FFmpeg and the background framecrc listing thread. Throws platform::ProcessError.
    void start() override {
        platform::ProcessOptions options;
        options.output_pipe_bytes = packet_pipe_bytes;
        options.on_error_line = [this](std::string_view line) { note_error_line(line); };
        // Returns -1 if close() already signaled that no writer will connect.
        if (const int writer = listing_pipe_.take_writer(); writer >= 0) {
            options.inherited_descriptors.push_back(writer);
        }
        ffmpeg_.emplace(platform::ChildProcess::start(command_, options));
        listing_thread_ = std::thread([this] { read_listing(); });
    }

    // Starts FFmpeg attached to `cancel` so pause/cancel controls the child process.
    // On cancellation, next() fails and the caller checks `cancel`.
    void start_within(const CancelToken& cancel) {
        start();
        within_run_.emplace(cancel.attach(*ffmpeg_));
    }

    // Number of leading-picture packets skipped or hidden so far (LeadingPictures).
    int leading_passed_over() const { return leading_.skipped(); }

    // Reads the next decode-order packet into `data`, `pts`, and `flags`, skipping
    // leading RASL pictures that FFmpeg's decoder drops. Returns false at EOF once
    // FFmpeg exits cleanly without rewriting timestamps. Throws GpuDecodeFailedError.
    bool next(std::vector<std::uint8_t>& data, long long& pts, int& flags) override {
        while (const std::optional<Listed> item = next_listed()) {
            read_packet(*item, data);  // still consume payload bytes on skip to keep stdout and framecrc aligned
            const LeadingPictures::Verdict verdict = leading_verdict(data);
            if (verdict == LeadingPictures::Verdict::skip) {
                continue;
            }
            const long long time = untimed_ ? untimed_time_ : item->pts;
            if (untimed_) {
                if (item->duration <= 0) {
                    throw GpuDecodeFailedError("a packet of the raw stream has no duration");
                }
                untimed_time_ += item->duration;
            } else if (item->pts == framecrc::no_time) {
                throw GpuDecodeFailedError("a packet has no timestamp");
            }
            if (first_ && !(item->flags & key_flag)) {
                throw GpuDecodeFailedError("the video does not start with a keyframe");
            }
            if (const std::optional<std::string> warning = timestamp_warning()) {
                throw GpuDecodeFailedError("FFmpeg rewrote the video's timestamps: " + *warning);
            }
            if (!ffprobe_.empty()) {
                keep_stream_parameter_sets(data);
            }
            first_ = false;
            pts = time;
            flags = item->flags;
            if (verdict == LeadingPictures::Verdict::hide) {
                flags |= no_picture_flag;  // feed to decoder for reference/state, but expect no output frame
            }
            return true;
        }
        return end_of_packets();
    }

    // Terminates FFmpeg and unblocks the listing thread; thread-safe and idempotent.
    void close() override {
        closed_ = true;
        if (ffmpeg_) {
            ffmpeg_->terminate();
            ffmpeg_->wait_for(std::chrono::seconds(10));
        }
        listing_pipe_.no_writer_will_come();  // unblocks listing thread if FFmpeg never opened the pipe
    }

    // Waits up to 60 s for the framecrc header's "#tb" line; returns nullopt if absent.
    // Throws Cancelled if cancelled while waiting.
    std::optional<Rational> wait_time_base(const CancelToken& cancel) override {
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(60);
        std::unique_lock lock(mutex_);
        while (!time_base_ && !listing_ended_ && std::chrono::steady_clock::now() < deadline) {
            if (!listed_.wait_for(lock, std::chrono::milliseconds(100),
                                  [this] { return time_base_.has_value() || listing_ended_; })) {
                // Unblock the listing pipe if FFmpeg exited before opening it.
                lock.unlock();
                cancel.throw_if_cancelled();
                if (ffmpeg_ && ffmpeg_->wait_for(std::chrono::milliseconds(0))) {
                    listing_pipe_.no_writer_will_come();
                }
                lock.lock();
            }
        }
        return time_base_;
    }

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

    // Normalizes parameter sets for decode_with_stream_parameter_sets():
    // - On the first packet, prepends container extradata if SPS/PPS are missing
    //   (e.g. H.264 cut at a recovery point, or raw/MPEG-TS without repeated sets).
    // - On subsequent HEVC/VVC packets from hvcC/vvcC, strips the stale extradata
    //   copy that mp4toannexb re-injects before every IRAP so newer in-band sets survive.
    void keep_stream_parameter_sets(std::vector<std::uint8_t>& data) {
        if (first_) {
            if ((codec_ == "h264" || codec_ == "hevc" || codec_ == "vvc") && !has_parameter_sets(codec_, data)) {
                const std::vector<unsigned char> sets = annex_b_parameter_sets(codec_, extradata(ffprobe_, video_));
                data.insert(data.begin(), sets.begin(), sets.end());
            }
            return;
        }
        if (codec_ != "hevc" && codec_ != "vvc") {
            return;
        }
        std::optional<ListedConfiguration> listed;
        {
            const std::lock_guard lock(mutex_);
            listed = listed_configuration_;
        }
        if (!listed || configuration_inserted_ == false) {
            return;
        }
        const std::optional<std::pair<std::size_t, std::size_t>> copy =
            find_inserted_configuration(data, codec_, listed->size, listed->adler);
        if (!copy) {
            return;
        }
        if (!configuration_inserted_) {
            // mp4toannexb only injects extradata when converting from hvcC/vvcC;
            // for Annex B inputs, a match is the stream's own in-band parameter sets.
            const std::vector<unsigned char> source = extradata(ffprobe_, video_);
            configuration_inserted_ = !source.empty() && !is_annex_b(source);
            if (!*configuration_inserted_) {
                return;
            }
        }
        data.erase(data.begin() + static_cast<std::ptrdiff_t>(copy->first),
                   data.begin() + static_cast<std::ptrdiff_t>(copy->second));
    }

    // Waits for and pops the next packet entry from the listing queue; returns nullopt
    // at EOF or rethrows any listing error as GpuDecodeFailedError.
    std::optional<Listed> next_listed() {
        std::unique_lock lock(mutex_);
        while (listing_.empty() && !listing_ended_) {
            if (!listed_.wait_for(lock, std::chrono::milliseconds(200),
                                  [this] { return !listing_.empty() || listing_ended_; })) {
                // If FFmpeg exited without opening the named pipe, wake the listing thread.
                // (No-op for inherited socket pairs.)
                lock.unlock();
                if (ffmpeg_ && ffmpeg_->wait_for(std::chrono::milliseconds(0))) {
                    listing_pipe_.no_writer_will_come();
                }
                lock.lock();
            }
        }
        if (!listing_.empty()) {
            const Listed item = listing_.front();
            listing_.pop_front();
            return item;
        }
        if (listing_error_) {
            try {
                std::rethrow_exception(listing_error_);
            } catch (const GpuDecodeFailedError&) {
                throw;
            } catch (const std::exception& error) {
                throw GpuDecodeFailedError(std::string("reading FFmpeg's packet list failed: ") + error.what());
            }
        }
        return std::nullopt;
    }

    // Reads `item.size` exact payload bytes from FFmpeg's stdout into `data`.
    void read_packet(const Listed& item, std::vector<std::uint8_t>& data) {
        if (item.size < 0 || item.size > INT_MAX) {
            throw GpuDecodeFailedError("FFmpeg listed a packet of " + std::to_string(item.size) + " bytes");
        }
        data.resize(static_cast<std::size_t>(item.size));
        for (std::size_t filled = 0; filled < data.size();) {
            const std::size_t count = ffmpeg_->read(data.data() + filled, data.size() - filled);
            if (count == 0) {
                throw GpuDecodeFailedError("FFmpeg's packets ended before its packet list");
            }
            filled += count;
        }
    }

    // Classifies leading-picture packets via LeadingPictures (feed, skip, hide, or refuse).
    LeadingPictures::Verdict leading_verdict(const std::vector<std::uint8_t>& data) {
        const LeadingPictures::Verdict verdict = leading_.take(data);
        if ((verdict == LeadingPictures::Verdict::skip || verdict == LeadingPictures::Verdict::hide) &&
            leading_.skipped() == 1) {
            logger.info(file_name_ + ": the RASL pictures after the random access picture it starts with are " +
                        (verdict == LeadingPictures::Verdict::skip ? "not decoded" : "decoded but not shown") +
                        ", as FFmpeg's decoding drops them");
        }
        if (verdict == LeadingPictures::Verdict::refuse) {
            throw GpuDecodeFailedError(
                "a video starting at a picture whose leading pictures are not followed here (an HEVC RASL picture "
                "with parameter sets, or a VVC gradual decoding refresh)");
        }
        return verdict;
    }

    // Background thread: reads framecrc lines, checks monotonic DTS, and queues packet entries.
    void read_listing() {
        try {
            listing_pipe_.connect();
            std::optional<long long> last_dts;
            std::string unread;
            std::vector<char> buffer(64 * 1024);
            while (true) {
                const std::size_t count = listing_pipe_.read(buffer.data(), buffer.size());
                unread.append(buffer.data(), count);
                std::size_t start = 0;
                for (std::size_t end = unread.find('\n'); end != std::string::npos; end = unread.find('\n', start)) {
                    take_listing_line(std::string_view(unread).substr(start, end - start), last_dts);
                    start = end + 1;
                }
                unread.erase(0, start);
                if (count == 0) {
                    break;  // ignore trailing partial line: FFmpeg terminates every complete line with '\n'
                }
            }
        } catch (...) {  // stored and rethrown on the consumer thread in next()
            const std::lock_guard lock(mutex_);
            listing_error_ = std::current_exception();
        }
        listing_pipe_.close();
        const std::lock_guard lock(mutex_);
        listing_ended_ = true;
        listed_.notify_all();
    }

    // Parses one framecrc line (packet entry or header comment).
    void take_listing_line(std::string_view line, std::optional<long long>& last_dts) {
        const std::optional<framecrc::Packet> packet = framecrc::packet_of(line);
        if (!packet) {
            take_header_line(python_strip(line));
            return;
        }
        int flags = key_flag;
        if (packet->flags) {
            const std::optional<long long> value = framecrc::hex_int(*packet->flags);
            if (!value) {
                throw std::invalid_argument("invalid literal for int() with base 16: '" + std::string(*packet->flags) +
                                            "'");
            }
            flags = static_cast<int>(*value);
        }
        // Non-monotonic DTS means FFmpeg's muxer clamped it (and PTS with it). Catch it
        // immediately here because FFmpeg's stderr warning may arrive only after an early-stopped
        // run has already consumed the packet. Codecs using setts (H.264/HEVC/VVC) never hit this.
        const long long dts = listing_int(packet->dts);
        if (dts != framecrc::no_time) {
            if (last_dts && dts <= *last_dts) {
                throw GpuDecodeFailedError("the video's decode timestamps do not go up");
            }
            last_dts = dts;
        }
        const Listed listed{listing_int(packet->pts), listing_int(packet->duration), listing_int(packet->size), flags};
        const std::lock_guard lock(mutex_);
        listing_.push_back(listed);
        listed_.notify_all();
    }

    // Parses framecrc header lines: "#tb 0: 1/1000" (time base) and
    // "#extradata 0: 84, 0x31ed0d9d" (size and Adler-32 of stream extradata).
    void take_header_line(std::string_view line) {
        static const std::regex configuration_line(R"(#extradata 0: *(\d+), *0x([0-9a-f]+))");
        std::match_results<std::string_view::const_iterator> match;
        if (std::regex_search(line.begin(), line.end(), match, configuration_line,
                              std::regex_constants::match_continuous)) {
            const std::optional<long long> size = python_int(match.str(1));
            const std::optional<long long> adler = framecrc::hex_int(match.str(2));
            if (size && adler && *size > 0 && *adler >= 0 && *adler <= 0xFFFFFFFFLL) {
                const std::lock_guard lock(mutex_);
                listed_configuration_ =
                    ListedConfiguration{static_cast<std::size_t>(*size), static_cast<std::uint32_t>(*adler)};
            }
            return;
        }
        const auto time_base = framecrc::time_base_of(line);
        if (!time_base) {
            return;
        }
        const std::optional<long long> numerator = python_int(time_base->first);
        const std::optional<long long> denominator = python_int(time_base->second);
        if (!numerator || !denominator || *denominator == 0) {
            throw GpuDecodeFailedError("FFmpeg reported a time base of " + std::string(time_base->first) + "/" +
                                       std::string(time_base->second));
        }
        const long long divisor = std::gcd(*numerator, *denominator);
        const std::lock_guard lock(mutex_);
        time_base_ = Rational{*numerator / divisor, *denominator / divisor};
        listed_.notify_all();
    }

    // Captures FFmpeg stderr lines for error messages and records the first timestamp warning.
    void note_error_line(std::string_view written) {
        const std::string text = replace_invalid_utf8(written);
        // Strip pointer addresses and PIDs so diagnostic notes stay deterministic across runs.
        const std::string line = repeatable_ffmpeg_text(python_rstrip(text));
        const std::lock_guard lock(mutex_);
        if (error_lines_.size() < 50) {
            error_lines_.push_back(line);
        }
        if (!timestamp_warning_ && warns_of_changed_timestamps(line)) {
            timestamp_warning_ = line;
        }
    }

    std::optional<std::string> timestamp_warning() {
        const std::lock_guard lock(mutex_);
        return timestamp_warning_;
    }

    // Returns up to the last 500 chars of captured FFmpeg stderr for error messages.
    std::string error_text() {
        const std::lock_guard lock(mutex_);
        std::string joined;
        for (std::size_t i = 0; i < error_lines_.size(); ++i) {
            joined += (i > 0 ? "\n" : "") + error_lines_[i];
        }
        return last_characters(std::string(python_strip(joined)), 500);
    }

    // Verifies clean FFmpeg exit and absence of timestamp rewrites after EOF.
    bool end_of_packets() {
        const int code = ffmpeg_ ? ffmpeg_->wait() : 0;
        if (ffmpeg_) {
            ffmpeg_->standard_error();  // drain stderr so all timestamp warnings are captured
        }
        if (closed_) {
            return false;
        }
        if (const std::optional<std::string> warning = timestamp_warning()) {
            throw GpuDecodeFailedError("FFmpeg rewrote the video's timestamps: " + *warning);
        }
        if (code != 0 || first_) {
            // Zero packets is a failure even if FFmpeg exited 0 (e.g. failed to open output).
            const std::string errors = error_text();
            throw GpuDecodeFailedError("FFmpeg failed copying the video's packets (exit code " + platform::exit_code_text(code) +
                                       ")" + (errors.empty() ? "" : ": " + errors));
        }
        return false;
    }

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
    Av2PacketSource(const std::filesystem::path& video, Rational frame_time, std::optional<double> start)
        : video_(video), time_base_(frame_time), start_(start) {}

    void start() override {
        try {
            reader_.emplace(video_);
        } catch (const av2::Av2StreamError& error) {
            throw GpuDecodeFailedError(std::string("the AV2 video could not be read: ") + error.what());
        }
        if (start_ && *start_ > 0) {
            seek(*start_);
        }
    }

    bool next(std::vector<std::uint8_t>& data, long long& pts, int& flags) override {
        if (closed_ || !reader_) {
            return false;
        }
        std::optional<av2::TemporalUnit> unit = reader_->next();
        if (!unit) {
            return false;
        }
        if (first_ && !unit->kind.closed_key) {
            throw GpuDecodeFailedError("the video does not start with a keyframe");
        }
        first_ = false;
        data = std::move(unit->data);
        pts = unit->number - start_ticks_;
        flags = unit->kind.closed_key ? key_flag : 0;
        return true;
    }

    void close() override { closed_ = true; }

    std::optional<Rational> wait_time_base(const CancelToken&) override { return time_base_; }

private:
    // Seeks to the last closed-loop keyframe at or before `seconds`.
    void seek(double seconds) {
        start_ticks_ = std::llround(seconds * static_cast<double>(time_base_.denominator) /
                                    static_cast<double>(time_base_.numerator));
        if (const std::optional<av2::TemporalUnit> keyframe = av2_keyframe_at_or_before(video_, start_ticks_)) {
            reader_->seek(*keyframe);
        }
    }

    std::filesystem::path video_;
    Rational time_base_;  // frame duration (1/fps), so unit index == frame tick
    std::optional<double> start_;
    std::optional<av2::Reader> reader_;
    long long start_ticks_ = 0;
    bool first_ = true;
    std::atomic<bool> closed_{false};
};

}  // namespace vml::frames_parts
