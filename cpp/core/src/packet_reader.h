// A stream's packets as FFmpeg copies them out of the file, for the app's
// decoders (GpuFrameStream) and the proofs of a range's seek. Private to
// vml_core: in a namespace of its own, so that no name here meets another
// file's own helper of the same name. What is used for every packet is whole
// here, its bodies inline.
#pragma once

#include <algorithm>
#include <atomic>
#include <charconv>
#include <chrono>
#include <climits>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <exception>
#include <filesystem>
#include <limits>
#include <mutex>
#include <numeric>
#include <optional>
#include <regex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

#include "gpu_frames_parts.h"
#include "vml/av2_stream.h"
#include "vml/cancel.h"
#include "vml/decode_errors.h"
#include "vml/ffmpeg_log.h"
#include "vml/frame_sync.h"
#include "vml/picture_checks.h"
#include "vml/platform/pipe.h"
#include "vml/platform/process.h"
#include "vml/platform/system.h"
#include "vml/python_text.h"

namespace vml {

// FFmpeg's command that copies the video's first video stream out of its
// container: the packets to its standard output, and each packet's
// timestamp and size to a framecrc listing on the pipe at `listing_pipe`.
// `input_options` go before the video (a raw stream's frame rate).
std::vector<std::string> packet_reader_command(const std::string& ffmpeg, const std::filesystem::path& video,
                                               std::string_view codec, const std::string& listing_pipe,
                                               const std::vector<std::string>& input_options = {});

}  // namespace vml

namespace vml::frames_parts {

// Packet flags (AV_PKT_FLAG_*), and the reader's own: a packet the decoder
// is given but makes no picture of (LeadingPictures' hide).
constexpr int key_flag = 0x1, discard_flag = 0x4, no_picture_flag = 0x10000;
// The timestamp FFmpeg writes for none (AV_NOPTS_VALUE).
constexpr long long no_pts = std::numeric_limits<long long>::min();
// How much the pipes of FFmpeg's packets and of its listing hold.
constexpr std::size_t packet_pipe_bytes = 8 * 1024 * 1024;
constexpr std::size_t listing_pipe_bytes = 1024 * 1024;

// A whole number in base 16 as Python's int(text, 16) reads FFmpeg's flags
// ("0x4"): its "0x" is optional.
inline std::optional<long long> hex_int(std::string_view text) {
    text = python_strip(text);
    if (text.starts_with("0x") || text.starts_with("0X")) {
        text.remove_prefix(2);
    }
    long long value = 0;
    const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value, 16);
    if (text.empty() || error != std::errc() || end != text.data() + text.size()) {
        return std::nullopt;
    }
    return value;
}

inline long long listing_int(std::string_view text) {
    if (const std::optional<long long> value = python_int(text)) {
        return *value;
    }
    throw std::invalid_argument("invalid literal for int() with base 10: '" + std::string(text) + "'");
}

// Where a stream's packets come from, in decode order, for the feeding
// thread: FFmpeg copying them out of the file (PacketReader), or the app's
// own reader of a codec FFmpeg cannot read (Av2PacketSource).
class PacketSource {
public:
    virtual ~PacketSource() = default;
    // Starts reading. Throws platform::ProcessError.
    virtual void start() = 0;
    // The next packet to decode: its bytes into `data`, its timestamp and its
    // flags (key_flag, discard_flag, no_picture_flag). False at the end.
    // Throws GpuDecodeFailedError.
    virtual bool next(std::vector<std::uint8_t>& data, long long& pts, int& flags) = 0;
    // Stops reading; callable from another thread than next()'s, and twice.
    // next() then ends without an error.
    virtual void close() = 0;
    // The packets' time base: nothing where it is not known (after a minute
    // at most). Throws Cancelled.
    virtual std::optional<Rational> wait_time_base(const CancelToken& cancel) = 0;
};

// packet_reader.cpp: the video stream's configuration as ffprobe shows it
// (extradata); whether it is Annex B units (is_annex_b); whether a packet
// holds both an SPS and a PPS (has_parameter_sets); the configuration's
// parameter sets as Annex B units (annex_b_parameter_sets); the part of it
// a decoder is given besides the packets (configuration).
std::vector<unsigned char> extradata(const std::string& ffprobe, const std::filesystem::path& video);
bool is_annex_b(const std::vector<unsigned char>& extradata);
bool has_parameter_sets(std::string_view codec, const std::vector<std::uint8_t>& packet);
std::vector<unsigned char> annex_b_parameter_sets(std::string_view codec, const std::vector<unsigned char>& extradata);
std::vector<unsigned char> configuration(const std::string& ffprobe, const std::filesystem::path& video,
                                         std::string_view codec);

// An FFmpeg that copies the video's first video stream out of its
// container. It writes the packets to its standard output (-f data), and
// each packet's timestamp and size to a framecrc listing on a pipe served
// here. A thread reads the listing as it arrives, so neither of FFmpeg's
// outputs waits for the other.
class PacketReader : public PacketSource {
public:
    // `untimed`: a raw stream, read with `input_options` (DecodePlan::untimed).
    PacketReader(const std::string& ffmpeg, const std::filesystem::path& video, std::string_view codec,
                 const std::vector<std::string>& input_options = {}, bool untimed = false)
        : listing_pipe_("gpu-frames", listing_pipe_bytes),
          command_(packet_reader_command(ffmpeg, video, codec, listing_pipe_.path(), input_options)),
          video_(video),
          codec_(codec),
          file_name_(platform::path_text(video.filename())),
          leading_(codec),
          untimed_(untimed) {}

    // For a reader whose packets are decoded: the decoder gets the parameter
    // sets FFmpeg's own decoding uses, which starts from the stream's
    // configuration and then keeps the newest in-band ones (issue #23).
    // `ffprobe` reads the configuration where that needs it
    // (keep_stream_parameter_sets).
    void decode_with_stream_parameter_sets(const std::string& ffprobe) { ffprobe_ = ffprobe; }

    ~PacketReader() override {
        close();
        if (listing_thread_.joinable()) {
            listing_thread_.join();
        }
    }

    PacketReader(const PacketReader&) = delete;
    PacketReader& operator=(const PacketReader&) = delete;

    // Starts FFmpeg, and the thread that reads its listing. Throws
    // platform::ProcessError.
    void start() override {
        platform::ProcessOptions options;
        options.output_pipe_bytes = packet_pipe_bytes;
        options.on_error_line = [this](std::string_view line) { note_error_line(line); };
        // (Nothing once close() has said no writer will come.)
        if (const int writer = listing_pipe_.take_writer(); writer >= 0) {
            options.inherited_descriptors.push_back(writer);
        }
        ffmpeg_.emplace(platform::ChildProcess::start(command_, options));
        listing_thread_ = std::thread([this] { read_listing(); });
    }

    // start(), with FFmpeg ended or paused by `cancel`, for a read that nothing
    // else stops. next() then fails: the caller asks `cancel` why.
    void start_within(const CancelToken& cancel) {
        start();
        within_run_.emplace(cancel.attach(*ffmpeg_));
    }

    // How many packets next() has passed over or hidden (LeadingPictures).
    int leading_passed_over() const { return leading_.skipped(); }

    // The next packet to decode, in decode order: its bytes into `data`, its
    // timestamp and its flags. The leading pictures FFmpeg's decoding drops
    // are passed over (LeadingPictures). False at the end, once FFmpeg has
    // succeeded without rewriting any timestamp. Throws GpuDecodeFailedError.
    bool next(std::vector<std::uint8_t>& data, long long& pts, int& flags) override {
        while (const std::optional<Listed> item = next_listed()) {
            read_packet(*item, data);  // a packet passed over is read too, keeping the two outputs in step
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
            } else if (item->pts == no_pts) {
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
                flags |= no_picture_flag;  // decoded for what it carries; no picture expected of it
            }
            return true;
        }
        return end_of_packets();
    }

    // Ends FFmpeg, and with it the listing's thread; callable from another
    // thread than next()'s, and twice. next() then ends without an error.
    void close() override {
        closed_ = true;
        if (ffmpeg_) {
            ffmpeg_->terminate();
            ffmpeg_->wait_for(std::chrono::seconds(10));
        }
        listing_pipe_.no_writer_will_come();  // releases a listing thread still waiting for an FFmpeg
    }

    // The packets' time base, once the listing has said it: nothing when it
    // ended without saying it, or after a minute. Throws Cancelled.
    std::optional<Rational> wait_time_base(const CancelToken& cancel) override {
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(60);
        std::unique_lock lock(mutex_);
        while (!time_base_ && !listing_ended_ && std::chrono::steady_clock::now() < deadline) {
            if (!listed_.wait_for(lock, std::chrono::milliseconds(100),
                                  [this] { return time_base_.has_value() || listing_ended_; })) {
                // As in next(): FFmpeg may have ended without opening a named
                // pipe for its listing.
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

    // The configuration the bitstream filters give the packets, as the
    // listing's header says it: "#extradata 0:       84, 0x31ed0d9d".
    struct ListedConfiguration {
        std::size_t size;
        std::uint32_t adler;  // its Adler-32, started from 0 as framecrc does
    };

    // decode_with_stream_parameter_sets's work on the packet next() returns.
    // A first packet without SPS or PPS gets the configuration's: an H.264
    // stream cut at a recovery point (mp4toannexb adds them only before an
    // IDR), or a raw or MPEG-TS stream cut where it does not repeat them.
    // HEVC and VVC from a configuration record: mp4toannexb puts the
    // configuration before every random access picture, where it would
    // replace newer in-band parameter sets the packet does not repeat; after
    // the first packet that copy is taken out again.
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
            // The filters insert it only from a configuration record (hvcC,
            // vvcC); an Annex B stream's passes through, and a match is then
            // the stream's own parameter sets.
            const std::vector<unsigned char> source = extradata(ffprobe_, video_);
            configuration_inserted_ = !source.empty() && !is_annex_b(source);
            if (!*configuration_inserted_) {
                return;
            }
        }
        data.erase(data.begin() + static_cast<std::ptrdiff_t>(copy->first),
                   data.begin() + static_cast<std::ptrdiff_t>(copy->second));
    }

    // The listing's next packet, waited for; nothing at its end. Throws
    // GpuDecodeFailedError when reading the listing failed.
    std::optional<Listed> next_listed() {
        std::unique_lock lock(mutex_);
        while (listing_.empty() && !listing_ended_) {
            if (!listed_.wait_for(lock, std::chrono::milliseconds(200),
                                  [this] { return !listing_.empty() || listing_ended_; })) {
                // If FFmpeg ended without opening a named pipe for its
                // listing, it is opened here, so that the wait for it ends.
                // (A socket pair's end went with FFmpeg: this does nothing.)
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

    // Reads `item`'s bytes from FFmpeg's packets into `data`.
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

    // What becomes of the packet `data` (LeadingPictures): fed, passed over
    // as one of the leading pictures FFmpeg's decoding drops, or fed to give
    // no picture (hide). Throws GpuDecodeFailedError for one it refuses.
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

    // The listing's thread: reads each packet's timestamp, size and flags,
    // and checks that the decode times go up.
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
                    if (!unread.empty()) {
                        take_listing_line(unread, last_dts);  // a last line without its line ending
                    }
                    break;
                }
            }
        } catch (...) {  // passed on to next(), which throws it
            const std::lock_guard lock(mutex_);
            listing_error_ = std::current_exception();
        }
        listing_pipe_.close();
        const std::lock_guard lock(mutex_);
        listing_ended_ = true;
        listed_.notify_all();
    }

    // One line of the listing: "stream, dts, pts, duration, size, crc", then
    // the packet's flags ("F=0x4") when they are not just "keyframe".
    void take_listing_line(std::string_view line, std::optional<long long>& last_dts) {
        line = python_strip(line);
        if (line.starts_with('#')) {
            take_header_line(line);
            return;
        }
        std::vector<std::string_view> fields;
        for (std::size_t start = 0;;) {
            const std::size_t comma = line.find(',', start);
            fields.push_back(python_strip(line.substr(start, comma == std::string_view::npos ? comma : comma - start)));
            if (comma == std::string_view::npos) {
                break;
            }
            start = comma + 1;
        }
        if (fields.size() < 6 || fields[0].empty() ||
            !std::all_of(fields[0].begin(), fields[0].end(), [](char c) { return c >= '0' && c <= '9'; })) {
            return;
        }
        int flags = key_flag;
        const auto printed = std::find_if(fields.begin() + 6, fields.end(),
                                          [](std::string_view field) { return field.starts_with("F="); });
        if (printed != fields.end()) {
            const std::optional<long long> value = hex_int(printed->substr(2));
            if (!value) {
                throw std::invalid_argument("invalid literal for int() with base 16: '" +
                                            std::string(printed->substr(2)) + "'");
            }
            flags = static_cast<int>(*value);
        }
        // A decode time that does not go up is one FFmpeg's muxer rewrote (to
        // the previous one, and the presentation time with it). It is caught
        // here, with the packet, because FFmpeg's warning about it can come
        // only after a run that stopped early has already used the packet.
        // Codecs copied with made-up decode times (setts: H.264, HEVC, VVC) never
        // have one.
        const long long dts = listing_int(fields[1]);
        if (dts != no_pts) {
            if (last_dts && dts <= *last_dts) {
                throw GpuDecodeFailedError("the video's decode timestamps do not go up");
            }
            last_dts = dts;
        }
        const Listed listed{listing_int(fields[2]), listing_int(fields[3]), listing_int(fields[4]), flags};
        const std::lock_guard lock(mutex_);
        listing_.push_back(listed);
        listed_.notify_all();
    }

    // A line of the listing's header: "#tb 0: 1/1000" says the time base of
    // the packets' timestamps, "#extradata 0: 84, 0x31ed0d9d" the size and
    // Adler-32 of their configuration (ListedConfiguration).
    void take_header_line(std::string_view line) {
        static const std::regex configuration_line(R"(#extradata 0: *(\d+), *0x([0-9a-f]+))");
        static const std::regex time_base_line(R"(#tb 0: (\d+)/(\d+))");
        std::match_results<std::string_view::const_iterator> match;
        if (std::regex_search(line.begin(), line.end(), match, configuration_line,
                              std::regex_constants::match_continuous)) {
            const std::optional<long long> size = python_int(match.str(1));
            const std::optional<long long> adler = hex_int(match.str(2));
            if (size && adler && *size > 0 && *adler >= 0 && *adler <= 0xFFFFFFFFLL) {
                const std::lock_guard lock(mutex_);
                listed_configuration_ =
                    ListedConfiguration{static_cast<std::size_t>(*size), static_cast<std::uint32_t>(*adler)};
            }
            return;
        }
        if (!std::regex_search(line.begin(), line.end(), match, time_base_line,
                               std::regex_constants::match_continuous)) {
            return;
        }
        const std::optional<long long> numerator = python_int(match.str(1));
        const std::optional<long long> denominator = python_int(match.str(2));
        if (!numerator || !denominator || *denominator == 0) {
            throw GpuDecodeFailedError("FFmpeg reported a time base of " + match.str(1) + "/" + match.str(2));
        }
        const long long divisor = std::gcd(*numerator, *denominator);
        const std::lock_guard lock(mutex_);
        time_base_ = Rational{*numerator / divisor, *denominator / divisor};
        listed_.notify_all();
    }

    // FFmpeg's error output, as its thread reads it: its start is kept for
    // messages, and its first warning about timestamps noted.
    void note_error_line(std::string_view written) {
        const std::string text = replace_invalid_utf8(written);
        // Without its context's address or a pipe's process number, which
        // differ from run to run (repeatable_ffmpeg_text): the line can end up
        // in a video's notes, which two runs must give alike.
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

    // The end of the start of FFmpeg's error output, for messages.
    std::string error_text() {
        const std::lock_guard lock(mutex_);
        std::string joined;
        for (std::size_t i = 0; i < error_lines_.size(); ++i) {
            joined += (i > 0 ? "\n" : "") + error_lines_[i];
        }
        return last_characters(std::string(python_strip(joined)), 500);
    }

    // After the listing's last packet: checks that FFmpeg succeeded and did
    // not rewrite any timestamps.
    bool end_of_packets() {
        const int code = ffmpeg_ ? ffmpeg_->wait() : 0;
        if (ffmpeg_) {
            ffmpeg_->standard_error();  // waits for its error output to end, so that every warning has been read
        }
        if (closed_) {
            return false;
        }
        if (const std::optional<std::string> warning = timestamp_warning()) {
            throw GpuDecodeFailedError("FFmpeg rewrote the video's timestamps: " + *warning);
        }
        if (code != 0 || first_) {
            // No packets at all is a failure too: FFmpeg can exit with 0 when
            // it refused to open an output.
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
    std::optional<Rational> time_base_;  // once the listing's header has said it
    std::exception_ptr listing_error_;
    std::vector<std::string> error_lines_;
    std::optional<std::string> timestamp_warning_;
    bool first_ = true;
    std::filesystem::path video_;
    std::string codec_;
    std::string ffprobe_;  // decode_with_stream_parameter_sets: empty when not asked
    std::optional<ListedConfiguration> listed_configuration_;  // the listing's "#extradata" line
    std::optional<bool> configuration_inserted_;  // whether the filter put it in, once a copy is found
    std::string file_name_;  // for the log
    LeadingPictures leading_;  // what of the video's start is passed over
    bool untimed_ = false;
    long long untimed_time_ = 0;  // an untimed stream's next packet's time: the durations so far
    std::atomic<bool> closed_{false};
    // After what its error thread uses (note_error_line), so that it goes first.
    std::optional<platform::ChildProcess> ffmpeg_;
    std::optional<CancelToken::Attached> within_run_;  // after FFmpeg, so that it goes first
    std::thread listing_thread_;
};

// packet_reader.cpp: the last closed-loop keyframe of an AV2 video at or before a
// picture, none where there is none.
std::optional<av2::TemporalUnit> av2_keyframe_at_or_before(const std::filesystem::path& video, long long picture);

// An AV2 video's temporal units, read by the app (av2_stream.h): FFmpeg 9
// names no AV2 codec and marks none of its pictures as a keyframe. Each unit
// decodes one picture and is stamped with its number; the decoder gives the
// k-th picture it shows the k-th smallest stamp (av2/display_order.h), so a
// picture's stamp is its place, timed at the video's frame rate (`frame_time`
// a frame's time, as the time base): avmenc's IVF frames and WebM blocks hold
// several units and time only their first. As FFmpeg's -ss with a stream
// copy gives a window: from the last closed-loop keyframe at or before
// `start`, the units stamped from `start` (those before it below 0).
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
    // To the last closed-loop keyframe at or before the start.
    void seek(double seconds) {
        start_ticks_ = std::llround(seconds * static_cast<double>(time_base_.denominator) /
                                    static_cast<double>(time_base_.numerator));
        if (const std::optional<av2::TemporalUnit> keyframe = av2_keyframe_at_or_before(video_, start_ticks_)) {
            reader_->seek(*keyframe);
        }
    }

    std::filesystem::path video_;
    Rational time_base_;  // a frame's time: a picture's stamp is its time
    std::optional<double> start_;
    std::optional<av2::Reader> reader_;
    long long start_ticks_ = 0;
    bool first_ = true;
    std::atomic<bool> closed_{false};
};

}  // namespace vml::frames_parts
