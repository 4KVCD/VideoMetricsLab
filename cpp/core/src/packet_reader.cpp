// Stream configuration and parameter-set helpers for PacketReader (packet_reader.h),
// which copies elementary stream packets out of a container via FFmpeg.

#include "packet_reader.h"

#include <algorithm>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iterator>
#include <memory>
#include <numeric>
#include <regex>
#include <stdexcept>

#include "bitstream.h"
#include "decode_plan_parts.h"
#include "framecrc_listing.h"
#include "gpu_frames_parts.h"
#include "vml/annex_b.h"
#include "vml/append.h"
#include "vml/av2_stream.h"
#include "vml/decode_errors.h"
#include "vml/ffmpeg_log.h"
#include "vml/ffmpeg_tools.h"
#include "vml/ffprobe.h"
#include "vml/platform/process.h"
#include "vml/platform/system.h"
#include "vml/python_text.h"

namespace vml {

using namespace frames_parts;

namespace frames_parts {

// Returns true if extradata is already Annex B (start-code delimited, as in raw
// or MPEG-TS streams) rather than an MP4/MKV config record (avcC, hvcC, vvcC).
bool is_annex_b(std::span<const std::uint8_t> extradata) {
    return extradata.size() >= 4 && extradata[0] == 0 && extradata[1] == 0 &&
           (extradata[2] == 1 || (extradata[2] == 0 && extradata[3] == 1));
}

// Returns true if an Annex B H.264, HEVC, or VVC packet contains both an SPS and a PPS.
bool has_parameter_sets(std::string_view codec, std::span<const std::uint8_t> packet) {
    using namespace bitstream;
    const std::optional<NalCodec> units = nal_codec(codec);
    if (!units) {
        return false;
    }
    const auto [sps_type, pps_type] = *units == NalCodec::h264   ? std::pair{h264_unit::sps, h264_unit::pps}
                                      : *units == NalCodec::hevc ? std::pair{hevc_unit::sps, hevc_unit::pps}
                                                                 : std::pair{vvc_unit::sps, vvc_unit::pps};
    bool sps = false;
    bool pps = false;
    for_each_nal_unit(packet, *units, [&](const NalUnit& unit) {
        sps = sps || unit.type == sps_type;
        pps = pps || unit.type == pps_type;
        return !(sps && pps);
    });
    return sps && pps;
}

// Extracts Annex B parameter sets from extradata for a first packet that lacks them:
// converts avcC for H.264, or returns Annex B extradata as-is for HEVC/VVC (raw/MPEG-TS).
// Returns empty for hvcC/vvcC because mp4toannexb already prepends them before the first IRAP.
std::vector<unsigned char> annex_b_parameter_sets(std::string_view codec, const std::vector<unsigned char>& extradata) {
    if (codec == "h264") {
        return h264_parameter_sets(extradata);
    }
    return is_annex_b(extradata) ? extradata : std::vector<unsigned char>();
}

// Reads the video stream's extradata bytes via ffprobe's hex dump; returns empty if unavailable.
std::vector<unsigned char> extradata(const std::string& ffprobe, const std::filesystem::path& video) {
    std::vector<std::string> command = ffprobe_command_start(ffprobe);
    command.insert(command.end(), {"-select_streams", std::string(video_stream), "-show_entries", "stream=extradata",
                                   "-show_data", "-of", "default=noprint_wrappers=1", input_path(video)});
    const std::optional<platform::ProcessOutput> output =
        platform::finished_program(command, std::chrono::seconds(60));
    if (!output) {
        return {};
    }
    const auto is_hex = [](char c) { return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'); };
    const auto nibble = [](char c) { return c <= '9' ? c - '0' : c - 'a' + 10; };
    std::vector<unsigned char> data;
    for (const std::string_view listed : python_splitlines(output->standard_output)) {
        // Hex dump line format: "00000010: 0160 0000 0300 0000  .`......"
        const std::string_view line = python_strip(listed);
        if (line.size() < 10 || !std::all_of(line.begin(), line.begin() + 8, is_hex) || line.substr(8, 2) != ": ") {
            continue;
        }
        std::string hex;
        for (std::size_t at = 10;;) {
            std::size_t run = 0;
            while (run < 4 && at + run < line.size() && is_hex(line[at + run])) {
                ++run;
            }
            if (run < 2) {
                break;
            }
            hex.append(line.substr(at, run));
            at += run;
            if (at < line.size() && line[at] == ' ') {
                ++at;
            }
        }
        for (std::size_t i = 0; i + 1 < hex.size(); i += 2) {
            data.push_back(static_cast<unsigned char>(nibble(hex[i]) * 16 + nibble(hex[i + 1])));
        }
    }
    return data;
}

// Returns out-of-band codec configuration passed alongside packets: AV1 sequence header
// OBUs (av1C payload after its 4-byte header, matching FFmpeg's NVDEC parser) or the
// unmodified FFV1 v3 or VC-1 configuration record.
std::vector<unsigned char> configuration(const std::string& ffprobe, const std::filesystem::path& video,
                                         std::string_view codec) {
    if (codec == "av1") {
        std::vector<unsigned char> data = extradata(ffprobe, video);
        if (data.size() > 4 && (data[0] & 0x80)) {
            return std::vector<unsigned char>(data.begin() + 4, data.end());
        }
        return {};
    }
    if (codec == "ffv1" || codec == "vc1" || codec == "wmv3") return extradata(ffprobe, video);
    return {};
}

// Finds the last closed-loop AV2 keyframe at or before `picture` (temporal unit index).
// No container indexes AV2 keyframes, so av2::closed_keyframes scans for them; a closed-loop
// keyframe is displayed before any later unit, so its unit number equals its display index.
// Returns nullopt if none exists; throws GpuDecodeFailedError if the file cannot be read.
std::optional<av2::TemporalUnit> av2_keyframe_at_or_before(const std::filesystem::path& video, long long picture) {
    std::shared_ptr<const std::vector<av2::TemporalUnit>> keyframes;
    try {
        keyframes = av2::closed_keyframes(video);
    } catch (const av2::Av2StreamError& error) {
        throw GpuDecodeFailedError(std::string("the AV2 video could not be read: ") + error.what());
    }
    const auto after =
        std::upper_bound(keyframes->begin(), keyframes->end(), picture,
                         [](long long number, const av2::TemporalUnit& unit) { return number < unit.number; });
    if (after == keyframes->begin()) {
        return std::nullopt;
    }
    return *std::prev(after);
}


namespace {

long long listing_int(std::string_view text) {
    if (const std::optional<long long> value = python_int(text)) {
        return *value;
    }
    throw std::invalid_argument("invalid literal for int() with base 10: '" + std::string(text) + "'");
}

}  // namespace

PacketReader::PacketReader(const std::string& ffmpeg, const std::filesystem::path& video, std::string_view codec,
                           const std::vector<std::string>& input_options, bool untimed)
    : listing_pipe_("gpu-frames", listing_pipe_bytes),
      command_(packet_reader_command(ffmpeg, video, codec, listing_pipe_.path(), input_options)),
      video_(video),
      codec_(codec),
      file_name_(platform::path_text(video.filename())),
      leading_(codec),
      untimed_(untimed) {}

PacketReader::~PacketReader() {
    close();
    if (listing_thread_.joinable()) {
        listing_thread_.join();
    }
}

void PacketReader::start() {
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

void PacketReader::start_within(const CancelToken& cancel) {
    start();
    within_run_.emplace(cancel.attach(*ffmpeg_));
}

bool PacketReader::next(std::vector<std::uint8_t>& data, long long& pts, int& flags) {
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

void PacketReader::close() {
    closed_ = true;
    if (ffmpeg_) {
        ffmpeg_->terminate();
        ffmpeg_->wait_for(std::chrono::seconds(10));
    }
    listing_pipe_.no_writer_will_come();  // unblocks listing thread if FFmpeg never opened the pipe
}

std::optional<Rational> PacketReader::wait_time_base(const CancelToken& cancel) {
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

// Normalizes parameter sets for decode_with_stream_parameter_sets():
// - On the first packet, prepends container extradata if SPS/PPS are missing
//   (e.g. H.264 cut at a recovery point, or raw/MPEG-TS without repeated sets).
// - On subsequent HEVC/VVC packets from hvcC/vvcC, strips the stale extradata
//   copy that mp4toannexb re-injects before every IRAP so newer in-band sets survive.
void PacketReader::keep_stream_parameter_sets(std::vector<std::uint8_t>& data) {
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
std::optional<PacketReader::Listed> PacketReader::next_listed() {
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
void PacketReader::read_packet(const Listed& item, std::vector<std::uint8_t>& data) {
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
LeadingPictures::Verdict PacketReader::leading_verdict(const std::vector<std::uint8_t>& data) {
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
void PacketReader::read_listing() {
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
void PacketReader::take_listing_line(std::string_view line, std::optional<long long>& last_dts) {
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
void PacketReader::take_header_line(std::string_view line) {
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
void PacketReader::note_error_line(std::string_view written) {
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

std::optional<std::string> PacketReader::timestamp_warning() {
    const std::lock_guard lock(mutex_);
    return timestamp_warning_;
}

// Returns up to the last 500 chars of captured FFmpeg stderr for error messages.
std::string PacketReader::error_text() {
    const std::lock_guard lock(mutex_);
    std::string joined;
    for (std::size_t i = 0; i < error_lines_.size(); ++i) {
        joined += (i > 0 ? "\n" : "") + error_lines_[i];
    }
    return last_characters(std::string(python_strip(joined)), 500);
}

// Verifies clean FFmpeg exit and absence of timestamp rewrites after EOF.
bool PacketReader::end_of_packets() {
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

Av2PacketSource::Av2PacketSource(const std::filesystem::path& video, Rational frame_time, std::optional<double> start)
    : video_(video), time_base_(frame_time), start_(start) {}

void Av2PacketSource::start() {
    try {
        reader_.emplace(video_);
    } catch (const av2::Av2StreamError& error) {
        throw GpuDecodeFailedError(std::string("the AV2 video could not be read: ") + error.what());
    }
    if (start_ && *start_ > 0) {
        seek(*start_);
    }
}

bool Av2PacketSource::next(std::vector<std::uint8_t>& data, long long& pts, int& flags) {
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

// Seeks to the last closed-loop keyframe at or before `seconds`.
void Av2PacketSource::seek(double seconds) {
    start_ticks_ = std::llround(seconds * static_cast<double>(time_base_.denominator) /
                                static_cast<double>(time_base_.numerator));
    if (const std::optional<av2::TemporalUnit> keyframe = av2_keyframe_at_or_before(video_, start_ticks_)) {
        reader_->seek(*keyframe);
    }
}

}  // namespace frames_parts

std::vector<std::string> packet_reader_command(const std::string& ffmpeg, const std::filesystem::path& video,
                                               std::string_view codec, const std::string& listing_pipe,
                                               const std::vector<std::string>& input_options) {
    const Codec* found = find_codec(codec);
    if (found == nullptr) {
        throw std::invalid_argument(std::string(codec) + " is not decoded here");
    }
    std::vector<std::string> filters;
    if (!found->filters.empty()) {
        filters = {"-bsf:v", std::string(found->filters)};
    }
    const std::string stream = "0:" + std::string(video_stream);
    // -y overwrites the existing named pipe served by this process.
    // -copyinkf forwards all packets from the start (PacketReader verifies the first is a keyframe).
    std::vector<std::string> command{ffmpeg, "-hide_banner", "-nostdin", "-y", "-loglevel", "warning"};
    append(command, input_options);
    command.insert(command.end(), {"-i", input_path(video), "-map", stream, "-c:v", "copy", "-copyinkf"});
    append(command, filters);
    command.insert(command.end(), {"-f", "data", "pipe:1", "-map", stream, "-c:v", "copy", "-copyinkf"});
    append(command, filters);
    command.insert(command.end(), {"-flush_packets", "1", "-f", "framecrc", listing_pipe});
    return command;
}

}  // namespace vml
