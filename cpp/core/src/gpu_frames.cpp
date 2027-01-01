#include "vml/gpu_frames.h"
#include "vml/decode_timing.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <functional>
#include <memory>
#include <mutex>
#include <new>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include "decode_plan_parts.h"
#include "gpu_frames_parts.h"
#include "packet_reader.h"
#include "vml/decode_errors.h"
#include "vml/decode_facts.h"
#include "vml/film_grain_scoring.h"
#include "vml/frame_sync.h"
#include "vml/gpu_decoders.h"
#include "vml/number_format.h"
#include "vml/picture_checks.h"
#include "vml/platform/system.h"
#include "vml/size_changes.h"

namespace vml {

using namespace frames_parts;

namespace {

// Maximum time close() waits for the packet-feeding thread to stop.
constexpr std::chrono::seconds feeder_timeout(30);

}  // namespace

struct GpuFrameStream::State {
    decode_timing::Stream* timing = nullptr;
    std::optional<RangeSeek> seek;
    std::string codec;                      // From the decode plan.
    std::optional<StreamFormat> format;     // From the decode plan, when chroma is not 4:2:0.
    bool keeps_own_chroma = false;          // From the decode plan.
    std::optional<Picture> first_in_range;  // Buffered by skip_after_seek() for the next() call.

    explicit State(std::string_view backend_name)
        : backend(backend_name),
          decoder(backend_name == software_decoder ? "the software decoder" : "the GPU's decoder"),
          checks(decoder) {}

    // Returns the decoder's last error message.
    std::string error_text() const {
        std::array<char, 1024> text{};
        library->error(handle, text.data(), static_cast<int>(text.size()));
        return buffer_text(text.data(), text.size());
    }

    // Returns the decoder's last failure category; only FAILURE_OTHER discredits GPU decoding for other videos.
    FailureKind failure_kind() const {
        const int kind = library->failure_kind != nullptr ? library->failure_kind(handle) : FAILURE_OTHER;
        return kind > FAILURE_OTHER && kind <= FAILURE_FORMAT_CHANGES ? FailureKind(kind) : FAILURE_OTHER;
    }

    // Wraps a picture-check error for this decoder; repeated timestamps are a file defect and do not discredit the GPU.
    GpuDecodeFailedError checks_failed(const GpuDecodeFailedError& error) const {
        return GpuDecodeFailedError(error.what(), backend,
                                    backend != software_decoder && error.kind() != DecodeFailure::timestamps_repeat,
                                    error.kind());
    }

    std::string backend;
    std::string decoder;    // Human-readable name for error messages.
    std::string file_name;  // Basename of the video for log messages.
    std::filesystem::path video;
    PictureChecks checks;
    const DecoderLibrary* library = nullptr;
    // Codec configuration (AV1 sequence header or FFV1/VC-1 extradata) kept alive for the decoder's lifetime.
    std::vector<unsigned char> configuration;
    void* handle = nullptr;
    // True when decoded pictures are handed over directly on the GPU.
    bool handover = false;
    bool lends_planes = false;    // True when gives_planes() is supported.
    bool raised_to_12 = false;    // From DecodePlan::raised_to_12.

    // Copies on the GPU skip the raise to 12 bits, which only the downloads make: scores would be wrong, not missing.
    void refuse_raised_copy() const {
        if (raised_to_12) {
            throw GpuDecodeUnavailableError("a video raised to 12 bits is not copied on the GPU");
        }
    }
    bool untimed = false;         // Timestamps need display-order assignment.
    bool software_only = false;   // From DecodePlan::software_only.
    std::size_t frame_bytes = 0;  // From the decode plan.
    std::pair<int, int> output_size;  // From the decode plan.
    // Aligned buffer for importable_buffer(); freed in close() only after the decoder closes (never in ~State,
    // since a detached feeder thread may keep the decoder alive).
    std::uint8_t* importable = nullptr;
    std::unique_ptr<PacketSource> reader;
    bool reader_started = false;  // FFmpeg reader starts in the constructor; AV2 reader starts in start().
    std::atomic<bool> closing{false};
    bool stopped = false;
    bool shared_output = false;

    void* open(const DecoderLibrary& opening, const NativeParams& params, std::string& said) {
        if(shared_output) {
            std::array<char,1024> message{};
            void* result=opening.open_slots(&params,message.data(),static_cast<int>(message.size()));
            if(!result) said=buffer_text(message.data(),message.size());
            return result;
        }
        return open_decoder(opening, params, format, keeps_own_chroma, said);
    }

    // Error message captured when the feeding thread fails.
    std::mutex feed_mutex;
    std::optional<std::string> feed_error;

    std::thread feeder;
    std::mutex feeder_mutex;
    std::condition_variable feeder_ended_signal;
    bool feeder_ended = false;

    // Packet-feeding thread: pushes demuxed packets to the decoder and records timestamps for picture checks.
    // Captures the decoder handle locally so close() can clear `handle` if it has to detach this thread.
    void feed() {
        void* const decoder_handle = handle;
        // After the handlers below, which abort the decoder: a read that hangs then holds up this thread alone.
        const struct Finishing {
            PacketSource& source;
            ~Finishing() { source.finish(); }
        } finishing{*reader};
        try {
            std::vector<std::uint8_t> data;
            long long pts = 0;
            int flags = 0;
            // After an H.264 seek to a recovery-point I-frame (h264_opens_cleanly), subsequent decode-order packets
            // with earlier PTS are leading pictures that decoders may drop; they precede the scored range.
            const bool leading_may_drop = seek.has_value() && codec == "h264";
            std::optional<long long> first_pts;
            while (reader->next(data, pts, flags)) {
                if (!(flags & no_picture_flag)) {
                    if (!first_pts) {
                        first_pts = pts;
                    }
                    checks.fed(pts, (flags & discard_flag) != 0, leading_may_drop && pts < *first_pts);
                }
                if (push(decoder_handle, reader->payload(data), pts) != 0) {
                    return;  // Decoder error or close: reported by next().
                }
            }
            library->finish(decoder_handle);
        } catch (const std::exception& error) {
            stop_feeding(decoder_handle, error.what());
        } catch (...) {
            stop_feeding(decoder_handle, "feeding the decoder failed");
        }
    }

    int push(void* decoder_handle, std::span<const std::uint8_t> bytes, long long pts) const {
        const AVPacket* packet = library->push_packet != nullptr ? reader->packet() : nullptr;
        return packet != nullptr ? library->push_packet(decoder_handle, packet, pts)
                                 : library->push(decoder_handle, bytes.data(), static_cast<int>(bytes.size()), pts);
    }

    // Records a feeding error for next() (unless already closing) and aborts the decoder.
    void stop_feeding(void* decoder_handle, const std::string& why) {
        if (!closing) {
            const std::lock_guard lock(feed_mutex);
            feed_error = why;
        }
        library->abort(decoder_handle);
    }
};

GpuFrameStream::GpuFrameStream(const VideoInfo& info, const DecodePlan& plan, int device, int pool,
                               std::string_view backend, const std::string& ffmpeg, const std::string& ffprobe,
                               bool handover, std::optional<double> start, bool shared_output)
    : state_(std::make_shared<State>(backend)) {
    State& state = *state_;
    // One retained picture and one ahead are enough for the direct
    // high-chroma Apple path. A 4K P210 surface alone occupies 32 MB.
    if (backend == apple_decoder && plan.chroma != ChromaLayout::yuv420 && (!plan.scaled() || plan.shift == 4)) {
        pool = std::min(pool, 2);
    }
    state.file_name = platform::path_text(info.path.filename());
    state.video = info.path;
    if (!decodes_codec(plan.codec, backend)) {
        throw GpuDecodeUnavailableError(plan.codec + " is not decoded by the " + std::string(backend) + " decoder");
    }
    // VideoToolbox's 12-bit pictures are converted by FFmpeg's own scaler, not by the one that is checked here.
    const auto [refusal, rounding] =
        backend == apple_decoder && plan.shift == 4 ? ScalingCheck{} : check_scaling(plan, ffmpeg);
    if (refusal) throw GpuDecodeUnavailableError(refusal);
    // GPU scalers (NVIDIA, D3D11) match FFmpeg's x86/C rounding, not arm64; only the CPU scaler matches arm64.
    if (rounding == ROUNDING_ARM64 && backend != software_decoder && backend != apple_decoder) {
        throw GpuDecodeUnavailableError("the " + std::string(backend) +
                                        " decoder's scaler does not round as this FFmpeg (an arm64 build) does");
    }
    state.library = &load_decoder(backend);
    // Media Foundation (tried below for AMD) uses the same adapter index.
    device = decoder_device(backend, device);
    if (backend == nvidia_decoder && device < 0) {
        throw GpuDecodeUnavailableError("the GPU chosen is not one CUDA lists");
    }
    state.lends_planes = can_lend_planes(plan, backend);
    state.raised_to_12 = plan.raised_to_12;
    state.output_size = plan.output_size();
    state.frame_bytes = plan.frame_bytes();
    state.untimed = plan.untimed;
    state.software_only = plan.software_only;
    std::vector<std::string> reader_options = plan.untimed ? info.input_options() : std::vector<std::string>();
    state.seek = plan.seek;
    state.codec = plan.codec;
    state.keeps_own_chroma = plan.keeps_own_chroma;
    state.format = stream_format(plan);
    state.shared_output=shared_output && pool==2 && !state.format && !state.keeps_own_chroma &&
        state.library->open_slots && state.library->output_slots;
    if (plan.seek) {
        reader_options.insert(reader_options.end(), {"-copyts", "-ss", format_fixed(plan.seek->start, 9)});
    }
    if (start) {
        // Match frame_extract.cpp: FFmpeg parses -ss to microsecond precision.
        reader_options.insert(reader_options.end(), {"-ss", format_fixed(*start, 9)});
    }
    if (plan.codec == "av2") {
        const Rational rate = frame_rate(info);
        state.reader = std::make_unique<Av2PacketSource>(info.path, Rational{rate.denominator, rate.numerator}, start);
    } else if (info.lcevc && !info.is_raw_stream()) {
        // A stream-copy subprocess drops separate enhancement tracks and packet side data.
        state.reader = direct_packets(info, plan.seek, start);
        if (!state.reader) throw GpuDecodeUnavailableError("Cannot read the LCEVC tracks together");
        state.reader_started = true;
    } else if (!start && (!plan.untimed || (!plan.seek && info.timed_raw && info.fps > 0))) {
        state.reader = direct_packets(info, plan.seek);
        state.reader_started = state.reader != nullptr;
    }
    if (!state.reader) {
        auto reader = std::make_unique<PacketReader>(ffmpeg, info.path, plan.codec, reader_options, plan.untimed);
        reader->decode_with_stream_parameter_sets(ffprobe);
        // Start FFmpeg now so initial packets (~50-100 ms) arrive while the decoder and scorer initialize;
        // ~PacketReader terminates it if opening the decoder fails.
        reader->start();
        state.reader = std::move(reader);
        state.reader_started = true;
        state.configuration = configuration(ffprobe, info.path, plan.codec);
    } else {
        const auto header = state.reader->decoder_header();
        if (!header.empty()) state.configuration.assign(header.begin(), header.end());
        state.untimed = state.untimed || state.reader->decode_order_ticks();
    }
    // Windows VVdeC always hands over. Linux can instead return readable planes.
    const bool required = backend == nvidia_decoder || (backend == vvdec_decoder && !vvdec_host_pictures);
    state.handover = !plan.raised_to_12 && (required || (handover && can_hand_over(plan, backend)));
    std::string said;
    if (state.handover && backend == amd_decoder) {
        // Prefer Media Foundation (native/mf_frames.cpp) on AMD: same hardware as AMF, faster with less CPU.
        // Fall back to AMF when MF is unavailable or lacks the codec's Windows video extension.
        try {
            const DecoderLibrary& windows = load_decoder(media_foundation_decoder);
            state.handle = state.open(windows, native_params(plan, rounding, device, pool, state.configuration, true), said);
            if (state.handle != nullptr) {
                state.library = &windows;
            } else {
                logger.info(state.file_name + ": decoded by AMF, not Windows' decoder (" + said + ")");
            }
        } catch (const GpuDecodeUnavailableError& error) {
            logger.info(state.file_name + ": decoded by AMF (" + error.what() + ")");
        }
    }
    if (state.handover && backend == amd_decoder && state.handle == nullptr && plan.codec == "av1") {
        // AMF AV1 handover returns AMF_REPEAT on temporal units with hidden frames after partially consuming them,
        // causing missing/corrupted frames (Radeon 8060S: VMAF 8-30 vs 98); system-memory output decodes cleanly.
        logger.info(state.file_name + ": AMF decodes AV1 into system memory, not handing its pictures over");
        state.handover = false;
    }
    if (state.handover && backend != nvidia_decoder && state.handle == nullptr) {
        state.handle = state.open(*state.library, native_params(plan, rounding, device, pool, state.configuration, true), said);
        if (state.handle == nullptr && backend == vvdec_decoder && !vvdec_host_pictures) {
            // vvdec-vulkan has no system-memory fallback; propagate its open error directly.
            throw GpuDecodeUnavailableError(said.empty() ? state.decoder + " could not start" : said);
        }
        if (state.handle == nullptr) {
            logger.info(state.file_name + ": the GPU's pictures go through system memory (" + said + ")");
            state.handover = false;
        }
    }
    if (state.handover) state.lends_planes = false;
    if (state.handle == nullptr) {
        state.handle = state.open(*state.library, native_params(plan, rounding, device, pool, state.configuration), said);
    }
    if (state.handle == nullptr) {
        throw GpuDecodeUnavailableError(said.empty() ? state.decoder + " could not start" : said);
    }
}

GpuFrameStream::~GpuFrameStream() {
    try {
        close();
    } catch (...) {
        // close() logs and gives up on stuck decoders; destructors must not throw.
    }
}

void GpuFrameStream::start() {
    if (decode_timing::worker) state_->timing = decode_timing::worker->attach();
    if (!state_->reader_started) {
        state_->reader->start();  // AV2 is read in-process, so there is no startup latency to hide.
        state_->reader_started = true;
    }
    state_->feeder = std::thread([state = state_] {
        state->feed();
        const std::lock_guard lock(state->feeder_mutex);
        state->feeder_ended = true;
        state->feeder_ended_signal.notify_all();
    });
}

void GpuFrameStream::throw_final_if_software_only(const GpuDecodeFailedError& error) const {
    if (state_->software_only && state_->backend != vvdec_decoder) {
        // No other decoder can handle this stream (except VVdeC on CPU as fallback for vvdec-vulkan).
        throw FilmGrainRefusal(std::string("VideoMetricsLab could not decode its pictures: ") + error.what(), true);
    }
}

std::optional<GpuFrameStream::Picture> GpuFrameStream::next(const CancelToken& cancel) {
    try {
        return next_picture(cancel);
    } catch (const GpuDecodeFailedError& error) {
        throw_final_if_software_only(error);
        throw;
    }
}

std::optional<GpuFrameStream::Picture> GpuFrameStream::next_picture(const CancelToken& cancel) {
    State& state = *state_;
    if (state.first_in_range) {
        // Buffered by skip_after_seek() when it located the range start.
        return std::exchange(state.first_in_range, std::nullopt);
    }
    while (true) {
        cancel.throw_if_cancelled();
        int slot = 0;
        long long pts = 0;
        int code = 0;
        while ((code = state.library->pop(state.handle, 100, &slot, &pts)) == NVF_FRAME) {
            if (state.untimed) {
                // Untimed streams echo packet PTS in decode order; assign the earliest pending PTS for display order.
                pts = state.checks.earliest_waiting().value_or(pts);
            }
            bool discarded = false;
            try {
                discarded = state.checks.take(pts);
            } catch (const GpuDecodeFailedError& error) {
                release(slot);
                throw state.checks_failed(error);
            }
            if (!discarded) {
                if (state.timing) state.timing->picture(std::chrono::steady_clock::now());
                return Picture{slot, pts};
            }
            release(slot);
        }
        if (code == NVF_TIMEOUT) {
            continue;
        }
        if (code == NVF_END) {
            try {
                state.checks.check_end();
            } catch (const GpuDecodeFailedError& error) {
                throw state.checks_failed(error);
            }
            return std::nullopt;
        }
        {
            const std::lock_guard lock(state.feed_mutex);
            if (state.feed_error) {
                throw GpuDecodeFailedError(*state.feed_error, state.backend);
            }
        }
        if (code == NVF_ABORTED) {
            throw GpuDecodeFailedError("decoding was stopped", state.backend);
        }
        const std::string said = state.error_text();
        const FailureKind kind = state.failure_kind();
        if (kind == FAILURE_SIZE_CHANGES) {
            throw VideoSizeChanged(said, state.video);  // Software decoding scales to the initial size (size_changes.h).
        }
        if (kind == FAILURE_FORMAT_CHANGES) {
            throw VideoSizeChanged(said, state.video, same_size);  // Software decoding handles format changes at the same size.
        }
        const bool unsuited = kind == FAILURE_FILE_UNSUITED;
        throw GpuDecodeFailedError(said.empty() ? state.decoder + " failed" : said, state.backend,
                                   state.backend != software_decoder && !unsuited,
                                   unsuited ? DecodeFailure::file_unsuited : DecodeFailure::other);
    }
}

void GpuFrameStream::release(int slot) {
    if (state_->handle != nullptr) {
        state_->library->release(state_->handle, slot);
    }
}

long long GpuFrameStream::seeked_over() const {
    return state_->seek ? state_->seek->landed : 0;
}

bool GpuFrameStream::skip_after_seek(long long count, const CancelToken& cancel,
                                     const std::function<void(long long)>& on_skipped) {
    const RangeSeek& seek = *state_->seek;
    const long long saved = seeked_over();
    auto reported = std::chrono::steady_clock::now();
    long long previous = -1;
    while (true) {
        std::optional<Picture> picture;
        try {
            picture = next_picture(cancel);  // Not next(): failures here are treated as SeekRefused rather than final.
        } catch (const GpuDecodeFailedError& error) {
            // File-level refusals (interlaced, unsupported chroma/bit depth) would fail from frame 0 too, so do not
            // disable range seeking for the run — let FFmpeg handle the file with seeking intact.
            if (error.kind() == DecodeFailure::file_unsuited) {
                throw_final_if_software_only(error);
                throw;
            }
            std::throw_with_nested(SeekRefused(error.what()));
        }
        if (!picture) {
            return false;
        }
        const long long number = picture_number_at(picture->pts, seek.first_pts, seek.time_base, seek.frame_rate);
        if (number < 0 || number > count || (previous >= 0 && number != previous + 1)) {
            release(picture->slot);
            throw SeekRefused("a picture with timestamp " + std::to_string(picture->pts) +
                              " is not the one its number should be after picture " + std::to_string(previous));
        }
        if (number == count) {
            state_->first_in_range = picture;
            return true;
        }
        release(picture->slot);
        previous = number;
        const auto now = std::chrono::steady_clock::now();
        if (on_skipped && now - reported >= std::chrono::milliseconds(250)) {
            reported = now;
            on_skipped(number + 1 - saved);  // Counted from the frame the seek landed on.
        }
    }
}

bool GpuFrameStream::skip(long long count, const CancelToken& cancel,
                          const std::function<void(long long)>& on_skipped) {
    if (state_->seek) {
        return skip_after_seek(count, cancel, on_skipped);
    }
    auto reported = std::chrono::steady_clock::now();
    for (long long done = 0; done < count; ++done) {
        const std::optional<Picture> picture = next(cancel);
        if (!picture) {
            return false;
        }
        release(picture->slot);
        const auto now = std::chrono::steady_clock::now();
        if (on_skipped && now - reported >= std::chrono::milliseconds(250)) {
            reported = now;
            on_skipped(done + 1);
        }
    }
    return true;
}

Rational GpuFrameStream::time_base(const CancelToken& cancel) {
    const std::optional<Rational> found = state_->reader->wait_time_base(cancel);
    if (!found) {
        throw GpuDecodeFailedError("FFmpeg did not report the stream's time base");
    }
    return *found;
}

namespace {

// Raises 10-bit samples to 12 bits in place, as FFmpeg converts limited-range video.
void raise_10_to_12(void* plane, std::int64_t pitch, int columns, int rows) {
    auto* line = static_cast<std::uint8_t*>(plane);
    for (int row = 0; row < rows; ++row, line += pitch) {
        auto* const samples = reinterpret_cast<std::uint16_t*>(line);
        for (int column = 0; column < columns; ++column) {
            samples[column] = static_cast<std::uint16_t>(samples[column] << 2);
        }
    }
}

}  // namespace

bool GpuFrameStream::raises_to_12() const { return state_->raised_to_12; }

void GpuFrameStream::download(int slot, std::span<std::uint8_t> host) {
    State& state = *state_;
    if (host.size() < state.frame_bytes) {
        throw std::logic_error("a decoded frame of " + std::to_string(state.frame_bytes) +
                               " bytes into a buffer of " + std::to_string(host.size()));
    }
    if (state.library->download(state.handle, slot, host.data()) != 0) {
        const std::string said = state.error_text();
        const GpuDecodeFailedError error(said.empty() ? state.decoder + " failed" : said, state.backend,
                                         state.backend != software_decoder);
        throw_final_if_software_only(error);
        throw error;
    }
    if (state.raised_to_12) {
        const auto samples = static_cast<int>(state.frame_bytes / sizeof(std::uint16_t));
        raise_10_to_12(host.data(), 0, samples, 1);
    }
}

std::uint8_t* GpuFrameStream::importable_buffer() {
    State& state = *state_;
    if (state.backend != vvdec_decoder) {
        throw std::logic_error("only vvdec-vulkan's decoder imports a buffer of its own");
    }
    if (state.importable == nullptr) {
        const std::size_t bytes =
            (state.frame_bytes + host_import_alignment - 1) / host_import_alignment * host_import_alignment;
        auto* const buffer =
            static_cast<std::uint8_t*>(::operator new(bytes, std::align_val_t{host_import_alignment}));
        if (state.handover && !pin(buffer, bytes)) {
            ::operator delete(buffer, std::align_val_t{host_import_alignment});  // Import failed; free immediately.
            throw GpuDecodeUnavailableError("vvdec-vulkan's GPU cannot import host memory to copy its pictures into",
                                            std::string(vvdec_decoder));
        }
        state.importable = buffer;
    }
    return state.importable;
}

bool GpuFrameStream::gives_planes() const { return state_->lends_planes; }

FramePlanes GpuFrameStream::slot_planes(int slot) {
    State& state = *state_;
    if (!state.lends_planes) {
        throw std::logic_error("the planes of a picture that is downloaded");
    }
    std::array<const void*, 3> planes{};
    std::array<long long, 3> pitches{};
    if (state.library->slot_planes(state.handle, slot, planes.data(), pitches.data()) != 0) {
        const std::string said = state.error_text();
        const GpuDecodeFailedError error(said.empty() ? state.decoder + " failed" : said, state.backend,
                                         state.backend != software_decoder);
        throw_final_if_software_only(error);
        throw error;
    }
    FramePlanes frame;
    for (std::size_t plane = 0; plane < frame.size(); ++plane) {
        frame[plane] =
            Plane{static_cast<const std::uint8_t*>(planes[plane]), static_cast<std::ptrdiff_t>(pitches[plane])};
    }
    return frame;
}

void GpuFrameStream::copy_luma(int slot, std::uint64_t address, std::int64_t pitch) {
    State& state = *state_;
    state.refuse_raised_copy();
    if (state.library->copy_luma(state.handle, slot, address, pitch) != 0) {
        const std::string said = state.error_text();
        throw GpuDecodeFailedError(said.empty() ? "the GPU's decoder failed" : said, state.backend,
                                   state.backend != software_decoder);
    }
}

bool GpuFrameStream::copies_planes() const { return state_->handover && state_->library->copy_planes != nullptr; }

bool GpuFrameStream::gives_own_chroma() const {
    return state_->keeps_own_chroma && state_->library->download_own_chroma != nullptr;
}

bool GpuFrameStream::copies_own_planes() const {
    return state_->keeps_own_chroma && state_->handover && state_->library->copy_own_planes != nullptr;
}

void GpuFrameStream::copy_own_planes(int slot, const std::array<std::uint64_t, 3>& addresses,
                                     const std::array<std::int64_t, 3>& pitches) {
    State& state = *state_;
    const std::array<unsigned long long, 3> places{addresses[0], addresses[1], addresses[2]};
    const std::array<long long, 3> rows{pitches[0], pitches[1], pitches[2]};
    if (!copies_own_planes()) {
        throw std::logic_error("own planes copied of a video whose decoder does not keep them");
    }
    if (state.library->copy_own_planes(state.handle, slot, places.data(), rows.data()) != 0) {
        const std::string said = state.error_text();
        throw GpuDecodeFailedError(said.empty() ? "the GPU's decoder failed" : said, state.backend,
                                   state.backend != software_decoder);
    }
}

void GpuFrameStream::download_own_chroma(int slot, std::uint8_t* u, std::uint8_t* v) {
    State& state = *state_;
    if (!gives_own_chroma()) {
        throw std::logic_error("the own chroma of a video whose decoder does not keep it");
    }
    if (state.library->download_own_chroma(state.handle, slot, u, v) != 0) {
        const std::string said = state.error_text();
        const GpuDecodeFailedError error(said.empty() ? state.decoder + " failed" : said, state.backend,
                                         state.backend != software_decoder);
        throw_final_if_software_only(error);
        throw error;
    }
}

void GpuFrameStream::copy_planes(int slot, const std::array<std::uint64_t, 3>& addresses,
                                 const std::array<std::int64_t, 3>& pitches) {
    State& state = *state_;
    state.refuse_raised_copy();
    const std::array<unsigned long long, 3> places{addresses[0], addresses[1], addresses[2]};
    const std::array<long long, 3> rows{pitches[0], pitches[1], pitches[2]};
    if (state.library->copy_planes == nullptr ||
        state.library->copy_planes(state.handle, slot, places.data(), rows.data()) != 0) {
        const std::string said = state.library->copy_planes == nullptr ? std::string() : state.error_text();
        throw GpuDecodeFailedError(said.empty() ? "the GPU's decoder failed" : said, state.backend,
                                   state.library->copy_planes != nullptr && state.backend != software_decoder);
    }
}

void* GpuFrameStream::timeline() {
    State& state = *state_;
    if (!state.handover || state.library->timeline == nullptr || state.handle == nullptr) {
        return nullptr;
    }
    void* handle = nullptr;
    if (state.library->timeline(state.handle, &handle) != 0) {
        return nullptr;
    }
    return handle;
}

std::uint64_t GpuFrameStream::copy_luma_async(int slot, std::uint64_t address, std::int64_t pitch) {
    State& state = *state_;
    state.refuse_raised_copy();
    unsigned long long value = 0;
    if (state.library->copy_luma_async == nullptr ||
        state.library->copy_luma_async(state.handle, slot, address, pitch, &value) != 0) {
        const std::string said = state.library->copy_luma_async == nullptr ? std::string() : state.error_text();
        throw GpuDecodeFailedError(said.empty() ? "the GPU's decoder failed" : said, state.backend,
                                   state.library->copy_luma_async != nullptr && state.backend != software_decoder);
    }
    return value;
}

std::uint64_t GpuFrameStream::copy_planes_async(int slot, const std::array<std::uint64_t, 3>& addresses,
                                                const std::array<std::int64_t, 3>& pitches) {
    State& state = *state_;
    state.refuse_raised_copy();
    const std::array<unsigned long long, 3> places{addresses[0], addresses[1], addresses[2]};
    const std::array<long long, 3> rows{pitches[0], pitches[1], pitches[2]};
    unsigned long long value = 0;
    if (state.library->copy_planes_async == nullptr ||
        state.library->copy_planes_async(state.handle, slot, places.data(), rows.data(), &value) != 0) {
        const std::string said = state.library->copy_planes_async == nullptr ? std::string() : state.error_text();
        throw GpuDecodeFailedError(said.empty() ? "the GPU's decoder failed" : said, state.backend,
                                   state.library->copy_planes_async != nullptr && state.backend != software_decoder);
    }
    return value;
}

bool GpuFrameStream::gives_textures() const { return state_->handover && state_->library->slot_texture != nullptr; }

GpuFrameStream::Texture GpuFrameStream::slot_texture(int slot) {
    State& state = *state_;
    Texture texture;
    if (state.library->slot_texture == nullptr ||
        state.library->slot_texture(state.handle, slot, &texture.handle, &texture.width, &texture.height, &texture.x,
                                    &texture.y) != 0) {
        const std::string said = state.library->slot_texture == nullptr ? std::string() : state.error_text();
        throw GpuDecodeFailedError(said.empty() ? "the decoder's picture is not a texture" : said, state.backend,
                                   state.library->slot_texture != nullptr && state.backend != software_decoder);
    }
    return texture;
}

std::optional<std::pair<std::uint64_t, void*>> GpuFrameStream::import_memory(void* handle, std::uint64_t size,
                                                                             const SharedDevice* exporter) {
    State& state = *state_;
    if (!state.handover || state.handle == nullptr) {
        return std::nullopt;
    }
    unsigned long long address = 0;
    void* memory = nullptr;
    int result = -1;
    if (state.library->import_vulkan != nullptr && exporter != nullptr) {
        result = state.library->import_vulkan(state.handle, handle, size, exporter->memory_type,
                                              exporter->device_uuid.data(), exporter->driver_uuid.data(), &address,
                                              &memory);
    } else if (state.library->import_memory != nullptr) {
        result = state.library->import_memory(state.handle, handle, size, 1, &address, &memory);
    }
    if (result != 0) {
        return std::nullopt;
    }
    return std::pair(static_cast<std::uint64_t>(address), memory);
}

void GpuFrameStream::unimport(void* memory) {
    if (state_->handle != nullptr && state_->library->unimport != nullptr) {
        state_->library->unimport(state_->handle, memory);
    }
}

const std::string& GpuFrameStream::backend() const { return state_->backend; }

bool GpuFrameStream::handover() const { return state_->handover; }

bool GpuFrameStream::shares_gpu_memory_with(const GpuFrameStream& other) const {
    return handover() && other.handover() && state_->library == other.state_->library &&
           !decodes_with_vulkan(state_->backend);  // Vulkan decoders each import memory separately (both_copy_on_gpu).
}

bool GpuFrameStream::pin(void* host, std::uint64_t size) {
    State& state = *state_;
    const bool copies_into_it = state.handover || (state.raised_to_12 && state.backend == nvidia_decoder);
    return copies_into_it && state.library->pin != nullptr && state.handle != nullptr &&
           state.library->pin(state.handle, host, size) == 0;
}

void GpuFrameStream::unpin(void* host) {
    if (state_->handle != nullptr && state_->library->unpin != nullptr) {
        state_->library->unpin(state_->handle, host);
    }
}

void GpuFrameStream::download_planes(int slot, const std::array<void*, 3>& planes,
                                     const std::array<std::int64_t, 3>& pitches) {
    State& state = *state_;
    const std::array<long long, 3> rows{pitches[0], pitches[1], pitches[2]};
    if (state.library->download_planes == nullptr ||
        state.library->download_planes(state.handle, slot, planes.data(), rows.data()) != 0) {
        const std::string said = state.library->download_planes == nullptr ? std::string() : state.error_text();
        throw GpuDecodeFailedError(said.empty() ? "the GPU's decoder failed" : said, state.backend,
                                   state.library->download_planes != nullptr && state.backend != software_decoder);
    }
    if (state.raised_to_12) {
        const auto [width, height] = state.output_size;
        for (std::size_t plane = 0; plane < planes.size(); ++plane) {
            const int halved = plane == 0 ? 0 : 1;  // Pictures are 4:2:0.
            if (planes[plane] != nullptr) {
                raise_10_to_12(planes[plane], pitches[plane], (width + halved) >> halved, (height + halved) >> halved);
            }
        }
    }
}

bool GpuFrameStream::accepts_output_slots() const {
    return state_->shared_output && state_->handle && !state_->closing && !state_->feeder.joinable();
}

void GpuFrameStream::set_output_slots(std::uint64_t first, std::uint64_t second, std::uint64_t bytes) {
    if (!accepts_output_slots() || state_->library->output_slots(state_->handle, first, second, bytes) != 0)
        throw GpuDecodeUnavailableError("the decoder refused shared output slots");
}

bool GpuFrameStream::stop_feeder() {
    State& state = *state_;
    if (state.closing.exchange(true) || state.handle == nullptr)
        return state.stopped;
    if (state.library->scale_note != nullptr) {
        std::array<char, 1024> note{};
        state.library->scale_note(state.handle, note.data(), static_cast<int>(note.size()));
        if (const std::string text = buffer_text(note.data(), note.size()); !text.empty()) {
            logger.warning(state.file_name + ": scaled on the CPU, not the GPU: " + text);
        }
    }
    state.library->abort(state.handle);
    state.reader->close();
    bool feeder_stopped = true;
    if (state.feeder.joinable()) {
        std::unique_lock lock(state.feeder_mutex);
        feeder_stopped = state.feeder_ended_signal.wait_for(lock, feeder_timeout, [&] { return state.feeder_ended; });
        lock.unlock();
        if (feeder_stopped) {
            state.feeder.join();
        } else {
            // The detached thread retains `state`; pin the decoder library so it stays loaded until process exit.
            keep_decoder_loaded(*state.library);
            state.feeder.detach();
        }
    }
    state.stopped = feeder_stopped;
    return feeder_stopped;
}

void GpuFrameStream::close() {
    State& state = *state_;
    if (state.handle == nullptr) return;
    if (!stop_feeder()) {
        // Leak the handle rather than freeing it while the detached thread is still using it.
        logger.error("The " + state.backend + " decoder's feeding thread did not stop; its decoder is left open");
    } else if (!close_decoder(*state.library, state.handle)) {
        logger.error(state.file_name + ": the " + state.backend + " decoder did not close in " +
                     std::to_string(close_timeout.count()) + " s; it is left open");
    } else if (state.importable != nullptr) {
        // Safe to free now that the decoder closed and released its import (leaked decoders keep the buffer).
        ::operator delete(state.importable, std::align_val_t{host_import_alignment});
        state.importable = nullptr;
    }
    state.handle = nullptr;
}

GpuFrameStream open_pass_stream(const VideoInfo& info, const DecodePlan& plan, int pool, const std::string& backend,
                                bool vvdec, int vvdec_device, const std::string& ffmpeg, const std::string& ffprobe,
                                bool handover) {
    const std::string decoder = vvdec ? std::string(vvdec_decoder) : backend;
    try {
        return GpuFrameStream(info, plan, vvdec ? vvdec_device : 0, pool, decoder, ffmpeg, ffprobe, handover);
    } catch (const GpuDecodeUnavailableError& error) {
        if (!decodes_with_vulkan(decoder)) {
            throw;
        }
        throw GpuDecodeUnavailableError(error.what(), decoder);  // Tag backend so the caller can disable it.
    }
}

}  // namespace vml
