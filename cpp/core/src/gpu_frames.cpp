#include "vml/gpu_frames.h"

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

// How long closing a stream waits for its feeding thread to stop.
constexpr std::chrono::seconds feeder_timeout(30);

}  // namespace

struct GpuFrameStream::State {
    std::optional<RangeSeek> seek;
    std::string codec;  // the plan's
    std::optional<StreamFormat> format;  // the plan's, where it is not 4:2:0
    bool keeps_own_chroma = false;       // the plan's
    std::optional<Picture> first_in_range;  // skip_after_seek's, for next() to give

    explicit State(std::string_view backend_name)
        : backend(backend_name),
          decoder(backend_name == software_decoder ? "the software decoder" : "the GPU's decoder"),
          checks(decoder) {}

    // The decoder's last error message.
    std::string error_text() const {
        std::array<char, 1024> text{};
        library->error(handle, text.data(), static_cast<int>(text.size()));
        return buffer_text(text.data(), text.size());
    }

    // The kind of the decoder's last error. None but FAILURE_OTHER says anything against the GPU's decoding of the
    // batch's other videos.
    FailureKind failure_kind() const {
        const int kind = library->failure_kind != nullptr ? library->failure_kind(handle) : FAILURE_OTHER;
        return kind > FAILURE_OTHER && kind <= FAILURE_FORMAT_CHANGES ? FailureKind(kind) : FAILURE_OTHER;
    }

    // `error` of the checks of its pictures, as this decoder's. Repeated timestamps are the file's: the GPU's
    // decoding stays trusted.
    GpuDecodeFailedError checks_failed(const GpuDecodeFailedError& error) const {
        return GpuDecodeFailedError(error.what(), backend,
                                    backend != software_decoder && error.kind() != DecodeFailure::timestamps_repeat,
                                    error.kind());
    }

    std::string backend;
    std::string decoder;    // for messages
    std::string file_name;  // the video's, for the log
    std::filesystem::path video;
    PictureChecks checks;
    const DecoderLibrary* library = nullptr;
    // AV1's sequence header or FFV1's configuration, which the decoder may
    // read for as long as it runs.
    std::vector<unsigned char> configuration;
    void* handle = nullptr;
    // Whether the pictures are handed over on the GPU (handover()).
    bool handover = false;
    bool lends_planes = false;   // gives_planes()
    bool untimed = false;        // DecodePlan::untimed
    bool software_only = false;  // DecodePlan::software_only
    std::size_t frame_bytes = 0;  // the plan's
    // importable_buffer's, of importable_bytes: freed by close() once the decoder that imported it has closed, and
    // never by this state's destructor, which a feeding thread left running may reach while the decoder still holds it.
    std::uint8_t* importable = nullptr;
    std::unique_ptr<PacketSource> reader;
    bool reader_started = false;  // FFmpeg's, as the stream is made; AV2's own as it starts
    std::atomic<bool> closing{false};

    void* open(const DecoderLibrary& opening, const NativeParams& params, std::string& said) {
        return open_decoder(opening, params, format, keeps_own_chroma, said);
    }

    // What ended the feeding thread, when it failed.
    std::mutex feed_mutex;
    std::optional<std::string> feed_error;

    std::thread feeder;
    std::mutex feeder_mutex;
    std::condition_variable feeder_ended_signal;
    bool feeder_ended = false;

    // The feeding thread: gives FFmpeg's packets to the decoder, noting each
    // packet's timestamp for the checks of the pictures. It keeps its own
    // copy of the decoder's handle, which a close that gives up on this
    // thread clears.
    void feed() {
        void* const decoder_handle = handle;
        try {
            std::vector<std::uint8_t> data;
            long long pts = 0;
            int flags = 0;
            // An H.264 stream sought to an I picture with a recovery point (h264_opens_cleanly): the packets
            // after it in decode order stamped before it are its leading pictures, which may refer to pictures
            // before the seek and which the decoders may drop; they come out, if at all, before the range.
            const bool leading_may_drop = seek.has_value() && codec == "h264";
            std::optional<long long> first_pts;
            while (reader->next(data, pts, flags)) {
                if (!(flags & no_picture_flag)) {
                    if (!first_pts) {
                        first_pts = pts;
                    }
                    checks.fed(pts, (flags & discard_flag) != 0, leading_may_drop && pts < *first_pts);
                }
                if (library->push(decoder_handle, data.data(), static_cast<int>(data.size()), pts) != 0) {
                    return;  // a decoder error, or a close: next() reports it
                }
            }
            library->finish(decoder_handle);
        } catch (const std::exception& error) {
            stop_feeding(decoder_handle, error.what());
        } catch (...) {
            stop_feeding(decoder_handle, "feeding the decoder failed");
        }
    }

    // The feeding failed: next() says why, unless the stream is closing.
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
                               bool handover, std::optional<double> start)
    : state_(std::make_shared<State>(backend)) {
    State& state = *state_;
    state.file_name = platform::path_text(info.path.filename());
    state.video = info.path;
    if (!decodes_codec(plan.codec, backend)) {
        throw GpuDecodeUnavailableError(plan.codec + " is not decoded by the " + std::string(backend) + " decoder");
    }
    if (const std::optional<std::string> refusal = scaling_refusal(plan, ffmpeg)) {
        throw GpuDecodeUnavailableError(*refusal);
    }
    const Rounding rounding = plan_rounding(plan, ffmpeg);
    // The GPUs' scalers (NVIDIA's, the D3D11 shader) round as FFmpeg's x86
    // builds and its C code do, not as its arm64 ones: only the CPU's does.
    if (rounding == ROUNDING_ARM64 && backend != software_decoder && backend != apple_decoder) {
        throw GpuDecodeUnavailableError("the " + std::string(backend) +
                                        " decoder's scaler does not round as this FFmpeg (an arm64 build) does");
    }
    state.library = &load_decoder(backend);
    // Windows' decoder below is tried for the AMD backend: both take the same adapter.
    device = decoder_device(backend, device);
    if (backend == nvidia_decoder && device < 0) {
        throw GpuDecodeUnavailableError("the GPU chosen is not one CUDA lists");
    }
    state.lends_planes = can_lend_planes(plan, backend);
    state.frame_bytes = plan.frame_bytes();
    state.untimed = plan.untimed;
    state.software_only = plan.software_only;
    std::vector<std::string> reader_options = plan.untimed ? info.input_options() : std::vector<std::string>();
    state.seek = plan.seek;
    state.codec = plan.codec;
    state.keeps_own_chroma = plan.keeps_own_chroma;
    state.format = stream_format(plan);
    if (plan.seek) {
        reader_options.insert(reader_options.end(), {"-copyts", "-ss", format_fixed(plan.seek->start, 9)});
    }
    if (start) {
        // As the stills' -ss (frame_extract.cpp): FFmpeg reads it to the microsecond.
        reader_options.insert(reader_options.end(), {"-ss", format_fixed(*start, 9)});
    }
    if (plan.codec == "av2") {
        const Rational rate = frame_rate(info);
        state.reader = std::make_unique<Av2PacketSource>(info.path, Rational{rate.denominator, rate.numerator}, start);
    } else {
        auto reader = std::make_unique<PacketReader>(ffmpeg, info.path, plan.codec, reader_options, plan.untimed);
        reader->decode_with_stream_parameter_sets(ffprobe);
        // FFmpeg started now, its first packets (~50-100 ms) read while the decoder opens and the caller sets up
        // its scorer; nothing it reads depends on either. A stream that then fails to open ends it (~PacketReader).
        reader->start();
        state.reader = std::move(reader);
        state.reader_started = true;
    }
    state.configuration = configuration(ffprobe, info.path, plan.codec);
    // vvdec-vulkan's decoder only hands over: on the GPU, or into host memory it imported
    state.handover = backend == nvidia_decoder || backend == vvdec_decoder || (handover && can_hand_over(plan, backend));
    std::string said;
    if (state.handover && backend == amd_decoder) {
        // Windows' own decoder first (native/mf_frames.cpp): the same decoder
        // hardware as AMF's, faster and with less CPU. Where it cannot be used
        // (not bundled, or no decoder for the codec on the GPU; HEVC's and
        // AV1's come with Windows' video extensions), AMF's is.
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
        // AMF's AV1 decoder, handing over, answers some packets (temporal
        // units with hidden frames) with AMF_REPEAT, having taken part of
        // them: neither going on nor submitting them again gives the right
        // pictures (a Radeon 8060S: pictures missing, or VMAF 8-30 where it
        // is 98). Into system memory it decodes them right.
        logger.info(state.file_name + ": AMF decodes AV1 into system memory, not handing its pictures over");
        state.handover = false;
    }
    if (state.handover && backend != nvidia_decoder && state.handle == nullptr) {
        state.handle = state.open(*state.library, native_params(plan, rounding, device, pool, state.configuration, true), said);
        if (state.handle == nullptr && backend == vvdec_decoder) {
            // It has no system-memory route: its own reason, not a second open's refusal
            throw GpuDecodeUnavailableError(said.empty() ? state.decoder + " could not start" : said);
        }
        if (state.handle == nullptr) {
            logger.info(state.file_name + ": the GPU's pictures go through system memory (" + said + ")");
            state.handover = false;
        }
    }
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
        // Closing gives up on what does not stop; nothing is left to report.
    }
}

void GpuFrameStream::start() {
    if (!state_->reader_started) {
        state_->reader->start();  // AV2's, read in this process: nothing to hide by starting it early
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
        // The only decoder for its pictures: decoding them again by another
        // route would fail the same way. (VVdeC on the CPU is another for
        // vvdec-vulkan's.)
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
        // skip_after_seek had to take it to know it was there
        return std::exchange(state.first_in_range, std::nullopt);
    }
    while (true) {
        cancel.throw_if_cancelled();
        int slot = 0;
        long long pts = 0;
        int code = 0;
        while ((code = state.library->pop(state.handle, 100, &slot, &pts)) == NVF_FRAME) {
            if (state.untimed) {
                // Each picture comes back with its own packet's time, given
                // in decode order; shown in display order, it is the next due.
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
            throw VideoSizeChanged(said, state.video);  // software decoding scales it (size_changes.h)
        }
        if (kind == FAILURE_FORMAT_CHANGES) {
            throw VideoSizeChanged(said, state.video, same_size);  // software decoding keeps its size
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
            picture = next_picture(cancel);  // not next(): a failure here is the seek's (SeekRefused), not final
        } catch (const GpuDecodeFailedError& error) {
            // A decoder that refuses the file itself (an interlaced video, its chroma or bit depth) would refuse
            // it from its start too: that is no fault of the seek, which stays on for the run, and the pass goes
            // to FFmpeg as it would have unsought. Taken for the seek's, it turned seeking off for the run, the
            // pass was made again from the start by the same decoders, which refused again, and FFmpeg then
            // decoded the video from its start to the range (an interlaced H.264 Blu-ray: 408 s for 240 frames at
            // frame 60,000).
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
            on_skipped(number + 1 - saved);  // numbered from the picture the seek landed on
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
        if (!pin(buffer, bytes)) {
            ::operator delete(buffer, std::align_val_t{host_import_alignment});  // nothing was imported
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
    if (state.library->import_memory != nullptr) {  // NVIDIA's
        result = state.library->import_memory(state.handle, handle, size, 1, &address, &memory);
    } else if (state.library->import_vulkan != nullptr && exporter != nullptr) {  // AMD's
        result = state.library->import_vulkan(state.handle, handle, size, exporter->memory_type,
                                              exporter->device_uuid.data(), exporter->driver_uuid.data(), &address,
                                              &memory);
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
           !decodes_with_vulkan(state_->backend);  // (each copies into memory it imported itself: both_copy_on_gpu)
}

bool GpuFrameStream::pin(void* host, std::uint64_t size) {
    State& state = *state_;
    return state.handover && state.library->pin != nullptr && state.handle != nullptr &&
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
}

void GpuFrameStream::close() {
    State& state = *state_;
    if (state.handle == nullptr) {
        return;
    }
    state.closing = true;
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
            // It holds the state, which lives on with it, and the library it
            // feeds stays loaded for it, even as the program ends.
            keep_decoder_loaded(*state.library);
            state.feeder.detach();
        }
    }
    if (!feeder_stopped) {
        // Never seen: leaking the decoder is safer than freeing it under the
        // running thread.
        logger.error("The " + state.backend + " decoder's feeding thread did not stop; its decoder is left open");
    } else if (!close_decoder(*state.library, state.handle)) {
        logger.error(state.file_name + ": the " + state.backend + " decoder did not close in " +
                     std::to_string(close_timeout.count()) + " s; it is left open");
    } else if (state.importable != nullptr) {
        // The decoder released its import as it closed (a decoder left open keeps the buffer)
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
        throw GpuDecodeUnavailableError(error.what(), decoder);  // for the caller to turn it off
    }
}

}  // namespace vml
