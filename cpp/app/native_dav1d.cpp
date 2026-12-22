#include "native_dav1d.h"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <type_traits>
#include <vector>

#include "av2/display_order.h"
#include "dav1d_api.h"
#include "ffmpeg_api.h"

#include "vml/gpu_frames.h"
#include "vml/platform/library.h"
#include "vml/splot_library.h"

namespace vml::app {

namespace {

// Process-wide dynamically loaded dav1d function table.
struct Dav1dLibrary {
    std::optional<platform::DynamicLibrary> library;
    QString problem;
    unsigned (*version_api)() = nullptr;
    void (*default_settings)(Dav1dSettings*) = nullptr;
    int (*open)(void**, const Dav1dSettings*) = nullptr;
    int (*send_data)(void*, Dav1dData*) = nullptr;
    int (*get_picture)(void*, Dav1dPicture*) = nullptr;
    int (*apply_grain)(void*, Dav1dPicture*, const Dav1dPicture*) = nullptr;
    void (*flush)(void*) = nullptr;
    void (*close)(void**) = nullptr;
    std::uint8_t* (*data_create)(Dav1dData*, std::size_t) = nullptr;
    void (*data_unref)(Dav1dData*) = nullptr;
    void (*picture_unref)(Dav1dPicture*) = nullptr;

    // Load dav1d from `path`, bind entry points, and verify API major version.
    void load(const std::filesystem::path& path) {
        std::error_code ignored;
        if (!std::filesystem::is_regular_file(path, ignored)) {
            problem = QStringLiteral("dav1d is not bundled");
            return;
        }
        try {
            const platform::DynamicLibrary& loaded = library.emplace(path);
            const auto bind = [&](auto& target, const char* function) {
                target = loaded.function<std::remove_reference_t<decltype(target)>>(function);
            };
            bind(version_api, "dav1d_version_api");
            bind(default_settings, "dav1d_default_settings");
            bind(open, "dav1d_open");
            bind(send_data, "dav1d_send_data");
            bind(get_picture, "dav1d_get_picture");
            if (loaded.find("dav1d_apply_grain")) {
                bind(apply_grain, "dav1d_apply_grain");
            }
            bind(flush, "dav1d_flush");
            bind(close, "dav1d_close");
            bind(data_create, "dav1d_data_create");
            bind(data_unref, "dav1d_data_unref");
            bind(picture_unref, "dav1d_picture_unref");
        } catch (const platform::LibraryError& error) {
            problem = QStringLiteral("dav1d could not be loaded: %1").arg(QString::fromUtf8(error.what()));
            library.reset();
            return;
        }
        if (version_api() >> 16 != kDav1dApiMajor) {
            problem = QStringLiteral("dav1d is not the version VideoMetricsLab was made for");
            library.reset();
        }
    }
};

const Dav1dLibrary& dav1d() {
    static std::once_flag loaded;
    static Dav1dLibrary functions;
    std::call_once(loaded, [] { functions.load(dav1d_library_path()); });
    return functions;
}

// Map dav1d/splot pixel layout (I400..I444) and bit depth to AVPixelFormat.
AVPixelFormat pixel_format(int layout, int depth) {
    static_assert(kDav1dI400 == kSplotI400 && kDav1dI444 == kSplotI444, "dav1d's and splot's layouts");
    const int index = depth == 8 ? 0 : depth == 10 ? 1 : depth == 12 ? 2 : -1;
    if (index < 0) {
        return AV_PIX_FMT_NONE;
    }
    static constexpr AVPixelFormat formats[4][3] = {
        {AV_PIX_FMT_GRAY8, AV_PIX_FMT_GRAY10LE, AV_PIX_FMT_GRAY12LE},
        {AV_PIX_FMT_YUV420P, AV_PIX_FMT_YUV420P10LE, AV_PIX_FMT_YUV420P12LE},
        {AV_PIX_FMT_YUV422P, AV_PIX_FMT_YUV422P10LE, AV_PIX_FMT_YUV422P12LE},
        {AV_PIX_FMT_YUV444P, AV_PIX_FMT_YUV444P10LE, AV_PIX_FMT_YUV444P12LE},
    };
    return layout >= kDav1dI400 && layout <= kDav1dI444 ? formats[layout][index] : AV_PIX_FMT_NONE;
}

// Stateful dav1d wrapper implementing the avcodec send/receive contract.
struct Dav1dDecoder {
    const Dav1dLibrary& api;
    void* context = nullptr;
    // Sequence header prepended before the first packet and after each seek.
    std::vector<std::uint8_t> sequence_header;
    bool header_due = true;
    // Unconsumed remainder of the last sent packet.
    Dav1dData pending{};
    // True after get_picture() has been called since the last send_data().
    bool asked_since_data = false;
    // Currently held output picture (valid until release()).
    Dav1dPicture picture{};
    const bool defer_grain;
    bool finished = false;
    AVColorSpace matrix = AVCOL_SPC_UNSPECIFIED;
    AVColorRange range = AVCOL_RANGE_UNSPECIFIED;
    AVColorPrimaries primaries = AVCOL_PRI_UNSPECIFIED;
    AVColorTransferCharacteristic transfer = AVCOL_TRC_UNSPECIFIED;

    Dav1dDecoder(const Dav1dLibrary& library, bool apply_grain)
        : api(library), defer_grain(apply_grain && library.apply_grain != nullptr) {
        if (!api.library) {
            throw std::runtime_error(api.problem.toStdString());
        }
        Dav1dSettings settings{};
        api.default_settings(&settings);
        // Match FFmpeg's libdav1d defaults: highest spatial layer only, auto
        // threads, silence logging (no console).
        settings.all_layers = 0;
        settings.n_threads = 0;
        settings.max_frame_delay = 0;
        settings.apply_grain = apply_grain && !defer_grain ? 1 : 0;
        settings.logger_callback = nullptr;
        if (api.open(&context, &settings) < 0) {
            throw std::runtime_error("dav1d could not start");
        }
    }

    ~Dav1dDecoder() {
        release();
        if (pending.sz > 0) {
            api.data_unref(&pending);
        }
        api.close(&context);
    }

    int send(const AVPacket* packet) {
        if (packet == nullptr) {
            finished = true;
            return 0;
        }
        if (pending.sz > 0) {
            // Caller must drain via receive() until EAGAIN before sending again.
            return AVERROR(EAGAIN);
        }
        const std::size_t header = header_due ? sequence_header.size() : 0;
        std::uint8_t* buffer = api.data_create(&pending, header + static_cast<std::size_t>(packet->size));
        if (buffer == nullptr) {
            return AVERROR(ENOMEM);
        }
        if (header > 0) {
            std::memcpy(buffer, sequence_header.data(), header);
        }
        std::memcpy(buffer + header, packet->data, static_cast<std::size_t>(packet->size));
        header_due = false;
        pending.m.timestamp = packet->pts != AV_NOPTS_VALUE ? packet->pts : packet->dts;
        return feed();
    }

    // Retry feeding any unconsumed packet data to dav1d.
    int feed() {
        if (pending.sz == 0) {
            return 0;
        }
        // EAGAIN means dav1d's input queue is full; keep `pending` until a picture is pulled.
        const int result = api.send_data(context, &pending);
        if (result < 0 && result != kDav1dAgain) {
            api.data_unref(&pending);
            return result;
        }
        asked_since_data = false;
        return 0;
    }

    int receive(AVFrame* frame) {
        release();
        while (true) {
            if (const int fed = feed(); fed < 0) {
                return fed;
            }
            // Call get_picture() at most once per fed packet until EOF; calling
            // it again immediately forces dav1d to drain its thread pipeline.
            if (asked_since_data && !finished) {
                return AVERROR(EAGAIN);
            }
            const bool draining = asked_since_data;
            const int result = api.get_picture(context, &picture);
            asked_since_data = true;
            if (result == kDav1dAgain) {
                if (pending.sz > 0) {
                    continue;  // Input buffer freed; retry feeding the rest of `pending`.
                }
                if (!finished) {
                    return AVERROR(EAGAIN);
                }
                if (draining) {
                    return AVERROR_EOF;
                }
                continue;  // EOF: loop again to drain remaining buffered frames.
            }
            if (result < 0) {
                return result;
            }
            const AVPixelFormat format = pixel_format(picture.p.layout, picture.p.bpc);
            if (format == AV_PIX_FMT_NONE) {
                release();
                return AVERROR_INVALIDDATA;
            }
            frame->format = format;
            frame->width = picture.p.w;
            frame->height = picture.p.h;
            point_to_planes(frame);
            frame->pts = picture.m.timestamp;
            frame->best_effort_timestamp = picture.m.timestamp;
            frame->colorspace = matrix;
            frame->color_range = range;
            frame->color_primaries = primaries;
            frame->color_trc = transfer;
            return 0;
        }
    }

    void point_to_planes(AVFrame* frame) const {
        const int planes = picture.p.layout == kDav1dI400 ? 1 : 3;
        for (int plane = 0; plane < planes; ++plane) {
            frame->data[plane] = static_cast<std::uint8_t*>(picture.data[plane]);
            frame->linesize[plane] = static_cast<int>(picture.stride[plane == 0 ? 0 : 1]);
        }
    }

    int prepare_for_display(AVFrame* frame) {
        if (!defer_grain) {
            return 0;
        }
        // dav1d returns a new reference even when this picture has no grain.
        Dav1dPicture output{};
        const int result = api.apply_grain(context, &output, &picture);
        if (result < 0) {
            return result;
        }
        api.picture_unref(&picture);
        picture = output;
        point_to_planes(frame);
        return 0;
    }

    void release() {
        if (picture.ref != nullptr || picture.data[0] != nullptr) {
            api.picture_unref(&picture);
        }
        picture = Dav1dPicture{};
    }

    void flush() {
        release();
        if (pending.sz > 0) {
            api.data_unref(&pending);
        }
        pending = Dav1dData{};
        api.flush(context);
        header_due = true;
        asked_since_data = false;
        finished = false;
    }
};

// Map splot error codes to AVERROR.
int splot_error(int result) {
    return result == kSplotDecodeError ? AVERROR_INVALIDDATA : AVERROR(EINVAL);
}

// Stateful splot AV2 wrapper implementing the avcodec send/receive contract.
// Timestamps are tracked in display order via Av2DisplayOrder.
struct SplotDecoder {
    const SplotCalls& api;
    const SplotSettings settings;
    void* context = nullptr;
    // Unconsumed temporal unit held when splot's input queue is full.
    std::vector<std::uint8_t> pending;
    long long pending_stamp = 0;
    bool has_pending = false;
    // Currently held output picture (valid until release()).
    SplotPicture picture{};
    bool holding = false;
    // For what the stream leaves unspecified.
    AVColorSpace matrix = AVCOL_SPC_UNSPECIFIED;
    AVColorRange range = AVCOL_RANGE_UNSPECIFIED;
    // Display-order timestamp tracker for fed temporal units.
    Av2DisplayOrder display_order;
    bool finished = false;
    bool drained = false;

    SplotDecoder(const SplotLibrary& library, bool apply_grain)
        : api(library.calls), settings(library.library ? splot_settings(library.calls, apply_grain) : SplotSettings{}) {
        if (!library.library) {
            throw std::runtime_error(library.problem);
        }
        if (api.open(&context, &settings) != kSplotOk) {
            throw std::runtime_error("splot could not start");
        }
    }

    ~SplotDecoder() {
        release();
        api.close(&context);
    }

    int send(const AVPacket* packet) {
        if (packet == nullptr) {
            finished = true;
            return 0;
        }
        if (has_pending) {
            // Caller must drain via receive() until EAGAIN before sending again.
            return AVERROR(EAGAIN);
        }
        pending.assign(packet->data, packet->data + packet->size);
        pending_stamp = packet->pts != AV_NOPTS_VALUE ? packet->pts : packet->dts;
        has_pending = true;
        return feed();
    }

    // Retry feeding the held temporal unit if splot's queue has space.
    int feed() {
        if (!has_pending || context == nullptr) {
            return 0;
        }
        const SplotDataProps props{pending_stamp, 0, 0};
        const int result = api.send_data(context, pending.data(), pending.size(), &props);
        if (result == kSplotAgain) {
            return 0;  // Queue full; retry after pulling a picture.
        }
        has_pending = false;
        if (result != kSplotOk) {
            return splot_error(result);
        }
        display_order.fed(pending_stamp);  // Accepted; expect a corresponding output picture.
        return 0;
    }

    int receive(AVFrame* frame) {
        release();
        if (context == nullptr) {
            return AVERROR(EINVAL);  // Reopen failed during flush().
        }
        while (true) {
            if (const int fed = feed(); fed < 0) {
                return fed;
            }
            if (finished && !has_pending && !drained) {
                api.drain(context);  // Signal EOF to flush buffered pictures.
                drained = true;
            }
            const int result = api.get_picture(context, &picture);
            if (result == kSplotAgain) {
                if (has_pending) {
                    continue;  // Queue has space now; feed pending unit.
                }
                return AVERROR(EAGAIN);
            }
            if (result == kSplotEof) {
                // Every fed unit must produce a picture, or timestamps are misaligned.
                return display_order.empty() ? AVERROR_EOF : AVERROR_INVALIDDATA;
            }
            if (result != kSplotOk) {
                return splot_error(result);
            }
            holding = true;
            const AVPixelFormat format = pixel_format(picture.layout, static_cast<int>(picture.bit_depth));
            const std::optional<long long> time = display_order.shown();
            if (format == AV_PIX_FMT_NONE || !time) {
                release();
                return AVERROR_INVALIDDATA;
            }
            frame->format = format;
            frame->width = static_cast<int>(picture.width);
            frame->height = static_cast<int>(picture.height);
            const int planes = picture.layout == kSplotI400 ? 1 : 3;
            for (int plane = 0; plane < planes; ++plane) {
                frame->data[plane] = static_cast<std::uint8_t*>(const_cast<void*>(picture.planes[plane].data));
                frame->linesize[plane] = static_cast<int>(picture.planes[plane].stride);
            }
            frame->pts = *time;
            frame->best_effort_timestamp = *time;
            frame->colorspace = matrix;
            frame->color_range = range;
            frame->color_primaries = AVCOL_PRI_UNSPECIFIED;
            frame->color_trc = AVCOL_TRC_UNSPECIFIED;
            if (splot_says_colour(picture.color)) {
                frame->color_primaries = static_cast<AVColorPrimaries>(picture.color.primaries);  // H.273 codes match FFmpeg.
                frame->color_trc = static_cast<AVColorTransferCharacteristic>(picture.color.transfer);
                if (picture.color.matrix != AVCOL_SPC_UNSPECIFIED) {
                    frame->colorspace = static_cast<AVColorSpace>(picture.color.matrix);
                }
                frame->color_range = picture.color.full_range ? AVCOL_RANGE_JPEG : AVCOL_RANGE_MPEG;
            }
            return 0;
        }
    }

    void release() {
        if (holding) {
            api.picture_unref(&picture);
            holding = false;
        }
        picture = SplotPicture{};
    }

    // splot lacks a flush API; close and reopen with the same settings.
    void flush() {
        release();
        api.close(&context);
        if (api.open(&context, &settings) != kSplotOk) {
            context = nullptr;
        }
        pending.clear();
        has_pending = false;
        display_order.clear();
        finished = false;
        drained = false;
    }
};

}  // namespace

struct Dav1dVideo::State : Dav1dDecoder {
    using Dav1dDecoder::Dav1dDecoder;
};

std::optional<QString> Dav1dVideo::unavailable() {
    return dav1d().library ? std::nullopt : std::optional(dav1d().problem);
}

Dav1dVideo::Dav1dVideo(const AVCodecParameters& stream, bool apply_grain)
    : state_(std::make_unique<State>(dav1d(), apply_grain)) {
    state_->matrix = stream.color_space;
    state_->range = stream.color_range;
    state_->primaries = stream.color_primaries;
    state_->transfer = stream.color_trc;
    // Extract the sequence header OBU following the 4-byte av1C header.
    if (stream.extradata_size > 4 && (stream.extradata[0] & 0x80) != 0) {
        state_->sequence_header.assign(stream.extradata + 4, stream.extradata + stream.extradata_size);
    }
}

Dav1dVideo::~Dav1dVideo() = default;
int Dav1dVideo::send(const AVPacket* packet) { return state_->send(packet); }
int Dav1dVideo::receive(AVFrame* frame) { return state_->receive(frame); }
int Dav1dVideo::prepare_for_display(AVFrame* frame) { return state_->prepare_for_display(frame); }
void Dav1dVideo::release() { state_->release(); }
void Dav1dVideo::flush() { state_->flush(); }

struct SplotVideo::State : SplotDecoder {
    using SplotDecoder::SplotDecoder;
};

std::optional<QString> SplotVideo::unavailable() {
    const SplotLibrary& splot = splot_library();
    return splot.library ? std::nullopt : std::optional(QString::fromStdString(splot.problem));
}

SplotVideo::SplotVideo(bool apply_grain, const std::string& color_space, const std::string& color_range)
    : state_(std::make_unique<State>(splot_library(), apply_grain)) {
    if (const int matrix = av_color_space_from_name(color_space.c_str()); matrix >= 0) {
        state_->matrix = static_cast<AVColorSpace>(matrix);
    }
    if (const int range = av_color_range_from_name(color_range.c_str()); range >= 0) {
        state_->range = static_cast<AVColorRange>(range);
    }
}

SplotVideo::~SplotVideo() = default;
int SplotVideo::send(const AVPacket* packet) { return state_->send(packet); }
int SplotVideo::receive(AVFrame* frame) { return state_->receive(frame); }
void SplotVideo::release() { state_->release(); }
void SplotVideo::flush() { state_->flush(); }

}  // namespace vml::app
