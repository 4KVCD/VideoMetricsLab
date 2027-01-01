// AV1 decoding helpers using dav1d (open, packet submission, picture retrieval, drain).
//
// Included by `software_frames.cpp` only: `libraries.h` defines file-local globals in an anonymous
// namespace, so including this header in a second translation unit would create uninitialized duplicates.

#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <optional>
#include <string>

#include "dav1d/dav1d_api.h"
#include "software/decoder.h"
#include "software/libavcodec_decoding.h"
#include "software/libraries.h"

namespace {

// Maps a dav1d picture's layout, bit depth, and matrix to its FFmpeg `AVPixelFormat` (matching `libdav1d.c`).
AVPixelFormat dav1d_pixel_format(const Dav1dPicture &picture) {
    static const AVPixelFormat yuv[4][3] = {
        {AV_PIX_FMT_GRAY8, AV_PIX_FMT_GRAY10, AV_PIX_FMT_GRAY12},           // I400
        {AV_PIX_FMT_YUV420P, AV_PIX_FMT_YUV420P10, AV_PIX_FMT_YUV420P12},  // I420
        {AV_PIX_FMT_YUV422P, AV_PIX_FMT_YUV422P10, AV_PIX_FMT_YUV422P12},  // I422
        {AV_PIX_FMT_YUV444P, AV_PIX_FMT_YUV444P10, AV_PIX_FMT_YUV444P12},  // I444
    };
    static const AVPixelFormat rgb[3] = {AV_PIX_FMT_GBRP, AV_PIX_FMT_GBRP10, AV_PIX_FMT_GBRP12};
    const int layout = picture.p.layout;
    const int bpc = picture.p.bpc;
    if (layout < kDav1dI400 || layout > kDav1dI444 || (bpc != 8 && bpc != 10 && bpc != 12)) return AV_PIX_FMT_NONE;
    const int depth = (bpc - 8) / 2;
    const auto *sequence = static_cast<const Dav1dSequenceHeaderStart *>(picture.seq_hdr);
    if (layout == kDav1dI444 && sequence && sequence->mtrx == kDav1dMatrixIdentity) return rgb[depth];
    return yuv[layout][depth];
}

// Borrow the base planes only for the synchronous decode. The output owns its buffers.
bool enhance_av1(vml_lcevc::Decoder &decoder, const Dav1dPicture &picture, AVFrame *&frame, std::string &why) {
    const auto message = dav1d_lcevc(picture);
    if (!message.size && !decoder.pending()) {
        why = "Missing AV1 LCEVC data";
        return false;
    }
    if (!frame) frame = g_av.av_frame_alloc();
    if (!frame) {
        why = "out of memory";
        return false;
    }
    g_av.av_frame_unref(frame);
    frame->format = dav1d_pixel_format(picture);
    frame->width = picture.p.w;
    frame->height = picture.p.h;
    frame->pts = picture.m.timestamp;
    for (int i = 0; i < 3; ++i) {
        frame->data[i] = static_cast<uint8_t *>(picture.data[i]);
        frame->linesize[i] = static_cast<int>(picture.stride[i != 0]);
    }
    AVFrameSideData payload{};
    payload.data = const_cast<uint8_t *>(message.data);
    payload.size = message.size;
    return decoder.apply(frame_api(), *frame, why, true, message.size ? &payload : nullptr);
}

// Validates a decoded dav1d picture, stores it in a free slot, and queues it for `nvf_pop`. Returns false if stopped.
bool deliver_dav1d_picture(Decoder *d, Dav1dPicture &picture) {
    if (d->lcevc.active() || d->lcevc.pending() || dav1d_lcevc(picture).size) {
        std::string why;
        const bool ok = enhance_av1(d->lcevc, picture, d->frame, why);
        g_dav1d.picture_unref(&picture);
        if (!ok) {
            d->fail(why);
            return false;
        }
        return deliver_frame(d);
    }
    const std::optional<Failure> wrong =
        picture_wrong(d, picture.p.w, picture.p.h, picture.p.layout, picture.p.bpc);
    const long long pts = picture.m.timestamp;
    if (wrong) {
        g_dav1d.picture_unref(&picture);
        d->fail(*wrong);
        return false;
    }
    int slot = take_slot(d);
    if (slot < 0) {
        g_dav1d.picture_unref(&picture);
        return false;
    }
    d->slots[slot].picture = picture;  // Transfer ownership of the picture ref into the slot.
    picture = Dav1dPicture{};
    return queue_picture(d, slot, pts);
}

// Polls dav1d for one decoded picture, setting `given` if one was delivered. Returns false if decoding stopped.
bool get_dav1d_picture(Decoder *d, bool &given) {
    given = false;
    if (d->stopped()) return false;
    Dav1dPicture picture{};
    int result = g_dav1d.get_picture(d->dav, &picture);
    if (result == kDav1dAgain) return true;  // Needs more input data.
    if (result < 0) {
        d->fail("dav1d failed decoding (error " + std::to_string(result) + ")");
        return false;
    }
    given = true;
    return deliver_dav1d_picture(d, picture);
}

// Drains all remaining buffered pictures from dav1d at end-of-stream. Returns false if stopped.
bool drain_dav1d(Decoder *d) {
    bool given = true;
    while (given) {
        if (!get_dav1d_picture(d, given)) return false;
    }
    return true;
}

bool send_dav1d_data(Decoder *d, Dav1dData &data) {
    while (data.sz > 0) {
        if (d->stopped()) {
            g_dav1d.data_unref(&data);
            return false;
        }
        int result = g_dav1d.send_data(d->dav, &data);
        if (result < 0 && result != kDav1dAgain) {
            g_dav1d.data_unref(&data);
            d->fail("dav1d failed decoding (error " + std::to_string(result) + ")");
            return false;
        }
        // Call `get_picture` at most once per `send_data`: a second consecutive call without new data
        // signals EOF/drain to dav1d and stalls its frame-threading pipeline.
        bool given = false;
        if (!get_dav1d_picture(d, given)) {
            g_dav1d.data_unref(&data);
            return false;
        }
    }
    return true;
}

// Opens dav1d with settings matching FFmpeg's `libdav1d` (highest spatial layer only, automatic threads,
// optional film-grain synthesis, silent logger).
bool open_dav1d(Decoder *d, bool apply_grain) {
    const Dav1dSettings settings = dav1d_default_settings(g_dav1d, apply_grain);
    return g_dav1d.open(&d->dav, &settings) >= 0;
}

// Submits one packet to dav1d, prepending any AV1 sequence header extradata before the first packet.
bool push_dav1d(Decoder *d, const unsigned char *data, int size, long long pts) {
    Dav1dData input{};
    const size_t extra = d->extradata.size();
    uint8_t *buffer = g_dav1d.data_create(&input, extra + static_cast<size_t>(size));
    if (!buffer) {
        d->fail("out of memory");
        return false;
    }
    if (extra) memcpy(buffer, d->extradata.data(), extra);
    memcpy(buffer + extra, data, static_cast<size_t>(size));
    d->extradata.clear();
    input.m.timestamp = pts;
    return send_dav1d_data(d, input);
}

}  // namespace
