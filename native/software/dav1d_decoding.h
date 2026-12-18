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
#include "software/libraries.h"

namespace {

Dav1dPicture &held_picture(Slot &slot, const Dav1d &) { return slot.picture; }

// Validates a decoded dav1d picture, stores it in a free slot, and queues it for `nvf_pop`. Returns false if stopped.
template <typename Api>
bool deliver_picture(Decoder *d, const Api &api, typename Api::Picture &picture) {
    const std::optional<Failure> wrong =
        picture_wrong(d, picture.p.w, picture.p.h, picture.p.layout, picture.p.bpc);
    const long long pts = picture.m.timestamp;
    if (wrong) {
        api.picture_unref(&picture);
        d->fail(*wrong);
        return false;
    }
    int slot = take_slot(d);
    if (slot < 0) {
        api.picture_unref(&picture);
        return false;
    }
    held_picture(d->slots[slot], api) = picture;  // Transfer ownership of the picture ref into the slot.
    picture = typename Api::Picture{};
    return queue_picture(d, slot, pts);
}

// Polls dav1d for one decoded picture, setting `given` if one was delivered. Returns false if decoding stopped.
template <typename Api>
bool get_picture(Decoder *d, const Api &api, bool &given) {
    given = false;
    if (d->stopped()) return false;
    typename Api::Picture picture{};
    int result = api.get_picture(d->dav, &picture);
    if (result == kDav1dAgain) return true;  // Needs more input data.
    if (result < 0) {
        d->fail(std::string(api.name) + " failed decoding (error " + std::to_string(result) + ")");
        return false;
    }
    given = true;
    return deliver_picture(d, api, picture);
}

// Drains all remaining buffered pictures from dav1d at end-of-stream. Returns false if stopped.
template <typename Api>
bool drain_pictures(Decoder *d, const Api &api) {
    bool given = true;
    while (given) {
        if (!get_picture(d, api, given)) return false;
    }
    return true;
}

template <typename Api>
bool send_data(Decoder *d, const Api &api, typename Api::Data &data) {
    while (data.sz > 0) {
        if (d->stopped()) {
            api.data_unref(&data);
            return false;
        }
        int result = api.send_data(d->dav, &data);
        if (result < 0 && result != kDav1dAgain) {
            api.data_unref(&data);
            d->fail(std::string(api.name) + " failed decoding (error " + std::to_string(result) + ")");
            return false;
        }
        // Call `get_picture` at most once per `send_data`: a second consecutive call without new data
        // signals EOF/drain to dav1d and stalls its frame-threading pipeline.
        bool given = false;
        if (!get_picture(d, api, given)) {
            api.data_unref(&data);
            return false;
        }
    }
    return true;
}

// Opens dav1d with settings matching FFmpeg's `libdav1d` (highest spatial layer only, automatic threads,
// optional film-grain synthesis, silent logger).
template <typename Api>
bool open_dav(Decoder *d, const Api &api, bool apply_grain) {
    typename Api::Settings settings{};
    api.default_settings(&settings);
    settings.all_layers = 0;
    settings.n_threads = 0;
    settings.max_frame_delay = 0;
    settings.apply_grain = apply_grain ? 1 : 0;
    settings.logger_callback = nullptr;  // Silence dav1d logs so they don't pollute scoring stderr.
    return api.open(&d->dav, &settings) >= 0;
}

// Submits one packet to dav1d, prepending any AV1 sequence header extradata before the first packet.
template <typename Api>
bool push_dav(Decoder *d, const Api &api, const unsigned char *data, int size, long long pts) {
    typename Api::Data input{};
    const size_t extra = d->extradata.size();
    uint8_t *buffer = api.data_create(&input, extra + static_cast<size_t>(size));
    if (!buffer) {
        d->fail("out of memory");
        return false;
    }
    if (extra) memcpy(buffer, d->extradata.data(), extra);
    memcpy(buffer + extra, data, static_cast<size_t>(size));
    d->extradata.clear();
    input.m.timestamp = pts;
    return send_data(d, api, input);
}

}  // namespace
