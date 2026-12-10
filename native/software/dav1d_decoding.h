// Decoding AV1 with dav1d: starting it, feeding it and taking its pictures.
//
// Included by software_frames.cpp only: the libraries and the error counts are
// variables of an unnamed namespace (libraries.h), so a second file including it
// (native/ is on the app's include path) would silently get its own, never set.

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

// A picture dav1d has decoded, checked and queued. False when decoding has stopped.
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
    held_picture(d->slots[slot], api) = picture;  // the reference moves into the slot
    picture = typename Api::Picture{};
    return queue_picture(d, slot, pts);
}

// Asks dav1d for a picture: delivers it if it has one, and says if it had
// (`given`). False when decoding has stopped.
template <typename Api>
bool get_picture(Decoder *d, const Api &api, bool &given) {
    given = false;
    if (d->stopped()) return false;
    typename Api::Picture picture{};
    int result = api.get_picture(d->dav, &picture);
    if (result == kDav1dAgain) return true;  // more data wanted
    if (result < 0) {
        d->fail(std::string(api.name) + " failed decoding (error " + std::to_string(result) + ")");
        return false;
    }
    given = true;
    return deliver_picture(d, api, picture);
}

// At the end: every picture dav1d holds. False when decoding has stopped.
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
        // Taken (data is empty), or the decoder wants its pictures taken first.
        // Only one is asked for: a second ask with no data sent between means
        // the video has ended to dav1d, which then waits for the pictures in
        // the making, so that its frame threads no longer work side by side.
        bool given = false;
        if (!get_picture(d, api, given)) {
            api.data_unref(&data);
            return false;
        }
    }
    return true;
}

// Starts dav1d as FFmpeg's libdav1d decoder starts it: the
// operating point's highest spatial layer only, film grain applied unless
// the video is scored without it; its own threads. False when it cannot.
template <typename Api>
bool open_dav(Decoder *d, const Api &api, bool apply_grain) {
    typename Api::Settings settings{};
    api.default_settings(&settings);
    settings.all_layers = 0;
    settings.n_threads = 0;
    settings.max_frame_delay = 0;
    settings.apply_grain = apply_grain ? 1 : 0;
    settings.logger_callback = nullptr;  // its messages would go to the scoring process's stderr
    return api.open(&d->dav, &settings) >= 0;
}

// One packet to dav1d (AV1's sequence header before the first, as the GPU
// decoders are given it). False when decoding has stopped.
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
