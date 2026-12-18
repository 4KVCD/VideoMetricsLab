// AV2 decoding helpers using splot (open, packet submission, picture retrieval, drain).
//
// Included by `software_frames.cpp` only (`libraries.h` uses anonymous-namespace globals).

#pragma once

#include <cstddef>
#include <optional>
#include <string>

#include "av2/splot_api.h"
#include "software/decoder.h"
#include "software/libraries.h"

namespace {

// Validates a decoded splot picture, assigns its display-order PTS (`av2/display_order.h`), and queues it.
bool deliver_splot_picture(Decoder *d, SplotPicture &picture) {
    std::optional<Failure> wrong = picture_wrong(d, static_cast<int>(picture.width), static_cast<int>(picture.height),
                                                 picture.layout, static_cast<int>(picture.bit_depth));
    const std::optional<long long> pts = wrong ? std::nullopt : d->display_order.shown();
    if (!wrong && !pts) wrong = Failure{FAILURE_OTHER, "the decoder gave more pictures than packets"};
    if (wrong) {
        g_splot.picture_unref(&picture);
        d->fail(*wrong);
        return false;
    }
    const int slot = take_slot(d);
    if (slot < 0) {
        g_splot.picture_unref(&picture);
        return false;
    }
    d->slots[slot].splot_picture = picture;  // Transfer ownership of the picture ref into the slot.
    picture = SplotPicture{};
    return queue_picture(d, slot, *pts);
}

// Polls splot for one decoded picture, setting `given` if one was delivered. Returns false if stopped.
bool take_splot_picture(Decoder *d, bool &given) {
    given = false;
    if (d->stopped()) return false;
    SplotPicture picture{};
    const int result = g_splot.get_picture(d->dav, &picture);
    if (result == kSplotAgain || result == kSplotEof) return true;
    if (result != kSplotOk) {
        d->fail("splot failed decoding (error " + std::to_string(result) + ")");
        return false;
    }
    given = true;
    return deliver_splot_picture(d, picture);
}

// Opens splot with automatic threading and optional film-grain synthesis (matching `splot_settings` in `cpp/core`).
bool open_splot(Decoder *d, bool apply_grain) {
    SplotSettings settings{};
    g_splot.default_settings(&settings);
    settings.n_threads = 0;
    settings.max_frames_in_flight = 0;
    settings.skip_film_grain = apply_grain ? 0 : 1;
    return g_splot.open(&d->dav, &settings) == kSplotOk;
}

// Submits one temporal unit to splot (draining ready pictures when its input queue is full and after send).
bool push_splot(Decoder *d, const unsigned char *data, int size, long long pts) {
    const SplotDataProps props{pts, 0, 0};
    bool given = false;
    while (true) {
        if (d->stopped()) return false;
        const int result = g_splot.send_data(d->dav, data, static_cast<size_t>(size), &props);
        if (result == kSplotOk) break;
        if (result != kSplotAgain) {
            d->fail("splot failed decoding (error " + std::to_string(result) + ")");
            return false;
        }
        if (!take_splot_picture(d, given)) return false;  // Input queue full; wait for a picture to free space.
    }
    d->display_order.fed(pts);
    do {
        if (!take_splot_picture(d, given)) return false;
    } while (given);
    return true;
}

// Drains all remaining buffered pictures from splot at end-of-stream. Returns false if stopped.
bool finish_splot(Decoder *d) {
    g_splot.drain(d->dav);
    bool given = true;
    while (given) {
        if (!take_splot_picture(d, given)) return false;
    }
    return true;
}

}  // namespace
