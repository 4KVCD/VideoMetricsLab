// Decoding AV2 with splot: starting it, feeding it and taking its pictures.
//
// Included by software_frames.cpp only: the libraries and the error counts are
// variables of an unnamed namespace (libraries.h), so a second file including it
// (native/ is on the app's include path) would silently get its own, never set.

#pragma once

#include <cstddef>
#include <optional>
#include <string>

#include "av2/splot_api.h"
#include "software/decoder.h"
#include "software/libraries.h"

namespace {

// splot's picture, checked, timed (av2/display_order.h) and queued; or why
// decoding stops. False when decoding has stopped.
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
    d->slots[slot].splot_picture = picture;  // the reference moves into the slot
    picture = SplotPicture{};
    return queue_picture(d, slot, *pts);
}

// Takes splot's next picture, if it has one (`given`): at once where it wants
// data, else (its input full, or drained) once it has decoded one. False when
// decoding has stopped; at the end of a drained stream, true and not given.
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

// Starts splot: as many threads as the CPU has, the film grain added unless
// the video is scored without it (as cpp/core's splot_settings).
bool open_splot(Decoder *d, bool apply_grain) {
    SplotSettings settings{};
    g_splot.default_settings(&settings);
    settings.n_threads = 0;
    settings.max_frames_in_flight = 0;
    settings.skip_film_grain = apply_grain ? 0 : 1;
    return g_splot.open(&d->dav, &settings) == kSplotOk;
}

// One temporal unit to splot, which copies it: when it is full, the pictures
// it gives first. Then the pictures it has ready. False when decoding has
// stopped.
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
        if (!take_splot_picture(d, given)) return false;  // full: waits for a picture
    }
    d->display_order.fed(pts);
    do {
        if (!take_splot_picture(d, given)) return false;
    } while (given);
    return true;
}

// At the end: every picture splot holds, once it has decoded them. False when
// decoding has stopped.
bool finish_splot(Decoder *d) {
    g_splot.drain(d->dav);
    bool given = true;
    while (given) {
        if (!take_splot_picture(d, given)) return false;
    }
    return true;
}

}  // namespace
