// splot's C API, as mirrored: the structures, constants and calls of its
// splot.h that the app's AV2 decoding uses, laid out as that header lays them
// out (as dav1d/dav1d_api.h mirrors dav1d's), so that the app needs neither
// the header nor an import library and loads splot by its path
// (splot_library_path). splot (github.com/splotlabs/splot) is an AV2 decoder
// in Rust; scripts/build_splot.ps1 pins its commit. Plain C++, shared by the
// app, its probe and the software frame decoder.
#pragma once

#include <stddef.h>
#include <stdint.h>

#include <type_traits>

// splot 0.3.0 (commit 9936d78c, 2026-12-08).
constexpr const char *kSplotVersion = "0.3.0";

constexpr int kSplotOk = 0;
// splot_send_data: full, take pictures and send the same data again;
// splot_get_picture: no picture is ready yet, send more data first.
constexpr int kSplotAgain = -1;
// splot_get_picture: drained, no picture follows.
constexpr int kSplotEof = -2;
constexpr int kSplotInvalid = -3;
// The stream failed to decode; the decoder takes no more data (later calls
// give kSplotStateError).
constexpr int kSplotDecodeError = -4;
constexpr int kSplotStateError = -5;

// SplotPixelLayout's values (dav1d's too).
constexpr int kSplotI400 = 0;
constexpr int kSplotI420 = 1;
constexpr int kSplotI422 = 2;
constexpr int kSplotI444 = 3;

struct SplotSettings {
    uint32_t n_threads;             // 0: one per logical core
    uint32_t max_frames_in_flight;  // frames decoded at once; 0: from n_threads
    uint8_t skip_film_grain;        // 1 leaves the film grain out
    // Which layers and operating point to output: 0, all of them (unused).
    uint8_t temporal_output_mask, embedded_output_mask, reserved0;
    uint32_t extended_output_mask;
    uint8_t operating_point[4];  // splot's SplotOperatingPoint: scope, xlayer_id, ops_id, index
    uint8_t reserved[20];
};
struct SplotDataProps {
    int64_t pts, duration;
    uint64_t user_data;
};
// H.273's codes (AV2's content interpretation, its sets made codes); 2, 2, 2
// and limited range where the stream says none.
struct SplotColor {
    uint8_t primaries, transfer, matrix, full_range;
};
// One plane of a picture, from its first visible sample (null for U and V of
// kSplotI400). 10-bit samples are uint16_t, in the low bits.
struct SplotPlane {
    const void *data;
    ptrdiff_t stride;  // bytes, a multiple of 64
    uint32_t width, height;
};
// SplotFilmGrainState's values.
constexpr int kSplotFilmGrainNone = 0;  // the stream signals no film grain
struct SplotPicture {
    SplotPlane planes[3];    // Y, U, V
    uint32_t width, height;  // visible, in luma samples
    uint32_t bit_depth;      // 8 or 10
    int layout;              // kSplotI400 to kSplotI444
    SplotColor color;
    SplotDataProps props;  // of the unit that coded or showed it
    // kSplotFilmGrainNone, or the stream signals film grain (left out or added).
    int film_grain_state;
    // The frame's type and layers, where in the stream it was coded and its
    // atlases (unused).
    int frame_type;
    uint8_t temporal_layer_id, embedded_layer_id, extended_layer_id;
    uint64_t provenance[6];
    size_t atlas_count;
    void *internal;
};
// As splot.h lays them out (LP64 and LLP64 alike).
static_assert(sizeof(SplotSettings) == 40 && offsetof(SplotSettings, extended_output_mask) == 12 &&
                  offsetof(SplotSettings, operating_point) == 16,
              "SplotSettings");
static_assert(sizeof(SplotPlane) == 24 && offsetof(SplotPicture, width) == 72 && offsetof(SplotPicture, layout) == 84 &&
                  offsetof(SplotPicture, color) == 88 && offsetof(SplotPicture, props) == 96 &&
                  offsetof(SplotPicture, film_grain_state) == 120 && offsetof(SplotPicture, provenance) == 136 &&
                  offsetof(SplotPicture, internal) == 192 && sizeof(SplotPicture) == 200,
              "SplotPicture");

// splot's calls, as the app binds them by name.
struct SplotCalls {
    const char *(*version)() = nullptr;
    void (*default_settings)(SplotSettings *) = nullptr;
    int (*open)(void **, const SplotSettings *) = nullptr;
    int (*send_data)(void *, const uint8_t *, size_t, const SplotDataProps *) = nullptr;
    void (*drain)(void *) = nullptr;
    int (*get_picture)(void *, SplotPicture *) = nullptr;
    void (*picture_unref)(SplotPicture *) = nullptr;
    void (*close)(void **) = nullptr;

    // Binds each call with `find(name)`, which gives a function's address or
    // nullptr. Returns the name of the first one missing, or nullptr.
    template <typename Find>
    const char *bind(Find &&find) {
        const char *missing = nullptr;
        const auto one = [&](auto &target, const char *name) {
            // Through void *: GetProcAddress's FARPROC, cast straight to
            // another function type, draws GCC's -Wcast-function-type.
            const auto address = reinterpret_cast<void *>(find(name));
            target = reinterpret_cast<std::remove_reference_t<decltype(target)>>(address);
            if (!target && !missing) missing = name;
        };
        one(version, "splot_version");
        one(default_settings, "splot_default_settings");
        one(open, "splot_open");
        one(send_data, "splot_send_data");
        one(drain, "splot_drain");
        one(get_picture, "splot_get_picture");
        one(picture_unref, "splot_picture_unref");
        one(close, "splot_close");
        return missing;
    }
};

// Whether a picture's colour is said by its stream: codes other than
// unspecified, or full range. (The stream's colour description may also say
// unspecified and limited, which tells nothing either.)
inline bool splot_says_colour(const SplotColor &color) {
    return color.primaries != 2 || color.transfer != 2 || color.matrix != 2 || color.full_range != 0;
}
