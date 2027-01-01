// dav1d's structures, as mirrored: the few of its public API that the app's AV1 decoding uses, laid out as dav1d's
// headers lay them out, so that the app needs neither those headers nor an import library and loads dav1d.dll by its
// path. Used by software_frames.cpp (the GPU metrics' software decoder) and by Video Compare's playback
// (cpp/app/native_dav1d.cpp); each checks dav1d's API version before use.
#pragma once

#include <errno.h>
#include <stddef.h>
#include <stdint.h>

#include <type_traits>

// dav1d's API 7 (dav1d 1.x from 1.3 on).
struct Dav1dUserData {
    const uint8_t *data;
    void *ref;
};
struct Dav1dDataProps {
    int64_t timestamp, duration, offset;
    size_t size;
    Dav1dUserData user_data;
};
struct Dav1dData {
    const uint8_t *data;
    size_t sz;
    void *ref;
    Dav1dDataProps m;
};
struct Dav1dPictureParameters {
    int w, h;
    int layout;  // Dav1dPixelLayout: 1 is I420
    int bpc;
};
struct Dav1dPicture {
    void *seq_hdr, *frame_hdr;
    void *data[3];
    ptrdiff_t stride[2];
    Dav1dPictureParameters p;
    Dav1dDataProps m;
    void *content_light, *mastering_display, *itut_t35;
    size_t n_itut_t35;
    uintptr_t reserved[4];
    void *frame_hdr_ref, *seq_hdr_ref, *content_light_ref, *mastering_display_ref, *itut_t35_ref;
    uintptr_t reserved_ref[4];
    void *ref;
    void *allocator_data;
};
// ITU-T T.35 messages are attached to the displayed picture after reordering.
struct Dav1dT35 {
    uint8_t country, extension;
    size_t size;
    const uint8_t *data;
};
inline Dav1dT35 dav1d_lcevc(const Dav1dPicture &picture) {
    const auto *messages = static_cast<const Dav1dT35 *>(picture.itut_t35);
    for (size_t i = 0; i < picture.n_itut_t35; ++i) {
        const auto &m = messages[i];
        if (m.country == 0xb4 && m.size > 2 && m.data[0] == 0x50 && m.data[1] == 0)
            return {m.country, m.extension, m.size - 2, m.data + 2};
    }
    return {};
}

struct Dav1dSettings {
    int n_threads, max_frame_delay, apply_grain, operating_point, all_layers;
    unsigned frame_size_limit;
    void *allocator_cookie, *alloc_picture_callback, *release_picture_callback;
    void *logger_cookie, *logger_callback;
    int strict_std_compliance, output_invisible_frames, inloop_filters, decode_frame_type;
    uint8_t reserved[16];
};
// The start of Dav1dSequenceHeader (a picture's seq_hdr), up to the matrix
// coefficients.
struct Dav1dSequenceHeaderStart {
    uint8_t profile;
    int max_width, max_height;
    int layout, pri, trc, mtrx;
};
static_assert(offsetof(Dav1dPicture, p) == 56 && offsetof(Dav1dPicture, m) == 72, "Dav1dPicture");
static_assert(offsetof(Dav1dSequenceHeaderStart, mtrx) == 24, "Dav1dSequenceHeader");
static_assert(offsetof(Dav1dSettings, logger_callback) == 56, "Dav1dSettings");
// Dav1dPixelLayout's values.
constexpr int kDav1dI400 = 0;
constexpr int kDav1dI420 = 1;
constexpr int kDav1dI422 = 2;
constexpr int kDav1dI444 = 3;
constexpr unsigned kDav1dApiMajor = 7;
// Dav1dMatrixCoefficients' identity (the pictures are RGB, G in the first plane).
constexpr int kDav1dMatrixIdentity = 0;
// Dav1dDecodeFrameType's: key frames alone.
constexpr int kDav1dDecodeKeyFrames = 3;
// DAV1D_ERR(EAGAIN): the system's EAGAIN, negated (11 on Windows and Linux,
// 35 on macOS).
constexpr int kDav1dAgain = -EAGAIN;

// dav1d's calls, as the app and software_frames.dll bind them by name.
struct Dav1dCalls {
    unsigned (*version_api)() = nullptr;
    void (*default_settings)(Dav1dSettings *) = nullptr;
    int (*open)(void **, const Dav1dSettings *) = nullptr;
    int (*send_data)(void *, Dav1dData *) = nullptr;
    int (*get_picture)(void *, Dav1dPicture *) = nullptr;
    int (*apply_grain)(void *, Dav1dPicture *, const Dav1dPicture *) = nullptr;  // optional
    void (*flush)(void *) = nullptr;
    void (*close)(void **) = nullptr;
    uint8_t *(*data_create)(Dav1dData *, size_t) = nullptr;
    void (*data_unref)(Dav1dData *) = nullptr;
    void (*picture_unref)(Dav1dPicture *) = nullptr;

    // Binds each call with `find(name)`, which gives a function's address or
    // nullptr. Returns the name of the first required call missing, or nullptr.
    template <typename Find>
    const char *bind(Find &&find) {
        const char *missing = nullptr;
        const auto one = [&](auto &target, const char *name, bool required = true) {
            const auto address = reinterpret_cast<void *>(find(name));
            target = reinterpret_cast<std::remove_reference_t<decltype(target)>>(address);
            if (required && !target && !missing) missing = name;
        };
        one(version_api, "dav1d_version_api");
        one(default_settings, "dav1d_default_settings");
        one(open, "dav1d_open");
        one(send_data, "dav1d_send_data");
        one(get_picture, "dav1d_get_picture");
        one(apply_grain, "dav1d_apply_grain", false);
        one(flush, "dav1d_flush");
        one(close, "dav1d_close");
        one(data_create, "dav1d_data_create");
        one(data_unref, "dav1d_data_unref");
        one(picture_unref, "dav1d_picture_unref");
        return missing;
    }
};

// Default dav1d settings matching FFmpeg's libdav1d (highest spatial layer only,
// automatic threads, silent logger, optional film-grain synthesis).
inline Dav1dSettings dav1d_default_settings(const Dav1dCalls &calls, bool apply_grain, bool defer_grain = false) {
    Dav1dSettings settings{};
    calls.default_settings(&settings);
    settings.all_layers = 0;
    settings.n_threads = 0;
    settings.max_frame_delay = 0;
    settings.apply_grain = apply_grain && !defer_grain ? 1 : 0;
    settings.logger_callback = nullptr;
    return settings;
}
