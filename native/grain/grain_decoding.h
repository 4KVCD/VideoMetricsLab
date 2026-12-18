// Shared film-grain decoding policy used by both the scoring decoder (`native/software_frames.cpp`)
// and Video Compare (`native_decoder.cpp`, `native_dav1d.cpp`) so displayed frames match scored frames.
// Plain C++ with no FFmpeg or dav1d headers.
#pragma once

// Bitmask of stream film-grain types, matching `FilmGrainKind` in `film_grain_detect.h`.
enum GrainKind { GRAIN_H274 = 1, GRAIN_H274_MODEL_1 = 2, GRAIN_AFGS1 = 4, GRAIN_AV1 = 8, GRAIN_AV2 = 16 };

struct GrainDecoding {
    // Explicit FFmpeg decoder name to open, or nullptr to use the stream's default decoder.
    const char* decoder = nullptr;
    // Tell FFmpeg decoders to export grain parameters as side data instead of applying grain (`AV_CODEC_EXPORT_DATA_FILM_GRAIN`).
    bool export_grain = false;
    // Whether dav1d applies AV1 grain (`apply_grain`) and splot applies AV2 grain (`skip_film_grain`).
    bool apply_grain = true;
    // True when only `decoder` can synthesize this grain (e.g. H.274 via VVdeC), so an FFmpeg build
    // without it should omit grain rather than synthesize differently. Set by `video_grain_decoding`.
    bool only_decoder_adds = false;
};

// Returns the decoding policy for a stream (`vvc` = VVC codec; `film_grain`: 1 = apply, 0 = omit, -1 = decoder default).
inline GrainDecoding grain_decoding(bool vvc, int film_grain) {
    GrainDecoding decoding;
    if (vvc) {
        // Always use VVdeC for VVC: it handles both H.274 models at all bit depths, whereas FFmpeg's
        // built-in vvc decoder only supports 8-bit model 0 (rounded down) and errors on 10-bit model 1.
        decoding.decoder = "libvvdec";
    }
    decoding.export_grain = film_grain == 0;
    decoding.apply_grain = film_grain != 0;
    return decoding;
}

// Returns VVdeC's default parse-ahead delay for `threads` (`min((threads * 24) >> 4, 48)`).
// VVdeC buffers this many pictures before emitting the first, and each seek restarts a new instance.
inline unsigned vvdec_default_parse_delay(unsigned threads) {
    const unsigned delay = (threads * 24) >> 4;
    return delay < 48 ? delay : 48;
}

// Parse delay for Video Compare (`libvvdec` `parse_delay`): half the default (min 2).
// Keeps full decode speed (142-143 vs 143-145 fps at 32T, 84 fps at 16T on 4K60 149 Mbit/s,
// whereas delay 2 dropped to 36-37 fps) while cutting 4K 10-bit seek latency by 0.23-0.33 s
// and RAM from 2,697 MB to 1,750 MB. Delay 0 would serialize on every suffix SEI.
inline unsigned video_compare_parse_delay(unsigned threads) {
    const unsigned half = vvdec_default_parse_delay(threads) / 2;
    return half > 2 ? half : 2;
}

// Parse delay for scoring (`software_frames.cpp`): `clamp(threads, 2, 48)`.
// Matches default throughput (145 fps at 32T, 84 fps at 16T) while reducing memory by ~20-25%
// (1,977 vs 2,630 MB at 32T; 1,310 vs 1,638 MB at 16T). `threads` comes from `hardware_concurrency`.
inline unsigned scoring_parse_delay(unsigned threads) {
    const unsigned delay = threads > 2 ? threads : 2;
    return delay < 48 ? delay : 48;
}
