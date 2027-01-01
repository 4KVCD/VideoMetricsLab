#include "grain_decoding.h"
#include "vml/film_grain_scoring.h"

#include "vml/app_decoders.h"
#include "vml/film_grain_detect.h"
#include "vml/geometry.h"
#include "vml/hardware_decoding.h"
#include "vml/python_text.h"
#include "vml/score_identity.h"

namespace vml {

// The public stream flags must match the independently built decoder ABI.
static_assert(unsigned(film_grain_h274) == GRAIN_H274 && unsigned(film_grain_h274_model_1) == GRAIN_H274_MODEL_1 &&
              unsigned(film_grain_afgs1) == GRAIN_AFGS1 && unsigned(film_grain_av1) == GRAIN_AV1 &&
              unsigned(film_grain_av2) == GRAIN_AV2);

FilmGrainScoring effective_film_grain(const VideoInfo& info) {
    FilmGrainScoring result;
    if (!info.film_grain || *info.film_grain == 0) {
        return result;
    }
    result.kinds = *info.film_grain;
    result.scoring = info.with_film_grain.value_or(true) ? GrainScoring::with : GrainScoring::without;
    // Disable all grain synthesis if any present grain type cannot be synthesized
    // here (partial grain synthesis would not match viewer output).
    const std::string codec = ascii_lower(info.codec_name);
    const bool h274 = (result.kinds & (film_grain_h274 | film_grain_h274_model_1)) != 0;
    if (h274 && codec != "vvc") {
        // Only VVdeC synthesizes H.274's grain as the standard says, and it
        // decodes VVC only.
        result.why_without = "H.274 film grain is added to VVC only (by VVdeC), not to " + codec_label(codec);
    } else if ((result.kinds & film_grain_afgs1) && codec == "h264") {
        result.why_without = "AFGS1 film grain in H.264 is added by no decoder here";
    } else if ((result.kinds & film_grain_afgs1) && h274) {
        result.why_without =
            "it describes two kinds of film grain, H.274's and AFGS1, which no decoder here adds together";
    }
    if (!result.why_without.empty()) {
        result.scoring = GrainScoring::without;
    }
    return result;
}

bool film_grain_choosable(const VideoInfo& info) {
    const FilmGrainScoring grain = effective_film_grain(info);
    return grain.scoring != GrainScoring::none && grain.why_without.empty();
}

std::optional<bool> film_grain_default_choice(std::string_view setting) {
    if (setting == "with" || setting == "without") {
        return setting == "with";
    }
    return std::nullopt;
}

std::optional<bool> film_grain_choice_on_read(std::optional<bool> held, std::optional<bool> twin_other,
                                              std::string_view setting) {
    if (held) {
        return held;
    }
    return twin_other ? twin_other : film_grain_default_choice(setting);
}

bool app_managed_only(const FilmGrainScoring& grain) {
    return grain.scoring == GrainScoring::with && (grain.kinds & (film_grain_h274 | film_grain_h274_model_1)) != 0;
}

bool decoded_by_the_app(const VideoInfo& info) {
    if (info.lcevc) return true;
    return (app_decoded_codec(ascii_lower(info.codec_name)) != nullptr && !info.vvc_palette) ||
           app_managed_only(effective_film_grain(info));
}

bool only_the_app_decodes(const VideoInfo& info) {
    if (info.lcevc) return true;
    const AppDecodedCodec* codec = app_decoded_codec(ascii_lower(info.codec_name));
    return (codec != nullptr && !codec->ffmpeg_decodes) || app_managed_only(effective_film_grain(info));
}

int decoder_film_grain(const FilmGrainScoring& grain) {
    return grain.scoring == GrainScoring::with ? 1 : grain.scoring == GrainScoring::without ? 0 : -1;
}

GrainDecoding video_grain_decoding(const VideoInfo& info) {
    const FilmGrainScoring grain = effective_film_grain(info);
    GrainDecoding decoding = grain_decoding(ascii_lower(info.codec_name) == "vvc" && !info.vvc_palette,
                                              decoder_film_grain(grain));
    decoding.only_decoder_adds = app_managed_only(grain);
    return decoding;
}

std::vector<std::string> picture_grain_options(const VideoInfo& info) {
    const FilmGrainScoring grain = effective_film_grain(info);
    if (grain.scoring == GrainScoring::without || app_managed_only(grain)) {
        return {"-export_side_data", "film_grain"};
    }
    return {};
}

std::optional<std::string> film_grain_identity(const VideoInfo& info) {
    const FilmGrainScoring grain = effective_film_grain(info);
    if (grain.scoring == GrainScoring::none) {
        return std::nullopt;
    }
    if (grain.scoring == GrainScoring::without) {
        // Mark grain as omitted whenever any scoring route would otherwise synthesize it.
        const bool h274_8_bit = (grain.kinds & film_grain_h274) != 0 && bit_depth(info.pix_fmt) == 8;
        const bool afgs1_added = (grain.kinds & film_grain_afgs1) != 0 && ascii_lower(info.codec_name) != "h264";
        const bool added = h274_8_bit || afgs1_added || (grain.kinds & (film_grain_av1 | film_grain_av2)) != 0;
        return added ? std::optional(std::string(score_identity::film_grain_left_out)) : std::nullopt;
    }
    if (app_managed_only(grain)) {
        return std::string(score_identity::film_grain_h274);
    }
    if ((grain.kinds & film_grain_av2) != 0) {
        return std::string(score_identity::film_grain_av2);
    }
    if ((grain.kinds & film_grain_av1) == 0) {
        return std::string(score_identity::film_grain_afgs1);
    }
    // All routes synthesize AV1 grain identically to dav1d (macOS routes AV1
    // grain to dav1d; pre-v2.3 VideoToolbox scores are distinguished by av1_grain_dav1d).
    return std::nullopt;
}

std::optional<std::string> film_grain_route_identity(const VideoInfo& info) {
#ifndef _WIN32
    // Pre-v2.3 macOS runs sent unscanned AV1 to VideoToolbox (which omits grain),
    // so tag AV1-with-grain explicitly on non-Windows to keep them distinct.
    const FilmGrainScoring grain = effective_film_grain(info);
    if (grain.scoring == GrainScoring::with && (grain.kinds & film_grain_av1) != 0 &&
        (grain.kinds & film_grain_av2) == 0 && !app_managed_only(grain)) {
        return std::string(score_identity::film_grain_av1);
    }
#endif
    return film_grain_identity(info);
}

void take_film_grain(VideoInfo& into, const VideoInfo& from) {
    into.film_grain = from.film_grain;
    into.with_film_grain = from.with_film_grain;
}

}  // namespace vml
