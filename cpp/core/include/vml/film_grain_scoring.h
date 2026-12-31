// Film-grain scoring rules: resolves whether a video is scored with or without
// synthesized film grain across decoders, routing, saved-score identities, and UI.
#pragma once

#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

struct GrainDecoding;
#include "vml/video.h"

namespace vml {

enum class GrainScoring {
    none,     // no film grain signaled, or stream not inspected
    with,     // synthesize film grain according to `kinds`
    without,  // score coded pictures without film grain
};

struct FilmGrainScoring {
    GrainScoring scoring = GrainScoring::none;
    unsigned kinds = 0;  // FilmGrainKind bitmask (film_grain_detect.h)
    // Reason when grain is forced off regardless of user choice (e.g., H.274
    // outside VVC or AFGS1 in H.264, which no decoder here synthesizes).
    std::string why_without;
};

// Resolves how `info` is scored (defaults to GrainScoring::with when grain is
// present and supported, unless the user chose without).
FilmGrainScoring effective_film_grain(const VideoInfo& info);

// Display names for the FilmGrainKind flags set in `kinds`.
std::vector<std::string> film_grain_names(unsigned kinds);

// Returns true if the user can toggle film grain on/off for `info`.
bool film_grain_choosable(const VideoInfo& info);

// Parses Settings::film_grain_default into true (with), false (without),
// or std::nullopt (prompt/unset).
std::optional<bool> film_grain_default_choice(std::string_view setting);

// Resolves a video's initial film-grain choice on load: saved `held` choice,
// else its twin's choice (`twin_other`), else Settings default (`setting`).
std::optional<bool> film_grain_choice_on_read(std::optional<bool> held, std::optional<bool> twin_other,
                                              std::string_view setting);

// Returns true if `grain` requires the app's own decoder to synthesize H.274
// grain accurately (VVdeC supports all bit depths; FFmpeg only does 8-bit
// rounded down, and GPU decoders do not synthesize H.274 grain).
bool app_managed_only(const FilmGrainScoring& grain);

// Returns true if the app's own decoder should decode `info` whenever a route
// accepts it (codecs in app_decoders.h except VVC palette mode, or grain
// satisfying app_managed_only()).
bool decoded_by_the_app(const VideoInfo& info);

// Returns true if FFmpeg cannot substitute for the app's decoder (grain
// requiring app_managed_only(), or a codec FFmpeg lacks). Routes that cannot
// accept app-decoded frames throw FilmGrainRefusal.
bool only_the_app_decodes(const VideoInfo& info);

// Converts `grain` to the native decoder parameter (1 = apply, 0 = omit, -1 = default).
int decoder_film_grain(const FilmGrainScoring& grain);

// Returns the GrainDecoding policy for `info` (VVC palette mode uses FFmpeg).
GrainDecoding video_grain_decoding(const VideoInfo& info);

// Returns FFmpeg input options for preview/playback commands (`-export_side_data
// film_grain` when grain should be omitted or when app_managed_only() applies).
std::vector<std::string> picture_grain_options(const VideoInfo& info);

// Returns the film-grain identity token stored in saved scores, or std::nullopt
// when legacy pre-toggle scores already matched the same behavior.
std::optional<std::string> film_grain_identity(const VideoInfo& info);

// Like film_grain_identity(), but outside Windows distinguishes AV1-with-grain
// from unknown grain (pre-v2.3 macOS runs could decode AV1 without grain).
std::optional<std::string> film_grain_route_identity(const VideoInfo& info);

// Copies probed and chosen film-grain fields from `from` into `into` (used
// when loading legacy results saved before film-grain metadata existed).
void take_film_grain(VideoInfo& into, const VideoInfo& from);

// Thrown when a video cannot be scored with its requested film grain on a
// route (non-fallback error, propagated like Cancelled). `decode_failed` is
// true if the app's decoder started and failed mid-stream rather than declining.
class FilmGrainRefusal : public std::runtime_error {
public:
    explicit FilmGrainRefusal(const std::string& message, bool decode_failed = false)
        : std::runtime_error(message), decode_failed_(decode_failed) {}
    bool decode_failed() const { return decode_failed_; }

private:
    bool decode_failed_;
};

}  // namespace vml
