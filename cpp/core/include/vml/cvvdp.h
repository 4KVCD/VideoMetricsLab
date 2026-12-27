// ColorVideoVDP (CVVDP) display models, presets, and Vship serialization.
//
// CVVDP predicts perceived difference for a specific display, viewing distance,
// and ambient light, so scores depend on the display model. Displays are
// identified by their physical parameters rather than preset names so renaming
// a preset does not invalidate saved scores. Built-in presets match official
// pycvvdp v0.5.7 display_models.json (using official defaults where omitted:
// contrast 1000:1, reflectivity 0.005, exposure 1).
#pragma once

#include <nlohmann/json.hpp>

#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "vml/video.h"

namespace vml {

// Physical display model for CVVDP. Width/height are stored as doubles to
// preserve hand-edited JSON values and rounded to integers at point of use.
struct CvvdpDisplay {
    double width = 3840;
    double height = 2160;
    double diagonal_inches = 30.0;
    double viewing_distance_m = 0.7472;
    double peak_luminance = 200.0;  // cd/m^2 (nits)
    double contrast = 1000.0;       // peak:black ratio (1000 = 1000:1)
    double ambient_lux = 250.0;     // ambient light falling on the screen
    double reflectivity = 0.005;    // fraction of ambient light reflected
    double exposure = 1.0;
    bool hdr = false;

    bool operator==(const CvvdpDisplay&) const = default;

    // Throws std::invalid_argument if any parameter is out of CVVDP's valid range.
    void validate() const;

    // Same rounded values in score matching, cache records and the scorer itself.
    CvvdpDisplay canonical() const;
    nlohmann::ordered_json identity() const;

    // Viewing distance expressed as a multiple of screen height.
    double distance_in_heights() const;

    // One-line summary for tooltips and logs, e.g.:
    // '30" 3840x2160 SDR, 200 nits, 250 lux, 0.75 m (2.0 x screen height)'.
    std::string describe() const;
};

// Complete CVVDP configuration affecting a score (beyond the video pair).
struct CvvdpSettings {
    CvvdpDisplay display;
    // Scale frames up to fill the display preserving aspect ratio (Vship's
    // resizeToDisplay). False matches the official default (1:1 pixel mapping).
    bool resize_to_display = false;

    // Serialized request parameters (display identity + resize_to_display).
    nlohmann::ordered_json parameters() const;

    // Deserializes request parameters using canonical rounded identity values
    // so scoring matches saved-score identity exactly. Throws
    // std::invalid_argument on invalid display parameters or nlohmann errors on
    // malformed JSON.
    static CvvdpSettings from_parameters(const nlohmann::json& parameters);

    // Validate after rounding. A valid editing value can round outside the scoring range.
    CvvdpSettings for_scoring() const;
    bool same_as(const CvvdpSettings& other) const {
        return resize_to_display == other.resize_to_display &&
               (display == other.display || display.canonical() == other.display.canonical());
    }
    // Exact field-by-field equality (use same_as() for score equivalence).
    bool operator==(const CvvdpSettings&) const = default;
};

// Informational scores for displays other than the one requested.
using OtherCvvdpScores = std::vector<std::pair<CvvdpSettings, double>>;

// Serializes settings without rounding (used in user presets and comparison
// lists so round-tripping preserves exact entered values).
nlohmann::ordered_json cvvdp_settings_json(const CvvdpSettings& settings);
// Deserializes settings written by cvvdp_settings_json(), applying defaults for
// omitted fields. Throws std::invalid_argument if invalid or malformed.
CvvdpSettings cvvdp_settings_from(const nlohmann::json& data);

// Formats a display as inline Vship 5.1 display_models.json under
// vship_model_key, specifying every field explicitly to avoid Vship defaults.
inline constexpr const char* vship_model_key = "videometricslab_display";
std::string vship_display_json(const CvvdpDisplay& display);

// Named display preset. Only the display is part of the preset;
// resize_to_display is configured per video.
struct CvvdpPreset {
    std::string name;
    CvvdpSettings settings;
    bool builtin = false;
    // Official model tooltip text for built-in presets (translated in UI); empty for user presets.
    std::string description;
};

// Built-in display presets; the first entry is the official default (standard_4k).
const std::vector<CvvdpPreset>& builtin_cvvdp_presets();

// Built-in SDR and HDR presets selected by Automatic mode.
inline constexpr std::string_view sdr_cvvdp_preset = "30-inch 4K monitor, office";
inline constexpr std::string_view hdr_cvvdp_preset = "30-inch 4K HDR monitor, dim room";

// Picks the Automatic preset for `reference`: HDR (standard_hdr_pq, also used
// for HLG) if `reference` resolves as HDR via colour_of(), else SDR (standard_4k).
const CvvdpPreset& automatic_cvvdp_preset(const VideoInfo* reference);

// Returns built-in presets followed by valid user presets parsed from
// Settings::cvvdp_presets JSON (invalid entries are skipped).
std::vector<CvvdpPreset> cvvdp_presets(const std::string& user_presets_json);

// Finds a built-in or user preset by name, or std::nullopt.
std::optional<CvvdpPreset> cvvdp_preset_named(const std::string& name, const std::string& user_presets_json);

// Adds or replaces user preset `name` (trimmed) in `user_presets_json`.
// Throws std::invalid_argument if `name` is empty, collides with a built-in
// preset, or `display` is invalid.
std::string with_user_preset(const std::string& user_presets_json, const std::string& name,
                             const CvvdpDisplay& display);

// Removes user preset `name` from `user_presets_json`.
std::string without_user_preset(const std::string& user_presets_json, const std::string& name);

// Finds a preset matching `settings.display`, preferring `preferred` if it still
// matches, otherwise the last matching preset (so user presets cloned from a
// built-in keep the user's name).
std::optional<CvvdpPreset> matching_cvvdp_preset(const CvvdpSettings& settings, const std::vector<CvvdpPreset>& candidates,
                                                 const std::string& preferred = "");
std::optional<CvvdpPreset> matching_cvvdp_preset(const CvvdpSettings& settings, const std::string& user_presets_json,
                                                 const std::string& preferred = "");

// Returns the working resolution Vship uses for CVVDP on frames of `size`:
// `size` itself, or max(size, fitted_to_display) when resize_to_display is set.
// Taking the max is conservative for Intel GPU hang checks (vship.h size_refusal).
std::pair<int, int> cvvdp_computed_size(std::pair<int, int> size, const CvvdpSettings& settings);

// Score for a single 1-second CVVDP window.
struct CvvdpWindow {
    long long first = 0;
    long long frames = 0;
    double jod = 0.0;
};

// Pools per-second CVVDP window JODs into a single whole-video JOD by inverting
// Vship's per-window RMS quality pooling (and single-frame IMAGE_INT scaling)
// and re-pooling across all frames.
double pool_cvvdp_windows(const std::vector<CvvdpWindow>& windows);

}  // namespace vml
