// Shared option bounds, scaler list, and CLI/UI choice tables (persisted file
// formats keep their own frozen serialization tokens noted per table).
#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <string_view>

#include "vml/translatable.h"
#include "vml/video.h"

namespace vml {

// Inclusive integer range [min, max] with default `start`.
struct IntRange {
    int min;
    int max;
    int start;

    constexpr bool contains(int value) const { return value >= min && value <= max; }
};

inline constexpr IntRange subsample_range{1, 60, 1};  // every N-th frame
inline constexpr IntRange threads_range{0, 128, 0};   // libvmaf threads (0 = auto)
// Manual crop margin per edge (up to 16K height; validated against video size at run time).
inline constexpr IntRange crop_edge_range{0, 16384, 0};

// Supported FFmpeg scaling algorithms in frozen order (used for UI lists and
// legacy cache directory fallback lookups).
inline constexpr std::array<std::string_view, 4> scalers{"bicubic", "lanczos", "bilinear", "spline"};
inline constexpr std::string_view default_scaler = "bicubic";
constexpr bool is_scaler(std::string_view name) { return std::ranges::find(scalers, name) != scalers.end(); }

// Dropdown option binding an enum/value, CLI keyword, and untranslated UI label.
template <class Value>
struct Choice {
    Value value;
    std::string_view word;
    const char* label;
};

// Finds the Choice entry matching `value`, or nullptr.
template <class Value, std::size_t count>
constexpr const Choice<Value>* choice_of(const std::array<Choice<Value>, count>& choices, Value value) {
    const auto found = std::ranges::find(choices, value, &Choice<Value>::value);
    return found == choices.end() ? nullptr : &*found;
}

// CLI `--scale-to` and UI choices (saved scores use scale_direction_value instead).
inline constexpr std::array<Choice<ScaleDirection>, 2> scale_direction_choices{{
    {ScaleDirection::source_to_distorted, "test", N_("Source scaled to test")},
    {ScaleDirection::distorted_to_source, "reference", N_("Test scaled to source")},
}};
// Special CLI/UI option that adds a second row for the opposite scale direction.
inline constexpr std::string_view scale_both_word = "both";
inline constexpr const char* scale_both_label = N_("Test both (adds a row)");

// Black-bar handling modes (keywords are frozen and shared with crop_mode_text).
inline constexpr std::array<Choice<CropMode>, 4> crop_mode_choices{{
    {CropMode::automatic, "auto", N_("Auto-detect (recommended)")},
    {CropMode::source_only, "source", N_("Source only (test video already cropped)")},
    {CropMode::none, "none", N_("None (use full frame)")},
    {CropMode::manual, "manual", N_("Manual (enter the crops)")},
}};

// Film-grain scoring choices (keywords match Settings::film_grain_default).
inline constexpr std::array<Choice<bool>, 2> film_grain_choices{{
    {true, "with", N_("With film grain (what viewers see)")},
    {false, "without", N_("Without film grain (the coded pictures only)")},
}};
// CLI option to score a video both with and without film grain.
inline constexpr std::string_view film_grain_both_word = "both";

// Rounds an entered crop edge up to the next even integer for 4:2:0 alignment.
struct EvenCropEdge {
    int lines;
    bool rounded;  // true if input was odd
};
constexpr EvenCropEdge even_crop_edge(int lines) { return {lines + (lines & 1), (lines & 1) != 0}; }

// Effective GpuVendor for a comparison (`chosen` when GPU decoding is on, else none).
constexpr GpuVendor gpu_vendor_for(bool gpu_decode, GpuVendor chosen) { return gpu_decode ? chosen : GpuVendor::none; }

// Compile-time validation that every choice table has unique values and keywords.
namespace option_checks {
template <class Value, std::size_t count>
constexpr bool distinct(const std::array<Choice<Value>, count>& choices) {
    for (std::size_t i = 0; i < count; ++i) {
        for (std::size_t j = i + 1; j < count; ++j) {
            if (choices[i].value == choices[j].value || choices[i].word == choices[j].word) {
                return false;
            }
        }
    }
    return true;
}
static_assert(distinct(scale_direction_choices) && distinct(crop_mode_choices) && distinct(film_grain_choices));
static_assert(is_scaler(default_scaler));
static_assert(subsample_range.contains(subsample_range.start) && threads_range.contains(threads_range.start) &&
              crop_edge_range.contains(crop_edge_range.start));
}  // namespace option_checks

}  // namespace vml
