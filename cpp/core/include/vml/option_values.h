// The values a comparison's options can take, written once for the command
// line and the window: the numbers' ranges, the scaling algorithms, and the
// choices of the dropdowns with the command line's word and the window's
// label for each. The command line's parser and the window's Options panel,
// Settings and dialogs read them; a file or a saved score's identity has its
// own frozen words (said at each list), which these never replace.
#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <string_view>

#include "vml/translatable.h"
#include "vml/video.h"

namespace vml {

// A whole-number option's range, both ends included, and the value it starts
// at.
struct IntRange {
    int min;
    int max;
    int start;

    constexpr bool contains(int value) const { return value >= min && value <= max; }
};

inline constexpr IntRange subsample_range{1, 60, 1};  // every N-th frame
inline constexpr IntRange threads_range{0, 128, 0};   // libvmaf's threads; 0: automatic (every core)
// Lines cut from one edge by a crop entered by hand: up to a 16K video's
// height. (A crop that does not fit the video is refused when it is used.)
inline constexpr IntRange crop_edge_range{0, 16384, 0};

// The scaling algorithms, as FFmpeg's scale filter names them (the command
// line's words and the window's names alike). The order is frozen: the
// window's lists show it, and saved scores from before a scaler was part of
// their folder's name are looked for in it.
inline constexpr std::array<std::string_view, 4> scalers{"bicubic", "lanczos", "bilinear", "spline"};
inline constexpr std::string_view default_scaler = "bicubic";
constexpr bool is_scaler(std::string_view name) { return std::ranges::find(scalers, name) != scalers.end(); }

// A dropdown's choice: its value, the command line's word for it, and the
// window's label (English, shown translated).
template <class Value>
struct Choice {
    Value value;
    std::string_view word;
    const char* label;
};

// The choice of `value` in `choices`; nothing for one not there.
template <class Value, std::size_t count>
constexpr const Choice<Value>* choice_of(const std::array<Choice<Value>, count>& choices, Value value) {
    const auto found = std::ranges::find(choices, value, &Choice<Value>::value);
    return found == choices.end() ? nullptr : &*found;
}

// Which video is scaled to the other's size when they differ (--scale-to).
// Results and saved scores name a direction by scale_direction_value
// ("source_to_distorted"), never by these words.
inline constexpr std::array<Choice<ScaleDirection>, 2> scale_direction_choices{{
    {ScaleDirection::source_to_distorted, "test", N_("Source scaled to test")},
    {ScaleDirection::distorted_to_source, "reference", N_("Test scaled to source")},
}};
// Both directions: a second row (or result) for the other one, not a
// direction of its own.
inline constexpr std::string_view scale_both_word = "both";
inline constexpr const char* scale_both_label = N_("Test both (adds a row)");

// How black bars are handled. The words are also the ones saved scores and
// results are told apart by (crop_mode_text): frozen. The command line takes
// every word but manual, which a crop typed for one of the videos makes.
inline constexpr std::array<Choice<CropMode>, 4> crop_mode_choices{{
    {CropMode::automatic, "auto", N_("Auto-detect (recommended)")},
    {CropMode::source_only, "source", N_("Source only (test video already cropped)")},
    {CropMode::none, "none", N_("None (use full frame)")},
    {CropMode::manual, "manual", N_("Manual (enter the crops)")},
}};

// Whether a video whose stream asks for film grain is scored with it (true)
// or without; the words are also Settings' film_grain_default values.
inline constexpr std::array<Choice<bool>, 2> film_grain_choices{{
    {true, "with", N_("With film grain (what viewers see)")},
    {false, "without", N_("Without film grain (the coded pictures only)")},
}};
// Both: a second result for the other choice (the command line's).
inline constexpr std::string_view film_grain_both_word = "both";

// A crop edge as one is entered, by hand, in either program: 4:2:0 video keeps
// its colour in pairs of lines, so an odd number of lines is taken up to the
// even one above it, as HandBrake takes it.
struct EvenCropEdge {
    int lines;
    bool rounded;  // the number entered was odd
};
constexpr EvenCropEdge even_crop_edge(int lines) { return {lines + (lines & 1), (lines & 1) != 0}; }

// The GPU maker a comparison records: the one chosen while it decodes on the
// GPU, none while it does not.
constexpr GpuVendor gpu_vendor_for(bool gpu_decode, GpuVendor chosen) { return gpu_decode ? chosen : GpuVendor::none; }

// Each list names each of its values once, by a word of its own.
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
