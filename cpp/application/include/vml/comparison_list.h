// What a comparison compares with its reference, one entry per comparison as
// the window lists its rows and the command line plans its test videos, and
// the rules that add a video's variants (the other scale direction, the
// other film grain choice, CVVDP on another display, a resolution test of
// the reference): once, for both programs.
#pragma once

#include <filesystem>
#include <optional>
#include <string>
#include <vector>

#include "vml/cvvdp.h"
#include "vml/device.h"
#include "vml/options.h"
#include "vml/video.h"

namespace vml {

// One comparison with the reference: a test video, or a variant of one, and
// how it is compared. What is read and found for it is the planning's.
struct ComparisonEntry {
    // What it is listed under: its file, or for a variant a made-up path
    // that names it (synthetic_scale_direction_variant_path and the others).
    std::filesystem::path path;
    // The file decoded, where `path` is made up: its saved scores are this
    // file's.
    std::optional<std::filesystem::path> media_path;
    VmafOptions options;
    std::vector<std::string> metrics;  // asked for, in the order given
    PerceptualBackends backends;       // where SSIMULACRA2 and Butteraugli run
    // The display CVVDP models and the preset that named it; with
    // `cvvdp_automatic`, the reference's (automatic_cvvdp_preset), chosen
    // once the reference is read as it is compared, only `cvvdp`'s
    // resize_to_display given.
    CvvdpSettings cvvdp;
    std::string cvvdp_preset;
    bool cvvdp_automatic = false;
    // The film grain choice it is scored with, where one is held: a film
    // grain twin's, and its video's own entry's.
    std::optional<bool> with_film_grain;
    bool scale_direction_pinned = false;                      // a "Test both directions" companion
    std::optional<std::filesystem::path> film_grain_twin_of;  // the entry it is the film grain twin of
    std::optional<std::filesystem::path> cvvdp_display_of;    // the entry it scores CVVDP on another display for

    const std::filesystem::path& identity_path() const { return media_path ? *media_path : path; }
    bool operator==(const ComparisonEntry&) const = default;
};

// A comparison: the reference and what is compared with it, in the order
// compared (a variant after the entry it is of), as a .comparison.json file
// holds it (comparison_list_file.h).
struct ComparisonList {
    std::filesystem::path reference;
    std::optional<bool> reference_film_grain;  // the choice the reference is scored with, where one is held
    // Whether the metrics were asked for by name (the command line's -m): one
    // that cannot be calculated is then a failure, else a note.
    bool metrics_named = false;
    std::vector<ComparisonEntry> entries;

    bool operator==(const ComparisonList&) const = default;
};

// "Test both directions": `entry` scaled the other way, named so; nothing for
// a resolution test, a CVVDP display entry, a companion already, or a video
// (`info`, as read) of the reference's size, which both directions compare
// alike.
std::optional<ComparisonEntry> opposite_direction_entry(const ComparisonEntry& entry, const VideoInfo& info,
                                                        const VideoInfo& reference);

// The film grain twin: `entry` is given the choice it is scored with now
// (effective_film_grain of `info`, as read), so that a later default cannot
// make the two alike, and the twin the other one. Nothing for a resolution
// test, a CVVDP display entry, a twin, or a video whose grain cannot be
// chosen (film_grain_choosable).
std::optional<ComparisonEntry> film_grain_twin_entry(ComparisonEntry& entry, const VideoInfo& info);

// CVVDP alone on `display` (named `preset`), `entry`'s other metrics left
// to it: whether the frames fill the display stays `entry`'s. Nothing for a
// CVVDP display entry or `entry`'s own display.
std::optional<ComparisonEntry> cvvdp_display_entry(const ComparisonEntry& entry, const std::string& preset,
                                                   const CvvdpDisplay& display);

// Whether `reference` can have a resolution test: a smaller width than its
// own within resample_smallest_width and resample_largest_width.
bool resolution_test_possible(const VideoInfo& reference);

// A resolution test of `reference` at `width`, made even and within the
// widths it can have (tested at `tested`), scaled by `scaler`, with `base`'s
// options and metrics.
struct ResolutionTest {
    ComparisonEntry entry;
    int tested = 0;
};
ResolutionTest resolution_test_entry(const ComparisonEntry& base, const VideoInfo& reference, int width,
                                     const std::string& scaler);

// What a variant's made-up path says it is of `file`, read back from a saved
// run, which names its video by that path alone: the other scale direction, the
// film grain twin, CVVDP on another display, or one of those of another.
struct VariantKind {
    std::optional<ScaleDirection> scale_direction;            // a "Test both directions" companion's
    std::optional<std::filesystem::path> film_grain_twin_of;  // as ComparisonEntry's
    std::optional<std::filesystem::path> cvvdp_display_of;
};
// Nothing where `path` is `file` itself, whatever its name ends with, or no
// path the functions above make of it.
std::optional<VariantKind> variant_kind(const std::filesystem::path& path, const std::filesystem::path& file);

// What place_variants_after_entries and prepare_list_for_saving
// (comparison_list_file.h) left out of a list, by each entry's path.
struct LeftOutOfList {
    std::vector<std::filesystem::path> without_metrics;   // nothing to compare
    std::vector<std::filesystem::path> without_original;  // a variant whose entry is not in the list
    std::vector<std::filesystem::path> read_otherwise;    // read back from the file as another comparison
};

// `list`, as the window shows it, made a list its file can hold
// (comparison_list_json): an entry with no metrics left out, a variant
// moved to just after the entry it is of where a sort put it before, and
// left out where that entry is not in the list (removed, or not imported
// with it).
LeftOutOfList place_variants_after_entries(ComparisonList& list);

}  // namespace vml
