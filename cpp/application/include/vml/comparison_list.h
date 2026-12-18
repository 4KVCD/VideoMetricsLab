// Shared comparison list model for the GUI and CLI: defines each entry compared
// against the reference and the rules for generating variants (opposite scaling
// direction, film grain twin, extra CVVDP display, and resolution tests).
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

// A single test video (or derived variant) compared against the reference.
struct ComparisonEntry {
    // Display/identity key: the actual file path, or a synthetic path for a
    // variant (e.g., synthetic_scale_direction_variant_path).
    std::filesystem::path path;
    // Underlying media file when `path` is synthetic; used for cache identity.
    std::optional<std::filesystem::path> media_path;
    VmafOptions options;
    std::vector<std::string> metrics;  // Requested metric keys, in order.
    PerceptualBackends backends;       // Selected backends for SSIMULACRA2 and Butteraugli.
    // CVVDP display settings and preset name. When `cvvdp_automatic` is true,
    // the display preset is chosen from the reference once probed (only
    // `cvvdp.resize_to_display` is taken from `cvvdp`).
    CvvdpSettings cvvdp;
    std::string cvvdp_preset;
    bool cvvdp_automatic = false;
    // Pinned film grain choice when explicitly fixed (e.g., for film grain twins).
    std::optional<bool> with_film_grain;
    bool scale_direction_pinned = false;                      // Companion entry for "Test both directions".
    std::optional<std::filesystem::path> film_grain_twin_of;  // Primary entry this film grain twin mirrors.
    std::optional<std::filesystem::path> cvvdp_display_of;    // Primary entry this extra CVVDP display belongs to.

    const std::filesystem::path& identity_path() const { return media_path ? *media_path : path; }
    bool operator==(const ComparisonEntry&) const = default;
};

// Reference video and ordered list of comparisons (variants immediately follow
// their primary entry). Serialized as `.comparison.json` (comparison_list_file.h).
struct ComparisonList {
    std::filesystem::path reference;
    std::optional<bool> reference_film_grain;  // Pinned film grain choice for the reference, if set.
    // True when metrics were explicitly named (e.g., CLI `-m`): unsupported
    // metrics become failures instead of informational notes.
    bool metrics_named = false;
    std::vector<ComparisonEntry> entries;

    bool operator==(const ComparisonList&) const = default;
};

// Creates a "Test both directions" companion scaling the opposite way. Returns
// std::nullopt for resolution tests, extra CVVDP display entries, existing
// companions, or videos that already match the reference dimensions.
std::optional<ComparisonEntry> opposite_direction_entry(const ComparisonEntry& entry, const VideoInfo& info,
                                                        const VideoInfo& reference);

// Creates a film grain twin with the opposite grain setting and pins `entry` to
// its effective grain choice (`effective_film_grain`) so default changes cannot
// make them identical. Returns std::nullopt for resolution tests, extra CVVDP
// display entries, existing twins, or videos without selectable grain.
std::optional<ComparisonEntry> film_grain_twin_entry(ComparisonEntry& entry, const VideoInfo& info);

// Creates a CVVDP-only entry targeting `display` (`preset`), preserving
// `entry`'s `resize_to_display` flag. Returns std::nullopt if `entry` is
// already a CVVDP display variant or already targets `display`.
std::optional<ComparisonEntry> cvvdp_display_entry(const ComparisonEntry& entry, const std::string& preset,
                                                   const CvvdpDisplay& display);

// Returns true if `reference` is wide enough to run a resolution test within
// [resample_smallest_width, resample_largest_width].
bool resolution_test_possible(const VideoInfo& reference);

// Resolution test comparing `reference` against itself downscaled to `tested`
// (clamped to valid even bounds) and upscaled back using `scaler`.
struct ResolutionTest {
    ComparisonEntry entry;
    int tested = 0;
};
ResolutionTest resolution_test_entry(const ComparisonEntry& base, const VideoInfo& reference, int width,
                                     const std::string& scaler);

// Entries excluded by place_variants_after_entries or prepare_list_for_saving.
struct LeftOutOfList {
    std::vector<std::filesystem::path> without_metrics;   // Entries with no metrics selected.
    std::vector<std::filesystem::path> without_original;  // Orphaned variants whose primary entry is missing.
    std::vector<std::filesystem::path> read_otherwise;    // Entries that do not round-trip identically.
};

// Normalizes `list` for serialization: drops entries with no metrics, moves
// variants immediately after their primary entry, and drops orphaned variants.
LeftOutOfList place_variants_after_entries(ComparisonList& list);

}  // namespace vml
