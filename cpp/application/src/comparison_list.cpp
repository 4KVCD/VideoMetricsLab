#include "vml/comparison_list.h"

#include <algorithm>
#include <map>
#include <set>
#include <string_view>
#include <utility>

#include "vml/ffmpeg_run.h"
#include "vml/film_grain_scoring.h"
#include "vml/geometry.h"

namespace vml {

namespace {

// Clones `entry` under synthetic `path` while keeping the same underlying media
// file so cache identity stays tied to the real file.
ComparisonEntry variant_of(const ComparisonEntry& entry, std::filesystem::path path) {
    ComparisonEntry variant = entry;
    variant.media_path = entry.identity_path();
    variant.path = std::move(path);
    return variant;
}

}  // namespace

std::optional<ComparisonEntry> opposite_direction_entry(const ComparisonEntry& entry, const VideoInfo& info,
                                                        const VideoInfo& reference) {
    if (entry.options.resample_test || entry.cvvdp_display_of || entry.scale_direction_pinned ||
        (info.width == reference.width && info.height == reference.height)) {
        return std::nullopt;
    }
    const ScaleDirection opposite = entry.options.scale_direction == ScaleDirection::source_to_distorted
                                        ? ScaleDirection::distorted_to_source
                                        : ScaleDirection::source_to_distorted;
    ComparisonEntry companion = variant_of(entry, synthetic_scale_direction_variant_path(entry.path, opposite));
    companion.options.scale_direction = opposite;
    companion.scale_direction_pinned = true;
    return companion;
}

std::optional<ComparisonEntry> film_grain_twin_entry(ComparisonEntry& entry, const VideoInfo& info) {
    if (entry.options.resample_test || entry.cvvdp_display_of || entry.film_grain_twin_of ||
        !film_grain_choosable(info)) {
        return std::nullopt;
    }
    // Pin `entry` to its current effective grain choice so default changes
    // cannot collapse the pair into duplicate comparisons.
    const bool with = effective_film_grain(info).scoring == GrainScoring::with;
    entry.with_film_grain = with;
    ComparisonEntry twin = variant_of(entry, synthetic_film_grain_variant_path(entry.path, !with));
    twin.with_film_grain = !with;
    twin.film_grain_twin_of = entry.path;
    return twin;
}

std::optional<ComparisonEntry> cvvdp_display_entry(const ComparisonEntry& entry, const std::string& preset,
                                                   const CvvdpDisplay& display) {
    CvvdpSettings settings = entry.cvvdp;
    settings.display = display;
    if (entry.cvvdp_display_of || settings.same_as(entry.cvvdp)) {
        return std::nullopt;
    }
    ComparisonEntry other = variant_of(entry, synthetic_cvvdp_display_variant_path(entry.path, preset));
    other.cvvdp = settings;
    other.cvvdp_preset = preset;
    other.cvvdp_automatic = false;
    other.cvvdp_display_of = entry.path;
    for (const std::string_view key : switched_metrics()) {
        other.options.set_metric_enabled(key, false);
    }
    other.metrics = {"cvvdp"};
    return other;
}

bool resolution_test_possible(const VideoInfo& reference) {
    const Size size(reference.width, reference.height);
    return resample_smallest_width(size) <= resample_largest_width(size);
}

ResolutionTest resolution_test_entry(const ComparisonEntry& base, const VideoInfo& reference, int width,
                                     const std::string& scaler) {
    ResolutionTest test{base, resample_size_for_width(width, Size(reference.width, reference.height)).first};
    ResampleTarget target = resample_target_of_width(test.tested);
    target.scaler = scaler;
    ComparisonEntry& entry = test.entry;
    entry.path = synthetic_resample_distorted_path(reference.path, target);
    entry.media_path = reference.path;
    entry.options.scale_algorithm = scaler;
    entry.options.resample_test = std::move(target);
    return test;
}

LeftOutOfList place_variants_after_entries(ComparisonList& list) {
    LeftOutOfList left_out;
    auto& entries = list.entries;
    if (std::ranges::all_of(entries, [](const ComparisonEntry& entry) {
            return !entry.metrics.empty() && !entry.film_grain_twin_of && !entry.cvvdp_display_of;
        })) return left_out;

    // A display on a grain twin can depend on both the twin and its original.
    // Always take the earliest available row, including ones just unlocked.
    std::map<std::filesystem::path, std::vector<std::size_t>> dependents;
    std::vector<int> missing(entries.size());
    std::set<std::size_t> ready;
    for (std::size_t i = 0; i < entries.size(); ++i) {
        const ComparisonEntry& entry = entries[i];
        if (entry.metrics.empty()) {
            left_out.without_metrics.push_back(entry.path);
            continue;
        }
        for (const auto* link : {&entry.film_grain_twin_of, &entry.cvvdp_display_of}) {
            if (*link) {
                dependents[**link].push_back(i);
                ++missing[i];
            }
        }
        if (!missing[i]) ready.emplace_hint(ready.end(), i);
    }
    std::vector<ComparisonEntry> placed;
    placed.reserve(entries.size() - left_out.without_metrics.size());
    while (!ready.empty()) {
        auto& entry = entries[*ready.begin()];
        ready.erase(ready.begin());
        // Only the first entry at this path can satisfy its dependents.
        if (auto linked = dependents.extract(entry.path)) {
            for (const auto child : linked.mapped()) {
                if (--missing[child] == 0) ready.insert(child);
            }
        }
        placed.push_back(std::move(entry));
    }
    for (std::size_t i = 0; i < entries.size(); ++i) {
        if (missing[i]) left_out.without_original.push_back(entries[i].path);
    }
    list.entries = std::move(placed);
    return left_out;
}

}  // namespace vml
