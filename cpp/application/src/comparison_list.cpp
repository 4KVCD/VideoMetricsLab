#include "vml/comparison_list.h"

#include <algorithm>
#include <set>
#include <string_view>
#include <utility>

#include "vml/ffmpeg_run.h"
#include "vml/film_grain_scoring.h"
#include "vml/geometry.h"
#include "vml/platform/paths.h"

namespace vml {

namespace {

// A variant of `entry`: a copy under the made-up `path` that decodes the same
// file, and so has the same saved scores but for what the variant changes.
ComparisonEntry variant_of(const ComparisonEntry& entry, std::filesystem::path path) {
    ComparisonEntry variant = entry;
    variant.media_path = entry.identity_path();
    variant.path = std::move(path);
    return variant;
}

// `path` without `suffix`, where its name ends so (before the extension).
std::optional<std::filesystem::path> without_suffix(const std::filesystem::path& path, std::string_view suffix) {
    const std::string stem = platform::path_text(path.stem());
    if (!stem.ends_with(suffix)) {
        return std::nullopt;
    }
    std::filesystem::path name = platform::path_from_text(stem.substr(0, stem.size() - suffix.size()));
    name += path.extension();
    return path.parent_path() / name;
}

// What `path`'s name says beyond `file`'s. A variant of a variant is named by both, the last one made last: each
// suffix its end can be read as is taken off and what is left read the same way, until it is the file's own name.
std::optional<VariantKind> kind_beyond(const std::filesystem::path& path, const std::filesystem::path& file) {
    if (path == file) {
        return VariantKind{};
    }
    for (const ScaleDirection direction : {ScaleDirection::source_to_distorted, ScaleDirection::distorted_to_source}) {
        if (const auto of = without_suffix(path, scale_direction_variant_suffix(direction))) {
            if (std::optional<VariantKind> kind = kind_beyond(*of, file)) {
                kind->scale_direction = direction;
                return kind;
            }
        }
    }
    for (const bool with_film_grain : {true, false}) {
        if (const auto of = without_suffix(path, film_grain_variant_suffix(with_film_grain))) {
            if (std::optional<VariantKind> kind = kind_beyond(*of, file)) {
                kind->film_grain_twin_of = *of;
                return kind;
            }
        }
    }
    if (const auto of = cvvdp_display_variant_parent(path)) {
        if (std::optional<VariantKind> kind = kind_beyond(*of, file)) {
            kind->cvvdp_display_of = *of;
            return kind;
        }
    }
    return std::nullopt;
}

}  // namespace

std::optional<VariantKind> variant_kind(const std::filesystem::path& path, const std::filesystem::path& file) {
    return path == file ? std::nullopt : kind_beyond(path, file);
}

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
    // "With" and no choice are the same scores: the entry holds the one it
    // has now.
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
    other.options.extra_features.clear();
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
    // Scaled by its own algorithm, as the window's row says.
    entry.options.scale_algorithm = scaler;
    entry.options.resample_test = std::move(target);
    return test;
}

LeftOutOfList place_variants_after_entries(ComparisonList& list) {
    LeftOutOfList left_out;
    std::vector<ComparisonEntry> waiting;  // variants whose entry is not placed yet
    std::vector<ComparisonEntry> placed;
    std::set<std::filesystem::path> placed_paths;
    // Every entry a variant is of placed: a CVVDP display entry of a film
    // grain twin names both the twin and the twin's video.
    const auto ready = [&placed_paths](const ComparisonEntry& entry) {
        for (const std::optional<std::filesystem::path>* link : {&entry.film_grain_twin_of, &entry.cvvdp_display_of}) {
            if (*link && !placed_paths.contains(**link)) {
                return false;
            }
        }
        return true;
    };
    const auto place = [&](ComparisonEntry entry) {
        placed_paths.insert(entry.path);
        placed.push_back(std::move(entry));
    };
    for (ComparisonEntry& entry : list.entries) {
        if (entry.metrics.empty()) {
            left_out.without_metrics.push_back(entry.path);
            continue;
        }
        if (!ready(entry)) {
            waiting.push_back(std::move(entry));
            continue;
        }
        place(std::move(entry));
        // The variants it was waiting for, and theirs, in the list's order.
        for (auto found = std::find_if(waiting.begin(), waiting.end(), ready); found != waiting.end();
             found = std::find_if(waiting.begin(), waiting.end(), ready)) {
            ComparisonEntry variant = std::move(*found);
            waiting.erase(found);
            place(std::move(variant));
        }
    }
    for (const ComparisonEntry& entry : waiting) {
        left_out.without_original.push_back(entry.path);
    }
    list.entries = std::move(placed);
    return left_out;
}

}  // namespace vml
