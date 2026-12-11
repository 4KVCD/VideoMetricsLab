// A variant's made-up path read back: what row of a video it stands for.
#pragma once

#include <filesystem>
#include <optional>

#include "vml/options.h"

namespace vml {

// What a variant's made-up path says it is of `file`, read back from a saved
// run, which names its video by that path alone: the other scale direction, the
// film grain twin, CVVDP on another display, or one of those of another.
struct VariantKind {
    std::optional<ScaleDirection> scale_direction;            // a "Test both directions" companion's
    std::optional<std::filesystem::path> film_grain_twin_of;  // as ComparisonEntry's
    std::optional<std::filesystem::path> cvvdp_display_of;
};
// Nothing where `path` is `file` itself, whatever its name ends with, or no
// path options.h's synthetic_..._variant_path functions make of it.
std::optional<VariantKind> variant_kind(const std::filesystem::path& path, const std::filesystem::path& file);

// Whether `path`'s name ends as a variant's, of whatever file.
bool named_as_variant(const std::filesystem::path& path);

}  // namespace vml
