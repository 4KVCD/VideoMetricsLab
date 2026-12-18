// Parses synthetic variant paths back into the row variant they represent.
#pragma once

#include <filesystem>
#include <optional>

#include "vml/options.h"

namespace vml {

// Decoded variant attributes for a synthetic companion path derived from `file`
// (scale-direction companion, film-grain twin, or extra CVVDP display).
struct VariantKind {
    std::optional<ScaleDirection> scale_direction;            // "Test both directions" companion
    std::optional<std::filesystem::path> film_grain_twin_of;  // mirrors ComparisonEntry
    std::optional<std::filesystem::path> cvvdp_display_of;
};
// Decodes `path` relative to base `file`, returning nullopt if `path == file`
// or does not match any synthetic variant suffix from options.h.
std::optional<VariantKind> variant_kind(const std::filesystem::path& path, const std::filesystem::path& file);

// True if `path` ends with a synthetic variant suffix.
bool named_as_variant(const std::filesystem::path& path);

}  // namespace vml
