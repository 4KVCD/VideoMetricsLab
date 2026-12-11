#include "vml/variant_names.h"

#include <string>
#include <string_view>

#include "vml/platform/paths.h"

namespace vml {

namespace {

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

bool named_as_variant(const std::filesystem::path& path) {
    const std::string stem = platform::path_text(path.stem());
    return stem.ends_with(scale_direction_variant_suffix(ScaleDirection::source_to_distorted)) ||
           stem.ends_with(scale_direction_variant_suffix(ScaleDirection::distorted_to_source)) ||
           stem.ends_with(film_grain_variant_suffix(true)) || stem.ends_with(film_grain_variant_suffix(false)) ||
           cvvdp_display_variant_parent(path).has_value();
}

}  // namespace vml
