#include "row_additions.h"

#include <cstring>
#include <utility>

#include "i18n.h"

namespace vml::app {

RowAddition opposite_direction_addition(const ComparisonEntry& entry, const std::optional<VideoInfo>& info,
                                        const VideoInfo& reference, const InList& in_list) {
    if (!info) {
        return {std::nullopt, N_("not read yet")};
    }
    std::optional<ComparisonEntry> opposite = opposite_direction_entry(entry, *info, reference);
    if (!opposite) {
        // opposite_direction_entry's cases, in its order. A "Test both" row
        // is the other direction of the row it was made from.
        const char* refusal = N_("same size as the reference");
        if (entry.options.resample_test) {
            refusal = N_("a resolution test");
        } else if (entry.cvvdp_display_of) {
            refusal = N_("a CVVDP display row");
        } else if (entry.scale_direction_pinned) {
            refusal = N_("already added");
        }
        return {std::nullopt, refusal};
    }
    if (in_list(opposite->path)) {
        return {std::nullopt, N_("already added")};
    }
    return {std::move(opposite), nullptr};
}

RowAddition cvvdp_display_addition(const ComparisonEntry& entry, bool read, const CvvdpPreset& preset,
                                   const InList& in_list) {
    if (!read) {
        // Its display row would copy no video (MainWindow::add_cvvdp_display_rows).
        return {std::nullopt, N_("not read yet")};
    }
    std::optional<ComparisonEntry> display = cvvdp_display_entry(entry, preset.name, preset.settings.display);
    if (!display) {
        return {std::nullopt, entry.cvvdp_display_of ? N_("a CVVDP display row") : N_("its own display")};
    }
    if (in_list(display->path)) {
        return {std::nullopt, N_("already scored")};
    }
    return {std::move(display), nullptr};
}

const char* refusal_of(const std::vector<RowAddition>& additions) {
    const char* refusal = nullptr;
    for (const RowAddition& addition : additions) {
        if (addition.entry) {
            return nullptr;
        }
        if (refusal != nullptr && std::strcmp(refusal, addition.refusal) != 0) {
            return N_("nothing to add");
        }
        refusal = addition.refusal;
    }
    return refusal;
}

}  // namespace vml::app
