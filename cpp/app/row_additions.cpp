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
        // Mirror opposite_direction_entry()'s rejection cases in priority order.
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
        // Companion row needs probed VideoInfo (see MainWindow::add_companion_row).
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

const char* refusal_of(const std::vector<int>& rows, const std::function<RowAddition(int)>& addition_for) {
    const char* reason = nullptr;
    for (int row : rows) {
        const RowAddition addition = addition_for(row);
        if (addition.entry) return nullptr;
        // Different reasons are provisional. A later row may still enable the action.
        reason = reason && std::strcmp(reason, addition.refusal) != 0 ? N_("nothing to add") : addition.refusal;
    }
    return reason;
}

}  // namespace vml::app
