// Shared eligibility rules for OptionsPanel's "Test both (adds a row)" and
// "Also score CVVDP on" actions. Used both when adding companion rows and when
// disabling menu/combo items with a short refusal reason (e.g. "already added").
#pragma once

#include <filesystem>
#include <functional>
#include <optional>
#include <vector>

#include "vml/comparison_list.h"
#include "vml/cvvdp.h"
#include "vml/video.h"

namespace vml::app {

// Predicate returning true if a row with the given path is already in the Videos list.
using InList = std::function<bool(const std::filesystem::path&)>;

// Outcome of checking whether a companion row can be added: either the new entry
// or a short untranslated (N_) refusal reason for app::tr.
struct RowAddition {
    std::optional<ComparisonEntry> entry;
    // Untranslated (N_) refusal text when `entry` is nullopt; translate via app::tr.
    const char* refusal = nullptr;
};

// Returns the "Test both" opposite-direction companion row for `entry` against `reference`,
// or a refusal reason if `info` is not yet probed, inapplicable, or already in `in_list`.
RowAddition opposite_direction_addition(const ComparisonEntry& entry, const std::optional<VideoInfo>& info,
                                        const VideoInfo& reference, const InList& in_list);

// Returns an extra CVVDP-display companion row for `entry` on `preset`,
// or a refusal reason if not yet probed, inapplicable, or already in `in_list`.
RowAddition cvvdp_display_addition(const ComparisonEntry& entry, bool read, const CvvdpPreset& preset,
                                   const InList& in_list);

// Summarizes refusals across a multi-row selection: returns nullptr if any row can be added
// (or `additions` is empty), the common reason if all match, or "nothing to add" if mixed.
const char* refusal_of(const std::vector<int>& rows, const std::function<RowAddition(int)>& addition_for);

}  // namespace vml::app
