// What the Options panel's "Test both (adds a row)" and "Also score CVVDP
// on" would add for a row, and, where they would add nothing, why, in a few
// words ("already added"): one rule for the rows the window adds and for
// the entries its lists show disabled with that reason beside them (#239,
// "a choice that would add nothing says so in the list").
#pragma once

#include <filesystem>
#include <functional>
#include <optional>
#include <vector>

#include "vml/comparison_list.h"
#include "vml/cvvdp.h"
#include "vml/video.h"

namespace vml::app {

// Whether a row of this path is in the Videos list already.
using InList = std::function<bool(const std::filesystem::path&)>;

// The row one entry would add, or why it adds none.
struct RowAddition {
    std::optional<ComparisonEntry> entry;
    // With no entry, the reason, untranslated (N_): app::tr gives its words.
    const char* refusal = nullptr;
};

// "Test both" for a row of `entry` whose video is `info` (none: not read
// yet), compared with `reference`: opposite_direction_entry's row, unless a
// row of its path is in the list.
RowAddition opposite_direction_addition(const ComparisonEntry& entry, const std::optional<VideoInfo>& info,
                                        const VideoInfo& reference, const InList& in_list);

// "Also score CVVDP on" `preset` for a row of `entry` (`read`: its video is
// read): cvvdp_display_entry's row, unless a row of its path is in the list.
RowAddition cvvdp_display_addition(const ComparisonEntry& entry, bool read, const CvvdpPreset& preset,
                                   const InList& in_list);

// Why an entry offered for several rows (`additions`, one each) adds none:
// their one reason, or "nothing to add" for different ones (untranslated).
// None when it adds a row for any of them, or there are no rows.
const char* refusal_of(const std::vector<RowAddition>& additions);

}  // namespace vml::app
