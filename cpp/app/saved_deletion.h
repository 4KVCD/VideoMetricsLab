// Shared confirmation dialog model for deleting saved results (used by both the
// Saved Results tab and Settings > Saved Results): danger prompt summarizing count,
// size, date range, folder, and non-recalculable items, with Cancel as default/Esc.
#pragma once

#include <QString>

#include <chrono>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <vector>

#include "app_dialog.h"
#include "vml/saved_results.h"

namespace vml::app {

struct SavedDeletion {
    int comparisons = 0;
    std::uintmax_t bytes = 0;
    // Earliest and latest save timestamps across the targeted comparisons (nullopt if empty).
    std::optional<std::chrono::system_clock::time_point> first;
    std::optional<std::chrono::system_clock::time_point> last;
    int without_reference = 0;  // Comparisons whose reference video is missing (cannot be rescored)
    // True when clearing the entire folder (also deletes cached bitrates and black-bar crops).
    bool everything = false;
    std::filesystem::path folder;
};

// Summarizes what deleting `comparisons` from `folder` will remove.
SavedDeletion saved_deletion(const std::vector<SavedComparison>& comparisons, const std::filesystem::path& folder);

// Builds the danger confirmation Message (button 0 = Delete, button 1 = Cancel [default/Esc]).
Message saved_deletion_message(const SavedDeletion& deletion);

// Formats the error note when `count` saved results could not be deleted.
QString not_deleted_text(int count);

// Formats byte sizes ("512 KB", "212.4 MB") and dates in Saved Results style.
QString saved_size_text(std::uintmax_t bytes);
QString saved_date_text(std::chrono::system_clock::time_point when);

}  // namespace vml::app
