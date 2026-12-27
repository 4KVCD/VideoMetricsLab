// Batch graph export (Videos tab Export > Graphs as ZIP, row context-menu
// ZIP, and Settings automatic export): renders each video's per-metric graphs,
// combined multi-video graphs, and bitrate graphs off-screen without disturbing
// active tab state. Each picture is produced lazily (BundlePicture) so the UI
// stays responsive between renders.
#pragma once

#include <QSize>
#include <QString>

#include <chrono>
#include <filesystem>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "chart.h"
#include "theme.h"
#include "vml/bitrate_store.h"
#include "vml/results.h"

namespace vml::app {

class BitratePanel;
class VideoColors;

// A scored test video entry for bundle export. `bitrate_key` overrides `path`
// when drawing a saved bitrate snapshot (saved_bitrates); `saved` maps metric
// keys to their saved timestamps for the score summary's "saved" column.
struct BundleVideo {
    std::shared_ptr<const ComparisonResult> result;
    QString label;
    std::filesystem::path path;
    std::filesystem::path bitrate_key{};
    std::map<std::string, std::chrono::system_clock::time_point> saved{};
    std::optional<std::filesystem::path> saved_folder{};  // Absent for a live row.

    const std::filesystem::path& bitrate_path() const { return bitrate_key.empty() ? path : bitrate_key; }
};

// An archive entry: filename in the archive and its raw bytes.
using BundleFile = std::pair<std::string, std::string>;

// Deferred graph render for an archive: target filename and a UI-thread
// callback that renders and returns PNG bytes (~50 ms). Captures all mutable
// window state (colors, bitrates, results) at creation time.
struct BundlePicture {
    std::string name;
    std::function<std::string()> draw;
};

// Saved bitrate overrides keyed by bitrate_path, used when a saved comparison's
// original file is missing or replaced on disk. A nullopt entry means no saved
// bitrate exists and the file is omitted rather than queried from BitratePanel.
using SavedBitrates = std::map<std::filesystem::path, std::optional<SavedBitrate>>;

// Loads saved bitrates for any comparison whose file on disk no longer matches
// the file it was scored against (missing or replaced). `own` checks whether
// the file at `file` matches what was saved in `folder`; `load` reads the saved
// bitrate. Assigns each affected video a synthetic `bitrate_key` so multiple
// saved comparisons sharing a path keep their own bitrates (issue #134).
using OwnFile = std::function<bool(const std::filesystem::path& folder, bool reference,
                                   const std::filesystem::path& file)>;
using LoadSavedBitrate = std::function<std::optional<SavedBitrate>(
    const std::filesystem::path& folder, bool reference, const std::filesystem::path& file)>;
SavedBitrates saved_bitrates(std::vector<BundleVideo>& videos,
                             const std::filesystem::path& reference, const OwnFile& own,
                             const LoadSavedBitrate& load);

// Visual settings for exported graphs: video colors, chart palette, pixel size,
// and line width.
struct BundleStyle {
    VideoColors* colors = nullptr;
    theme::ChartColours colours;
    QSize size{1600, 600};
    double line_width = chart_line_width();
};

// Generates unique archive-safe file stems for `videos`: uses each video's
// label, disambiguating collisions (after file_safe + platform comparison) with
// parent folder names and then numeric suffixes ("name (folder) 2").
std::vector<QString> bundle_names(const std::vector<BundleVideo>& videos);

// Builds deferred Metric Graphs PNGs: one per (video, metric) pair
// ("<name> - <metric>.png"), plus combined "All test videos - <metric>.png"
// graphs when `together` is true and there are multiple videos.
std::vector<BundlePicture> metric_graphs(const std::vector<BundleVideo>& videos, const BundleStyle& style,
                                         bool together);

// Collects the VideoInfo entries BitratePanel needs to read for export: the
// reference followed by each non-resample test video, using their current paths
// (not stale saved paths) and skipping entries covered by `saved`.
std::vector<VideoInfo> bitrate_files(const std::filesystem::path& reference, const std::vector<BundleVideo>& videos,
                                     const SavedBitrates& saved = {});

// Builds deferred Bitrate PNGs from `read` (and `saved` overrides): combined
// "All test videos - Bitrate.png" when multiple videos exist, plus per-video
// "<name> - Bitrate.png" pairs with the reference. Appends unreadable/missing
// filenames to `missing`.
std::vector<BundlePicture> bitrate_graphs(const BitratePanel& read, const std::filesystem::path& reference,
                                          const std::vector<BundleVideo>& videos, const BundleStyle& style,
                                          std::vector<QString>& missing, SavedBitrates saved = {});

}  // namespace vml::app
