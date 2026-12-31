// Shared inline helpers across bitrate_panel*.cpp translation units.
#pragma once

#include <QColor>
#include <QString>

#include <array>
#include <filesystem>
#include <optional>
#include <span>

#include "bitrate_panel.h"
#include "i18n.h"
#include "resolved_paths.h"
#include "vml/platform/system.h"
#include "window_helpers.h"

namespace vml::app::bitrate_parts {

enum Column {
    col_use,
    col_file,
    col_media,
    col_duration,
    col_frames,
    col_average,
    col_minimum,
    col_maximum,
    col_status,
};

inline constexpr const char* hover_hint =
    N_("Hover over the plot to inspect values. Scroll to zoom, drag to pan, Shift+drag to select frames, "
       "and double-click to reset.");

// Display name for an entry in the table, graph, and legends.
inline QString entry_name(const BitrateEntry& entry) {
    return entry.label.isEmpty() ? name_of(entry.path) : entry.label;
}

inline std::optional<BitrateSummary> shown_summary(const BitrateEntry& entry, bool selected) {
    // The frame range's figures while one is chosen (none for a video with
    // none of its frames), else the whole video's.
    return !entry.data ? std::nullopt
           : selected  ? entry.range_summary
                       : std::optional<BitrateSummary>(entry.data->summary);
}

// Marker colours indexed by FrameType (for ChartSeries::mark_colors).
inline std::span<const QColor> frame_type_colors() {
    static const std::array<QColor, 4> colors{QColor(), QColor(0xE0, 0xA0, 0x00), QColor(0x3B, 0x82, 0xF6),
                                              QColor(0x22, 0xA3, 0x5A)};
    return colors;
}

// Case-folded canonical path key for deduplicating entries.
inline QString path_key(const std::filesystem::path& path) {
    // Cached per path (resolved_paths.h) because this is queried frequently on the GUI thread.
    return qt_text(platform::path_text(resolved_path(path))).toCaseFolded();
}

// Formats bitrate in kb/s, switching to Mb/s at 1000 kb/s.
inline QString rate_text(double kbps) {
    if (kbps >= 10'000) {
        return app::tr("{rate:.2f} Mb/s", {{"rate", kbps / 1000}});
    }
    if (kbps >= 1000) {
        return app::tr("{rate:.3f} Mb/s", {{"rate", kbps / 1000}});
    }
    return app::tr("{rate:.0f} kb/s", {{"rate", kbps}});
}

inline QString status_text(const BitrateEntry& entry) {
    switch (entry.state) {
        case BitrateState::ready: return app::tr("Ready to analyze");
        case BitrateState::queued: return app::tr("Queued");
        case BitrateState::reading: return app::tr("Reading video packets\xE2\x80\xA6");
        case BitrateState::packets_read:
            return app::ntr("{count:,} packet", "{count:,} packets", entry.packets_read);
        case BitrateState::complete: return app::tr("Complete");
        case BitrateState::failed: return app::tr("Failed");
        case BitrateState::stopped: return app::tr("Stopped");
    }
    return {};
}

// The status line of a tab with no files: as it opens, and once emptied.
inline QString empty_status() {
    return app::tr("Frame view shows encoded video-frame size; second and GOP views show video-only bitrate.");
}

}  // namespace vml::app::bitrate_parts
