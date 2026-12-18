// Shortens test video display names for tables and dropdowns (Settings > Window >
// Video names) so encodes sharing a long prefix/suffix remain distinguishable
// (e.g. "…CRF 20", "…CRF 22"). Tooltips, exports, and filenames keep full names.
#pragma once

#include <QString>

#include <vector>

namespace vml {
struct Settings;
}

namespace vml::app {

struct VideoNameRule {
    enum class Kind {
        // Strips common prefix and suffix across the set at word boundaries,
        // keeping one preceding word for context ("…CRF 20"). Leaves single
        // names or identical sets unchanged.
        differs,
        // Keeps the first `start` and last `end` characters joined by "…"
        // (unchanged if already short enough).
        ends,
        full,
    };
    Kind kind = Kind::differs;
    int start = 10;
    int end = 16;
};

// Builds a VideoNameRule from Settings (unknown kind defaults to `differs`;
// lengths clamped to [0, 200]; `ends` with both 0 falls back to `full`).
VideoNameRule video_name_rule(const Settings& settings);

// Returns shortened display names in the same order as `names`.
std::vector<QString> shown_video_names(const std::vector<QString>& names, const VideoNameRule& rule);

}  // namespace vml::app
