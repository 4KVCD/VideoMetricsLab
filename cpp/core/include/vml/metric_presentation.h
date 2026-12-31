// UI presentation metadata for metrics: visibility sections, score guides/tooltips,
// and harmonic-mean display eligibility. Kept separate from vml/metrics.h so UI-only
// text and section edits do not rebuild scoring/pipeline translation units.
#pragma once

#include <string>
#include <string_view>
#include <vector>

namespace vml {

// UI section in Add/remove metrics and Settings > Metrics.
enum class MetricSection { general_purpose, specialized };

// Untranslated (N_()) UI description and score-range tooltip text for a metric
// (planes inherit their parent's guide; `ranges_source` is metadata for tests).
struct MetricGuide {
    std::string_view brief;
    std::string_view measures;
    std::string_view ranges;
    std::string_view ranges_source = {};
};

// Returns a metric's UI section (planes inherit their parent metric's section).
// Throws std::out_of_range if `key` is unknown.
MetricSection section_of(std::string_view key);

// Returns non-plane metric keys belonging to `section` in registry order.
std::vector<std::string_view> metrics_in(MetricSection section);

// Returns specialized metrics hidden by default in new Settings profiles.
std::vector<std::string> metrics_hidden_at_first();

// Returns untranslated UI description and score-range tooltip text for `key`.
// Planes inherit their parent metric's guide. Throws std::out_of_range if unknown.
MetricGuide metric_guide(std::string_view key);

// True for VMAF-family metrics where Netflix's harmonic-mean pooling is shown in
// Metric Graphs statistics and exports (planes inherit from their parent).
// Throws std::out_of_range if `key` is unknown.
bool has_harmonic_mean(std::string_view key);

}  // namespace vml
