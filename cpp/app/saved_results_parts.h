#pragma once

#include <QDateTime>
#include <QLocale>
#include <QString>

#include <chrono>
#include <string>

#include "vml/metrics.h"
#include "window_helpers.h"

namespace vml::app::saved_results_parts {

inline QString time_text(std::chrono::system_clock::time_point when) {
    const auto seconds = std::chrono::duration_cast<std::chrono::seconds>(when.time_since_epoch()).count();
    return QLocale().toString(QDateTime::fromSecsSinceEpoch(seconds), QLocale::ShortFormat);
}

inline QString metric_label(const std::string& key) {
    const MetricDefinition* metric = find_metric(key);
    return metric != nullptr ? qt_text(metric->short_label) : qt_text(key);
}

}  // namespace vml::app::saved_results_parts
