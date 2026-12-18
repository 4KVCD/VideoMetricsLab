// Shared UI metric display order (Videos table, Metric Graphs, Worst Frames,
// Video Compare, BD-rate, Saved Results, notifications, and Settings). Defaults
// to registry order until columns are dragged in the Videos table. Exported
// files always keep registry order for CLI/script compatibility.
#pragma once

#include <QObject>

#include <string>
#include <vector>

#include "vml/metrics.h"

namespace vml::app {

// All metrics in the current display order (each plane after its parent). UI thread only.
const std::vector<const MetricDefinition*>& shown_metrics();

// Sort `keys` into display order; unknown keys stay at the end in original order.
std::vector<std::string> in_order_shown(std::vector<std::string> keys);

// Update the custom display order (non-plane keys; empty = registry order) and
// emit metric_order_signal().changed() if the order changed.
void set_metric_order(const std::vector<std::string>& order);

// Broadcasts display-order changes to all metric lists in the UI.
class MetricOrderSignal : public QObject {
    Q_OBJECT

signals:
    void changed();
};
MetricOrderSignal& metric_order_signal();

}  // namespace vml::app
