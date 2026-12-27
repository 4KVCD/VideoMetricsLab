#include "metric_order.h"

#include <algorithm>
#include <functional>
#include <iterator>
#include <map>
#include <string_view>
#include <utility>

#include "row_cells.h"

namespace vml::app {
namespace {

constexpr MetricColumn physical_columns[]{
#define VML_VIDEO_METRIC(key) {col_##key, #key},
#include "video_metric_columns.inc"
#undef VML_VIDEO_METRIC
};
static_assert(std::size(physical_columns) == metric_count);

// Rebuild together when the user reorders columns, before notifying any views.
struct DisplayOrder {
    std::vector<const MetricDefinition*> metrics;
    std::vector<MetricColumn> columns;
    std::map<std::string_view, std::size_t> ranks;

    explicit DisplayOrder(std::vector<const MetricDefinition*> shown)
        : metrics(std::move(shown)), columns(metrics.size()) {
        for (std::size_t i = 0; i < metrics.size(); ++i) ranks.emplace(metrics[i]->key, i);
        for (const MetricColumn& column : physical_columns) columns[ranks.at(column.key)] = column;
    }
};

DisplayOrder& display_order() {
    static DisplayOrder order(ordered_metrics({}));
    return order;
}

}  // namespace

const std::vector<const MetricDefinition*>& shown_metrics() { return display_order().metrics; }
const std::vector<MetricColumn>& metric_columns() { return display_order().columns; }

const MetricColumn* metric_column_of(int column) {
    if (column < col_psnr || column >= col_remove) return nullptr;
    return &physical_columns[column - col_psnr];
}

std::vector<std::string> in_order_shown(std::vector<std::string> keys) {
    const auto& ranks = display_order().ranks;
    const auto place = [&ranks](std::string_view key) {
        const auto found = ranks.find(key);
        return found == ranks.end() ? ranks.size() : found->second;
    };
    std::ranges::stable_sort(keys, std::less{}, place);
    return keys;
}

void set_metric_order(const std::vector<std::string>& order) {
    auto shown = ordered_metrics(order);
    if (shown == shown_metrics()) return;
    display_order() = DisplayOrder(std::move(shown));
    emit metric_order_signal().changed();
}

MetricOrderSignal& metric_order_signal() {
    static MetricOrderSignal signal;
    return signal;
}

}  // namespace vml::app
