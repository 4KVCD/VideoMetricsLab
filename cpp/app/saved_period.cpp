#include "saved_period.h"

#include <QDateTime>

#include <algorithm>

namespace vml::app {

SavedPeriod SavedPeriod::older_than(int days, Time now) { return {std::nullopt, now - std::chrono::days(days)}; }

SavedPeriod SavedPeriod::between(const QDate& one, const QDate& other) {
    const auto midnight = [](const QDate& date) {  // the start of `date`
        return Time(std::chrono::milliseconds(date.startOfDay().toMSecsSinceEpoch()));
    };
    return {midnight(std::min(one, other)), midnight(std::max(one, other).addDays(1))};
}

}  // namespace vml::app
