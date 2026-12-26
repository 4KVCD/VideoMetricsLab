// Settings' "delete saved results": which of them a choice covers, by when they were saved.
#pragma once

#include <QDate>

#include <chrono>
#include <optional>

namespace vml::app {

struct SavedPeriod {
    using Time = std::chrono::system_clock::time_point;
    std::optional<Time> from;    // the first moment covered; nothing: from the first result on
    std::optional<Time> before;  // the first moment after it; nothing: to the last result

    bool holds(Time saved) const { return (!from || saved >= *from) && (!before || saved < *before); }

    // Saved more than `days` before `now`.
    static SavedPeriod older_than(int days, Time now);
    // Both days in full, in local time, whichever comes first.
    static SavedPeriod between(const QDate& one, const QDate& other);
};

}  // namespace vml::app
