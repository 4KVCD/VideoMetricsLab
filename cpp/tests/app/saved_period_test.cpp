// Which saved results Settings' delete covers.
#include <gtest/gtest.h>

#include <QDate>
#include <QDateTime>
#include <QTime>

#include "saved_period.h"

namespace vml::app {
namespace {

SavedPeriod::Time at(const QDate& day, const QTime& time) {
    return SavedPeriod::Time(std::chrono::milliseconds(QDateTime(day, time).toMSecsSinceEpoch()));
}

TEST(SavedPeriod, CoversBothDaysInFullInEitherOrder) {
    const QDate first(2026, 6, 10);
    const QDate last(2026, 6, 12);
    for (const SavedPeriod& period : {SavedPeriod::between(first, last), SavedPeriod::between(last, first)}) {
        EXPECT_FALSE(period.holds(at(first.addDays(-1), QTime(23, 59, 59))));
        EXPECT_TRUE(period.holds(at(first, QTime(0, 0))));
        EXPECT_TRUE(period.holds(at(last, QTime(23, 59, 59))));
        EXPECT_FALSE(period.holds(at(last.addDays(1), QTime(0, 0))));
    }
}

TEST(SavedPeriod, OlderThanLeavesTheLastDaysAndNoLimitCoversEverything) {
    const SavedPeriod::Time now = at(QDate(2026, 6, 12), QTime(12, 0));
    const SavedPeriod older = SavedPeriod::older_than(30, now);
    EXPECT_TRUE(older.holds(now - std::chrono::days(31)));
    EXPECT_FALSE(older.holds(now - std::chrono::days(30)));
    EXPECT_TRUE(SavedPeriod{}.holds(now));
}

}  // namespace
}  // namespace vml::app
