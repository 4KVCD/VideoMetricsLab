// Shared numeric-sorting QTableWidgetItem helpers across worst_frames_*.cpp TUs.
#pragma once

#include <QHeaderView>
#include <QString>
#include <QTableWidget>
#include <QTableWidgetItem>
#include <QVariant>

#include <cmath>
#include <optional>

namespace vml::app::worst_frames_parts {

// Numeric sort key role so frame/time/score columns sort numerically rather
// than lexicographically, with missing scores (NaN) always sorting last.
inline constexpr int sort_role = Qt::UserRole + 1;

class SortedItem : public QTableWidgetItem {
public:
    using QTableWidgetItem::QTableWidgetItem;
    bool operator<(const QTableWidgetItem& other) const override {
        const QVariant mine = data(sort_role);
        const QVariant theirs = other.data(sort_role);
        if (!mine.isValid() || !theirs.isValid()) {
            return QTableWidgetItem::operator<(other);
        }
        const double a = mine.toDouble();
        const double b = theirs.toDouble();
        if (std::isnan(a) || std::isnan(b)) {
            if (std::isnan(a) == std::isnan(b)) {
                return false;
            }
            // Keep missing scores (NaN) at the bottom in both ascending and descending order.
            const QTableWidget* table = tableWidget();
            const bool descending =
                table != nullptr && table->horizontalHeader()->sortIndicatorOrder() == Qt::DescendingOrder;
            return descending ? std::isnan(a) : std::isnan(b);
        }
        return a < b;
    }
};

inline QTableWidgetItem* cell(const QString& text, bool number = true, std::optional<double> key = std::nullopt) {
    auto* item = new SortedItem(text);
    item->setTextAlignment(number ? (Qt::AlignRight | Qt::AlignVCenter) : (Qt::AlignLeft | Qt::AlignVCenter));
    if (key) {
        item->setData(sort_role, *key);
    }
    return item;
}

}  // namespace vml::app::worst_frames_parts
