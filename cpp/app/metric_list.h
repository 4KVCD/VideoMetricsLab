// Shared metric checklist widget (General purpose + Specialized sections) used
// by both the Add/remove metrics popup and Settings > Metrics.
#pragma once

#include <QPoint>
#include <QString>
#include <QWidget>

#include <cstddef>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <vector>

#include "popup_panel.h"
#include "vml/metric_presentation.h"
#include "vml/metrics.h"

class QCheckBox;
class QGridLayout;
class QLabel;
class QLineEdit;
class QPushButton;
class QToolButton;

class QEvent;
class QScrollArea;

namespace vml::app {

// Build a metric's tooltip (description, direction, and documented score ranges;
// plane metrics note their parent metric and omit ranges).
QString metric_tip(const std::string& key);

// Format the "X of Y shown" counter text.
QString shown_count_text(long long shown, long long total);

// Compute updated tick set after clicking All or None in `section`, keeping at
// least `keep` total metrics checked (retaining earliest ticked ones if needed).
std::set<std::string> section_ticks(const std::set<std::string>& ticked, MetricSection section, bool all,
                                    std::size_t keep);

class MetricList : public QWidget {
    Q_OBJECT

public:
    // Layout variant: two-column popup with filter, YUV-plane switch, and >=1
    // kept metric (`panel`), or two-column Settings view (`settings`).
    enum class Place { panel, settings };

    explicit MetricList(Place place, QWidget* parent = nullptr);

    // Return keys of all checked metrics.
    std::set<std::string> ticked() const;
    // Set checked metrics without emitting ticks_changed().
    void set_ticked(const std::set<std::string>& keys);
    // Whether the Specialized section is expanded.
    bool specialized_open() const;
    void set_specialized_open(bool open);

    // Update the YUV-planes checkbox without emitting planes_toggled() (panel only).
    void set_planes_shown(bool shown);
    QCheckBox* planes_box() const { return planes_box_; }

    // Lookup a metric checkbox by key (for tests); nullptr if absent.
    QCheckBox* box(const std::string& key) const;
    // Live filter input shown in the Add/remove metrics popup (nullptr in Settings).
    QLineEdit* filter_edit() const { return filter_edit_; }

signals:
    void ticks_changed();
    void planes_toggled(bool shown);

private:
    struct MetricRow {
        MetricSection section;
        QCheckBox* box = nullptr;
        QLabel* brief = nullptr;
        QString search_text;
    };

    QWidget* build_section(MetricSection section);
    void on_section_link(MetricSection section, bool all);
    void apply_filter(const QString& text);
    // Sync section headers, count label, and last-metric disable guard.
    void refresh();

    Place place_;
    std::map<std::string, QCheckBox*> boxes_;  // Keyed by metric key.
    std::vector<MetricRow> rows_;
    QLineEdit* filter_edit_ = nullptr;         // Panel live metric filter.
    QLabel* count_ = nullptr;                  // Panel "X of Y shown" label.
    QLabel* no_matches_ = nullptr;             // Shown when filter matches 0 metrics.
    std::vector<QGridLayout*> grids_;
    QWidget* general_section_ = nullptr;
    QWidget* specialized_section_ = nullptr;
    QLabel* general_links_ = nullptr;
    QLabel* specialized_links_ = nullptr;
    QLabel* general_head_ = nullptr;
    QToolButton* fold_ = nullptr;              // Collapsible Specialized header.
    QWidget* specialized_body_ = nullptr;
    QCheckBox* planes_box_ = nullptr;
    bool filtering_ = false;
    bool specialized_was_open_ = true;
};

// Popup panel wrapping MetricList for the Add/remove metrics button. Stays open
// across checkbox clicks and closes on outside click, anchor re-click, or Esc.
class MetricsPanel : public PopupPanel {
    Q_OBJECT

public:
    explicit MetricsPanel(QWidget* parent);
    MetricList* list() const { return list_; }
    // Position with top-right at `top_right` (or top-left at `top_left`), clamped to screen.
    void show_at(const QPoint& top_left, std::optional<QPoint> top_right = std::nullopt);
    // Scroll area wrapping the list (scrolls only when taller than available screen height).
    QScrollArea* scroll() const { return scroll_; }
    // Cap panel height to `height` (0 = unbounded), scrolling the list if needed.
    void fit_height(int height);
    // Button to reset custom column drag order back to registry order.
    QPushButton* default_order_button() const { return default_order_; }

protected:
    bool eventFilter(QObject* watched, QEvent* event) override;

private:
    MetricList* list_;
    QScrollArea* scroll_ = nullptr;
    QWidget* order_row_ = nullptr;  // Reorder hint and default_order_ button.
    QPushButton* default_order_ = nullptr;
    int room_ = 0;  // Max list height on current screen (0 = unbounded).
};

}  // namespace vml::app
