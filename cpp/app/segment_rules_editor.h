// Weak segments' rules, edited (weak_frames.h): its conditions (a metric,
// "is below" or "is above" as the metric's direction says, a threshold and
// Remove), Add condition, whether any or every condition must hold, the
// shortest segment and the gap joined across. The Worst Frames tab and
// Settings > Weak segments both edit with it.
#pragma once

#include <QPointer>
#include <QWidget>

#include <string>
#include <vector>

#include "vml/weak_frames.h"

class QComboBox;
class QDoubleSpinBox;
class QFormLayout;
class QLabel;
class QPushButton;
class QSpinBox;
class QVBoxLayout;

namespace vml::app {

// The decimals a condition's value is shown with: `usual` (the metric's),
// or as many more as the value has, up to 6 (vmaf<80.125: 3).
int threshold_decimals(double value, int usual);

class SegmentRulesEditor : public QWidget {
    Q_OBJECT

public:
    // Conditions can be on the metrics `keys` (the app's order). With
    // `at_least_one`, the last condition cannot be removed (the Worst Frames tab:
    // without one nothing is weak); without, the editor can be empty (no
    // rules saved).
    SegmentRulesEditor(std::vector<std::string> keys, bool at_least_one, QWidget* parent = nullptr);

    // Shows `rules` (their conditions on `keys`, the others left out),
    // without changed().
    void set_rules(const SegmentRules& rules);
    // The metrics conditions can be on, in a new order (the user moved a
    // metric): the conditions shown kept, without changed().
    void set_keys(std::vector<std::string> keys);
    // The rules shown, without a range.
    SegmentRules rules() const;
    // The conditions a metric picked for a condition starts from (its
    // threshold); a metric with none starts from default_weak_condition.
    void set_remembered(std::vector<WeakCondition> conditions) { remembered_ = std::move(conditions); }
    // Adds a condition, as Add condition does.
    void add_condition(const WeakCondition& condition);
    int condition_count() const { return static_cast<int>(conditions_.size()); }
    // A further row under the options, aligned with them (Settings' export
    // after each run).
    void add_option_row(const QString& label, QWidget* field);
    // A field under its label where the two do not fit side by side (the
    // Worst Frames tab's narrow left column).
    void wrap_long_options();
    // Tab reaches the editor's controls right after `before`, in the order
    // they are shown (the rows, Add condition, the options), as rows come
    // and go. Without it, they keep that order among themselves only.
    void follow_in_tab_order(QWidget* before);

signals:
    // A condition or option changed.
    void changed();

private:
    struct ConditionRow {
        QWidget* row = nullptr;
        QComboBox* metric = nullptr;
        QComboBox* comparison = nullptr;  // is below (<) or is above (>)
        QDoubleSpinBox* threshold = nullptr;
        QPushButton* remove = nullptr;
    };
    void add_row(const WeakCondition& condition);
    void set_condition_metric(ConditionRow& row, const WeakCondition& condition);
    void remove_condition(QWidget* row);
    // With `at_least_one`, the only condition's Remove greyed, its tooltip
    // saying why, as the count changes.
    void show_removable();
    WeakCondition starting_condition(const std::string& key) const;
    void edited();
    // The controls in the order shown, after tab_before_: a widget made or
    // added later goes last in its window's focus chain, whatever its place.
    void order_tabs();

    std::vector<std::string> keys_;
    bool at_least_one_;
    std::vector<WeakCondition> remembered_;
    std::vector<ConditionRow> conditions_;
    QVBoxLayout* condition_layout_ = nullptr;
    QLabel* none_ = nullptr;  // shown while there is no condition
    QPushButton* add_button_ = nullptr;  // Add condition, under the rows
    QComboBox* combine_combo_ = nullptr;
    QSpinBox* min_frames_spin_ = nullptr;
    QSpinBox* merge_frames_spin_ = nullptr;
    QFormLayout* form_ = nullptr;
    std::vector<QWidget*> option_fields_;  // add_option_row's
    QPointer<QWidget> tab_before_;
    bool quiet_ = false;  // set_rules: no changed()
};

}  // namespace vml::app
