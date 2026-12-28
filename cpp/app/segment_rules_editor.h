// Reusable editor widget for weak-segment rules (weak_frames.h): metric/comparison/threshold
// condition rows, any/all combinator, minimum segment length, and merge gap.
// Shared by the Worst Frames tab and Settings > Weak segments.
#pragma once

#include <QPointer>
#include <QWidget>

#include <optional>
#include <string>
#include <vector>

#include "vml/segment_profiles.h"
#include "vml/weak_frames.h"

class QComboBox;
class QDoubleSpinBox;
class QFormLayout;
class QLabel;
class QPushButton;
class QSpinBox;
class QVBoxLayout;

namespace vml::app {

std::optional<QString> profile_name_problem(const std::vector<SegmentProfile>& others, const QString& name);

// Returns the decimal precision needed to display `value` without rounding away significant
// digits: at least `usual`, expanded up to 6 decimals when needed (e.g. vmaf<80.125 -> 3).
int threshold_decimals(double value, int usual);

class SegmentRulesEditor : public QWidget {
    Q_OBJECT

public:
    // `keys` lists selectable metric keys in display order. When `at_least_one` is true
    // (Worst Frames tab), the last remaining condition cannot be removed.
    SegmentRulesEditor(std::vector<std::string> keys, bool at_least_one, QWidget* parent = nullptr);

    // Populates the editor from `rules` (filtering to `keys_`) without emitting changed().
    void set_rules(const SegmentRules& rules);
    // Updates the selectable metric list/order while preserving current conditions (no changed()).
    void set_keys(std::vector<std::string> keys);
    // Reads the current rules from the controls (without a frame range).
    SegmentRules rules() const;
    // Sets per-metric default conditions used when adding or switching to a metric.
    void set_remembered(std::vector<WeakCondition> conditions) { remembered_ = std::move(conditions); }
    // Appends a condition row and emits changed().
    void add_condition(const WeakCondition& condition);
    int condition_count() const { return static_cast<int>(conditions_.size()); }
    // Appends an extra labeled row to the options form (e.g. Settings' post-run export control).
    void add_option_row(const QString& label, QWidget* field);
    // Enables QFormLayout::WrapLongRows for narrow sidebars (Worst Frames tab).
    void wrap_long_options();
    // Chains the editor's tab order directly after `before` and maintains it as rows are added/removed.
    void follow_in_tab_order(QWidget* before);

signals:
    // Emitted whenever any condition or option is edited by the user.
    void changed();

private:
    struct ConditionRow {
        QWidget* row = nullptr;
        QComboBox* metric = nullptr;
        QComboBox* comparison = nullptr;  // "<" ("is below") or ">" ("is above")
        QDoubleSpinBox* threshold = nullptr;
        QPushButton* remove = nullptr;
    };
    void add_row(const WeakCondition& condition);
    void set_condition_metric(ConditionRow& row, const WeakCondition& condition);
    void remove_condition(QWidget* row);
    // Disables Remove with a tooltip when `at_least_one_` is true and only one condition remains.
    void show_removable();
    WeakCondition starting_condition(const std::string& key) const;
    void edited();
    // Rebuilds tab order across dynamic condition rows and options after `tab_before_`.
    void order_tabs();

    std::vector<std::string> keys_;
    bool at_least_one_;
    std::vector<WeakCondition> remembered_;
    std::vector<ConditionRow> conditions_;
    QVBoxLayout* condition_layout_ = nullptr;
    QLabel* none_ = nullptr;             // Placeholder shown when there are no conditions
    QPushButton* add_button_ = nullptr;  // "Add condition" button below condition rows
    QComboBox* combine_combo_ = nullptr;
    QSpinBox* min_frames_spin_ = nullptr;
    QSpinBox* merge_frames_spin_ = nullptr;
    QFormLayout* form_ = nullptr;
    std::vector<QWidget*> option_fields_;  // Extra fields added via add_option_row()
    QPointer<QWidget> tab_before_;
    bool quiet_ = false;  // Suppresses changed() during set_rules()
};

}  // namespace vml::app
