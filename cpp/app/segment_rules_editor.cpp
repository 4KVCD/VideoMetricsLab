#include "segment_rules_editor.h"

#include <QComboBox>
#include <QDoubleSpinBox>
#include <QFormLayout>
#include <QHBoxLayout>
#include <QLabel>
#include <QPushButton>
#include <QScopedValueRollback>
#include <QSignalBlocker>
#include <QSpinBox>
#include <QVBoxLayout>

#include <algorithm>
#include <cmath>
#include <utility>

#include "i18n.h"
#include "theme.h"
#include "window_helpers.h"

namespace vml::app {

int threshold_decimals(double value, int usual) {
    constexpr int most = 6;
    for (int decimals = std::max(usual, 0); decimals < most; ++decimals) {
        const double scale = std::pow(10.0, decimals);
        if (std::abs(std::round(value * scale) / scale - value) <= 1e-9 * std::max(1.0, std::abs(value))) {
            return decimals;
        }
    }
    return most;
}

SegmentRulesEditor::SegmentRulesEditor(std::vector<std::string> keys, bool at_least_one, QWidget* parent)
    : QWidget(parent), keys_(std::move(keys)), at_least_one_(at_least_one) {
    auto* layout = new QVBoxLayout(this);
    layout->setContentsMargins(0, 0, 0, 0);
    layout->addWidget(new QLabel(app::tr("A frame is weak where:")));
    condition_layout_ = new QVBoxLayout;
    layout->addLayout(condition_layout_);
    none_ = new QLabel(app::tr("No condition yet: the Worst Frames tab starts from the metric shown."));
    theme::style(none_, "color: {muted};");
    layout->addWidget(none_);
    // Set visibility only after parenting via addWidget() so Qt never flashes `none_` as a top-level window.
    none_->setVisible(!at_least_one_);
    auto* add_button = new QPushButton(app::tr("Add condition"));
    add_button_ = add_button;
    add_button->setEnabled(!keys_.empty());
    connect(add_button, &QPushButton::clicked, this, [this] {
        // Default to the first metric not already used in another condition, else the first metric.
        std::string key = keys_.front();
        for (const std::string& candidate : keys_) {
            if (std::none_of(conditions_.begin(), conditions_.end(), [&candidate](const ConditionRow& row) {
                    return row.metric->currentData().toString().toStdString() == candidate;
                })) {
                key = candidate;
                break;
            }
        }
        add_condition(starting_condition(key));
    });
    auto* add_row = new QHBoxLayout;
    add_row->addWidget(add_button);
    add_row->addStretch(1);
    layout->addLayout(add_row);

    auto* form = new QFormLayout;
    form_ = form;
    form->setContentsMargins(0, 0, 0, 0);
    // Keep spin boxes and combos at their natural widths instead of stretching across the window.
    form->setFieldGrowthPolicy(QFormLayout::FieldsStayAtSizeHint);
    combine_combo_ = new QComboBox;
    combine_combo_->addItem(app::tr("any condition holds"));
    combine_combo_->addItem(app::tr("every condition holds"));
    combine_combo_->setToolTip(
        app::tr("Choose whether a frame is flagged when any single condition fails (OR) or only when every condition "
                "fails at once (AND)."));
    connect(combine_combo_, &QComboBox::currentIndexChanged, this, [this] { edited(); });
    auto* combine_label = new QLabel(app::tr("Flag frames where:"));
    combine_label->setBuddy(combine_combo_);
    combine_label->setToolTip(combine_combo_->toolTip());
    form->addRow(combine_label, combine_combo_);
    min_frames_spin_ = new QSpinBox;
    min_frames_spin_->setRange(1, 1'000'000);
    min_frames_spin_->setMinimumWidth(theme::scaled(120));
    min_frames_spin_->setToolTip(
        app::tr("Ignores isolated dips shorter than this many consecutive flagged frames, so only sustained quality "
                "drops are reported as weak segments."));
    connect(min_frames_spin_, &QSpinBox::valueChanged, this, [this] { edited(); });
    auto* min_frames_label = new QLabel(app::tr("Shortest segment (frames):"));
    min_frames_label->setBuddy(min_frames_spin_);
    min_frames_label->setToolTip(min_frames_spin_->toolTip());
    form->addRow(min_frames_label, min_frames_spin_);
    merge_frames_spin_ = new QSpinBox;
    merge_frames_spin_->setRange(0, 1'000'000);
    merge_frames_spin_->setMinimumWidth(theme::scaled(120));
    merge_frames_spin_->setToolTip(
        app::tr("Merges two nearby weak segments into one when the gap between them is this many frames or fewer "
                "(0 disables merging)."));
    connect(merge_frames_spin_, &QSpinBox::valueChanged, this, [this] { edited(); });
    auto* merge_frames_label = new QLabel(app::tr("Join segments up to this many frames apart:"));
    merge_frames_label->setBuddy(merge_frames_spin_);
    merge_frames_label->setToolTip(merge_frames_spin_->toolTip());
    form->addRow(merge_frames_label, merge_frames_spin_);
    layout->addLayout(form);
}

void SegmentRulesEditor::add_option_row(const QString& label, QWidget* field) {
    form_->addRow(label, field);
    option_fields_.push_back(field);
    order_tabs();
}

void SegmentRulesEditor::follow_in_tab_order(QWidget* before) {
    tab_before_ = before;
    order_tabs();
}

void SegmentRulesEditor::order_tabs() {
    std::vector<QWidget*> order;
    if (tab_before_ != nullptr) {
        order.push_back(tab_before_);
    }
    for (const ConditionRow& row : conditions_) {
        order.insert(order.end(), {row.metric, row.comparison, row.threshold, row.row->findChild<QPushButton*>()});
    }
    order.insert(order.end(), {add_button_, combine_combo_, min_frames_spin_, merge_frames_spin_});
    order.insert(order.end(), option_fields_.begin(), option_fields_.end());
    for (std::size_t i = 1; i < order.size(); ++i) {
        QWidget::setTabOrder(order[i - 1], order[i]);
    }
}

void SegmentRulesEditor::wrap_long_options() { form_->setRowWrapPolicy(QFormLayout::WrapLongRows); }

void SegmentRulesEditor::set_rules(const SegmentRules& rules) {
    const QScopedValueRollback quiet(quiet_, true);
    for (const ConditionRow& row : conditions_) {
        delete row.row;
    }
    conditions_.clear();
    for (const WeakCondition& condition : rules.conditions) {
        if (std::find(keys_.begin(), keys_.end(), condition.key) != keys_.end()) {
            add_row(condition);
        }
    }
    combine_combo_->setCurrentIndex(rules.all ? 1 : 0);
    min_frames_spin_->setValue(rules.min_frames);
    merge_frames_spin_->setValue(rules.merge_frames);
    none_->setVisible(conditions_.empty() && !at_least_one_);
    show_removable();
}

void SegmentRulesEditor::set_keys(std::vector<std::string> keys) {
    const SegmentRules shown = rules();
    keys_ = std::move(keys);
    set_rules(shown);
}

SegmentRules SegmentRulesEditor::rules() const {
    SegmentRules rules;
    for (const ConditionRow& row : conditions_) {
        const std::string key = row.metric->currentData().toString().toStdString();
        rules.conditions.push_back(
            {key, row.comparison->currentData().toString() == ">" ? '>' : '<', row.threshold->value()});
    }
    rules.all = combine_combo_->currentIndex() == 1;
    rules.min_frames = min_frames_spin_->value();
    rules.merge_frames = merge_frames_spin_->value();
    return rules;
}

void SegmentRulesEditor::add_condition(const WeakCondition& condition) {
    add_row(condition);
    edited();
}

void SegmentRulesEditor::add_row(const WeakCondition& condition) {
    ConditionRow entry;
    entry.row = new QWidget;
    auto* row_layout = new QHBoxLayout(entry.row);
    row_layout->setContentsMargins(0, 0, 0, 0);
    entry.metric = new QComboBox;
    for (const std::string& key : keys_) {
        entry.metric->addItem(qt_text(metric_definition(key).label), QString::fromStdString(key));
    }
    row_layout->addWidget(entry.metric);
    // Default is "<" for higher-is-better metrics and ">" for lower-is-better metrics
    // (Butteraugli, CAMBI, CIEDE2000), but either direction can be chosen manually.
    entry.comparison = new QComboBox;
    entry.comparison->addItem(app::tr("is below"), QStringLiteral("<"));
    entry.comparison->addItem(app::tr("is above"), QStringLiteral(">"));
    row_layout->addWidget(entry.comparison);
    entry.threshold = new QDoubleSpinBox;
    entry.threshold->setRange(-1'000'000.0, 1'000'000.0);
    row_layout->addWidget(entry.threshold);
    auto* remove = new QPushButton(app::tr("Remove"));
    entry.remove = remove;
    row_layout->addWidget(remove);
    row_layout->addStretch(1);
    condition_layout_->addWidget(entry.row);

    QWidget* row = entry.row;
    connect(remove, &QPushButton::clicked, this, [this, row] { remove_condition(row); });
    connect(entry.metric, &QComboBox::currentIndexChanged, this, [this, row] {
        for (ConditionRow& found : conditions_) {
            if (found.row == row) {
                const std::string key = found.metric->currentData().toString().toStdString();
                set_condition_metric(found, starting_condition(key));
            }
        }
        edited();
    });
    connect(entry.comparison, &QComboBox::currentIndexChanged, this, [this] { edited(); });
    connect(entry.threshold, &QDoubleSpinBox::valueChanged, this, [this] { edited(); });
    set_condition_metric(entry, condition);
    conditions_.push_back(entry);
    none_->setVisible(false);
    show_removable();
    order_tabs();  // Insert the newly created row into visual tab order before the options form
}

void SegmentRulesEditor::set_condition_metric(ConditionRow& row, const WeakCondition& condition) {
    const MetricDefinition& definition = metric_definition(condition.key);
    {
        const QSignalBlocker blocker(row.metric);
        row.metric->setCurrentIndex(row.metric->findData(QString::fromStdString(condition.key)));
    }
    // Apply the condition's direction (newly picked metrics use their default via starting_condition).
    {
        const QSignalBlocker blocker(row.comparison);
        row.comparison->setCurrentIndex(condition.comparison == '>' ? 1 : 0);
    }
    const QSignalBlocker blocker(row.threshold);
    // Expand spin-box precision up to 6 decimals when needed so hand-edited thresholds
    // (e.g. vmaf<80.125) are not silently rounded on load.
    row.threshold->setDecimals(threshold_decimals(condition.threshold, definition.decimals));
    // Pick a step ~1% of the threshold scale (1 for 0-100 VMAF, 0.01 for 0-1 SSIM).
    const double magnitude = std::abs(condition.threshold);
    row.threshold->setSingleStep(magnitude >= 10.0 ? 1.0 : magnitude >= 1.0 ? 0.1 : 0.01);
    row.threshold->setValue(condition.threshold);
}

void SegmentRulesEditor::remove_condition(QWidget* row) {
    if (at_least_one_ && conditions_.size() <= 1) {
        return;  // Keep at least one condition when required
    }
    std::erase_if(conditions_, [row](const ConditionRow& entry) { return entry.row == row; });
    row->deleteLater();
    none_->setVisible(conditions_.empty() && !at_least_one_);
    show_removable();
    edited();
}

void SegmentRulesEditor::show_removable() {
    if (!at_least_one_) {
        return;
    }
    // Disable Remove when only one condition remains so the user gets a tooltip instead of a silent no-op.
    const bool last = conditions_.size() <= 1;
    for (const ConditionRow& row : conditions_) {
        row.remove->setEnabled(!last);
        row.remove->setToolTip(
            last ? app::tr("Worst Frames keeps one condition at least: without one, no frame is weak.") : QString());
    }
}

WeakCondition SegmentRulesEditor::starting_condition(const std::string& key) const {
    const auto found = std::find_if(remembered_.begin(), remembered_.end(),
                                    [&key](const WeakCondition& condition) { return condition.key == key; });
    return found != remembered_.end() ? *found : default_weak_condition(metric_definition(key));
}

void SegmentRulesEditor::edited() {
    if (!quiet_) {
        emit changed();
    }
}

}  // namespace vml::app
