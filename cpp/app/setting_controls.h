// Helpers for populating SettingsPanel controls without emitting edit signals.
// Unrecognized values (e.g. from a newer version or hand-edited settings.json)
// are added dynamically as an extra choice so they are preserved until changed.
#pragma once

#include <QBoxLayout>
#include <QButtonGroup>
#include <QCheckBox>
#include <QComboBox>
#include <QLabel>
#include <QPushButton>
#include <QRadioButton>
#include <QSignalBlocker>
#include <QSpinBox>
#include <QVariant>

#include <algorithm>
#include <map>
#include <string>
#include <utility>
#include <vector>

#include "i18n.h"
#include "theme.h"

namespace vml::app {

// Creates a wrapped, muted helper label for display under settings controls.
inline QLabel* muted_note(const QString& text) {
    auto* note = new QLabel(text);
    note->setWordWrap(true);
    theme::style(note, "color: {muted};");
    return note;
}

// Display label for a persisted value not present in the control's predefined choices.
inline QString unlisted_name(const std::string& value) {
    return app::tr("{name} (not found)", {{"name", QString::fromStdString(value)}});
}
inline QString unlisted_name(int value) { return QString::number(value); }

// Converts a setting value into the QVariant stored in QComboBox item data.
inline QVariant entry_data(const std::string& value) { return QString::fromStdString(value); }
inline QVariant entry_data(int value) { return value; }

inline void show_value(QCheckBox* box, bool value) {
    const QSignalBlocker quiet(box);
    box->setChecked(value);
}

inline void show_value(QSpinBox* box, int value) {
    const QSignalBlocker quiet(box);
    box->setRange(std::min(box->minimum(), value), std::max(box->maximum(), value));
    box->setValue(value);
}

inline void show_value(QComboBox* box, bool value) {  // Expects two items with bool data (true / false)
    const QSignalBlocker quiet(box);
    box->setCurrentIndex(box->findData(value));
}

template <typename Value>
void show_value(QComboBox* box, const Value& value) {
    const QSignalBlocker quiet(box);
    if (box->findData(entry_data(value)) < 0) {
        box->addItem(unlisted_name(value), entry_data(value));
    }
    box->setCurrentIndex(box->findData(entry_data(value)));
}

// Selects the button in `group` whose "value" property matches `value`, appending
// a synthetic button of the same widget type if `value` is not in the group.
inline void show_value(QButtonGroup* group, const std::string& value) {
    const QSignalBlocker quiet(group);
    const QString wanted = QString::fromStdString(value);
    const QList<QAbstractButton*> buttons = group->buttons();
    auto shown = std::find_if(buttons.begin(), buttons.end(), [&wanted](const QAbstractButton* button) {
        return button->property("value").toString() == wanted;
    });
    if (shown != buttons.end()) {
        (*shown)->setChecked(true);
        return;
    }
    // Append an unlisted choice button matching the group's button type.
    QAbstractButton* const last = buttons.back();
    QAbstractButton* own = nullptr;
    if (qobject_cast<QRadioButton*>(last) != nullptr) {
        own = new QRadioButton(unlisted_name(value));
    } else {
        own = new QPushButton(unlisted_name(value));
    }
    own->setCheckable(true);
    own->setProperty("value", wanted);
    own->setAccessibleDescription(last->accessibleDescription());
    group->addButton(own);
    auto* row = qobject_cast<QBoxLayout*>(last->parentWidget()->layout());
    row->insertWidget(row->indexOf(last) + 1, own);
    own->setChecked(true);
}

// Updates a map of keyed checkboxes to match whether each key is present in `values`.
inline void show_value(const std::map<std::string, QCheckBox*>& boxes, const std::vector<std::string>& values) {
    for (const auto& [key, box] : boxes) {
        show_value(box, std::find(values.begin(), values.end(), key) != values.end());
    }
}

// Invokes `chosen` whenever a button in `group` becomes checked (using buttonToggled rather
// than buttonClicked so screen-reader toggles like VoiceOver AXPress / Narrator Toggle work).
// Programmatic updates via show_value() block signals and will not fire this callback.
template <typename Chosen>
void on_chosen(QButtonGroup* group, QObject* context, Chosen chosen) {
    QObject::connect(group, &QButtonGroup::buttonToggled, context,
                     [chosen = std::move(chosen)](QAbstractButton* button, bool checked) {
                         if (checked) {
                             chosen(button);
                         }
                     });
}

}  // namespace vml::app
