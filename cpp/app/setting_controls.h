// How the Settings tab shows a setting in its control: show_value, for each
// kind of control SettingsPanel::bind takes. It is no edit: the control's
// signals are held back, so what depends on the control is set where it is
// called.
//
// A value the control has no choice for (a newer version's, or one typed into
// settings.json) is shown as it is, as a choice of its own. It stays saved
// until the user picks another.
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

// A note under controls, in the muted text colour.
inline QLabel* muted_note(const QString& text) {
    auto* note = new QLabel(text);
    note->setWordWrap(true);
    theme::style(note, "color: {muted};");
    return note;
}

// What a choice of `value` is called where the control has none.
inline QString unlisted_name(const std::string& value) {
    return app::tr("{name} (not found)", {{"name", QString::fromStdString(value)}});
}
inline QString unlisted_name(int value) { return QString::number(value); }

// A setting as a drop-down's entries keep it in their data.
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

inline void show_value(QComboBox* box, bool value) {  // its two entries' data: true and false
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

// A row of buttons, one ticked, each with its choice in its "value" property.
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
    // After the last, and of its kind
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

// A box for each of some keys, ticked for those `values` has.
inline void show_value(const std::map<std::string, QCheckBox*>& boxes, const std::vector<std::string>& values) {
    for (const auto& [key, box] : boxes) {
        show_value(box, std::find(values.begin(), values.end(), key) != values.end());
    }
}

// Calls `chosen` with the button newly ticked in `group`, however it was
// ticked: a click, the keyboard, or a screen reader's toggle action
// (VoiceOver's AXPress, Narrator's Toggle), which emits no buttonClicked.
// The code's own ticks are made with the group's signals blocked.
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
