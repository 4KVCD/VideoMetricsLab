// Popup panel under the tab bar's Export button for configuring and launching bundle exports
// (scope, included items/formats linked directly to Settings, weak-segment rules, and destination).
#pragma once

#include <QString>

#include <map>
#include <string>
#include <utility>
#include <vector>

#include "popup_panel.h"

class QCheckBox;
class QComboBox;
class QLabel;
class QPushButton;
class QRadioButton;

namespace vml {
struct Settings;
}

namespace vml::app {

class ExportPanel : public PopupPanel {
    Q_OBJECT

public:
    // Available export scopes and disable reasons (`selection_mixed` disables selection only when
    // single-reference items like graphs or weak segments are checked).
    struct Videos {
        QString selection;
        QString selection_refused;
        QString all;
        QString all_refused;
        QString selection_mixed{};
    };

    class Host {
    public:
        virtual ~Host() = default;
        virtual Videos videos() const = 0;
        virtual std::vector<std::pair<QString, QString>> rule_choices() const = 0;
        virtual QString rule_choice() const = 0;
        virtual void pick_rules(const QString& choice) = 0;
        virtual QString folder() const = 0;
        virtual void change_folder() = 0;
        virtual void choices_changed() = 0;
        virtual void export_videos(bool selection) = 0;
    };

    ExportPanel(Settings& settings, Host& host, QWidget* parent = nullptr);

    // Opens right-aligned below `anchor` after refreshing from current settings and window state.
    void open_under(QWidget* anchor);
    void refresh();

    // For the tests.
    QRadioButton* selection_radio() const { return selection_; }
    QRadioButton* all_radio() const { return all_; }
    QCheckBox* item_box(const std::string& key) const { return items_.at(key); }
    QCheckBox* format_box(const std::string& key) const { return formats_.at(key); }
    QComboBox* form_combo() const { return form_; }
    QPushButton* export_button() const { return export_; }

private:
    // The ticks written to the settings (choices_changed), and what that
    // changes in the panel.
    void store_choices();
    // The videos' choices greyed or not, saying why, by `shown_` and the
    // ticks now; the selection left for every video where it is greyed while
    // chosen, and chosen again once it no longer is.
    void show_refusals();
    void refresh_export_button();

    Settings& settings_;
    Host& host_;
    QRadioButton* selection_ = nullptr;
    QRadioButton* all_ = nullptr;
    std::map<std::string, QCheckBox*> items_;    // by export_item_keys' key
    std::map<std::string, QCheckBox*> formats_;  // by export_format_keys' key
    QComboBox* form_ = nullptr;                  // a .zip file (true) or loose files (false)
    QComboBox* rules_ = nullptr;
    QLabel* folder_label_ = nullptr;
    QPushButton* export_ = nullptr;
    bool filling_ = false;  // refresh is setting the controls: not the user's changes
    Videos shown_;          // as the panel was opened (refresh)
    bool left_selection_ = false;  // show_refusals moved the choice to every video
};

}  // namespace vml::app
