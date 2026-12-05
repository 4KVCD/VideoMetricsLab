// The tab bar's Export button's panel (issue #224, docs/ARCHITECTURE.md,
// "Exports"): the archive, "everything for these encodes", in one place.
// Which videos (the open tab's selection, or every scored video), what it
// includes (Settings' Exports include itself, not a copy: a change here is
// saved there), the weak segment rules, and the folder it is written to.
#pragma once

#include <QString>

#include <functional>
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
    // Which videos the archive can be of: the open tab's selection where
    // that tab lists videos ("The selected video on Videos: <name>"; empty:
    // none), and every scored video ("All scored videos (3)", with how
    // many). Why the selection or all cannot be exported, where they cannot
    // (their radio greyed, the reason its tooltip). `selection_mixed`: why
    // the selection cannot be while an item that needs one reference is
    // ticked (graphs, weak segments: needs_one_reference), its comparisons
    // being of different references; it follows the ticks as they change.
    struct Videos {
        QString selection;
        QString selection_refused;
        QString all;
        QString all_refused;
        QString selection_mixed{};
    };

    // What the panel asks of the window; what it shows is asked as it opens.
    class Host {
    public:
        virtual ~Host() = default;
        virtual Videos videos() const = 0;
        // The weak segment rules the archive finds weak segments by: the
        // choices (choice, text), the one picked, and picking one.
        virtual std::vector<std::pair<QString, QString>> rule_choices() const = 0;
        virtual QString rule_choice() const = 0;
        virtual void pick_rules(const QString& choice) = 0;
        // The folder it is written to, and Change... (which may change it).
        virtual QString folder() const = 0;
        virtual void change_folder() = 0;
        // The ticks changed (settings' export choices): saved, and shown on
        // the Settings tab.
        virtual void choices_changed() = 0;
        // Export: of the selection (`selection`) or of every scored video.
        virtual void export_videos(bool selection) = 0;
    };

    // `settings` are the window's: the panel's ticks are its export_items,
    // export_formats and export_zip.
    ExportPanel(Settings& settings, Host& host, QWidget* parent = nullptr);

    // Shows the panel under `anchor`, its right edge at the anchor's, with
    // what it offers made again from the settings and the window as they are.
    // A second click on `anchor` closes it (PopupPanel::set_anchor).
    void open_under(QWidget* anchor);
    // The same without showing it (the tests).
    void refresh();

    // For the tests.
    QRadioButton* selection_radio() const { return selection_; }
    QRadioButton* all_radio() const { return all_; }
    QCheckBox* item_box(const std::string& key) const { return items_.at(key); }
    QCheckBox* format_box(const std::string& key) const { return formats_.at(key); }
    QComboBox* form_combo() const { return form_; }
    QComboBox* rules_combo() const { return rules_; }
    QPushButton* export_button() const { return export_; }
    QLabel* folder_label() const { return folder_label_; }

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
