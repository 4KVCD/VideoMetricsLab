// Cross-tab live search bar and results list for SettingsPanel.
#pragma once

#include <QPointer>
#include <QString>
#include <QWidget>

#include <vector>

class QCheckBox;
class QEvent;
class QLabel;
class QLineEdit;
class QListWidget;
class QStackedWidget;
class QTableWidget;
class QTabWidget;

namespace vml::app {

class SettingsSearch : public QWidget {
    Q_OBJECT

public:
    explicit SettingsSearch(QWidget* parent = nullptr);

    // Indexes every sub-tab of `sections` (including ShortcutsPage's toggle/tables and
    // Notifications' service list/stacked pages). Must be called after all tabs are added.
    void build_index(QTabWidget* sections, QCheckBox* keyboard_shortcuts, QListWidget* notify_services,
                     QStackedWidget* service_pages);

    // Clears the search query and restores the tabbed view.
    void clear();

    QLineEdit* search_edit = nullptr;
    QListWidget* search_results = nullptr;
    QLabel* search_status = nullptr;

protected:
    bool eventFilter(QObject* watched, QEvent* event) override;

private:
    struct Entry {
        int tab_index = 0;
        QString tab_name;
        QString group_title;
        QString label;
        QString search_text;
        QPointer<QWidget> target;
        QPointer<QTableWidget> table;
        int table_row = -1;
        int service_row = -1;
    };

    void update_results(const QString& query);
    void activate_result(int index);

    QTabWidget* sections_ = nullptr;
    QListWidget* notify_services_ = nullptr;
    QStackedWidget* service_pages_ = nullptr;
    QLabel* search_empty_ = nullptr;
    std::vector<Entry> index_;
};

}  // namespace vml::app
