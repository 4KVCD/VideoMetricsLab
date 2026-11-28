// The window's main actions that have keys, and the list of the keys
// (Keyboard shortcuts, F1). The keys themselves are key_bindings.h's: its
// one table makes the window's actions (MainWindow::add_shortcuts) and the
// list's rows, so the list cannot say a key the window does not have.
#pragma once

#include <QKeySequence>
#include <QString>

#include <vector>

#include "app_dialog.h"

class QAbstractButton;
class QGridLayout;
class QScrollArea;

namespace vml::app {

// Adds `button`'s shortcut to its tooltip ("Shortcut: F5"), after the
// tooltip it had when first called (none: the shortcut alone), or, `shown`
// false, takes it away again (the shortcuts turned off in Settings). Called
// after the tooltip is set.
void show_shortcut_in_tip(QAbstractButton* button, const QKeySequence& keys, bool shown = true);
// Sets `button`'s tooltip anew as the one show_shortcut_in_tip adds to.
void set_tip_before_shortcut(QAbstractButton* button, const QString& tip);

// The list: every action's keys as they are now (key_bindings.h), by where
// they work, each beside what it does, in the app's own dialog. Esc or
// Close closes it.
class ShortcutsDialog : public AppDialog {
    Q_OBJECT

public:
    explicit ShortcutsDialog(QWidget* parent = nullptr);
    // The rows again, from the keys in use now.
    void refresh();

private:
    void fit_to_screen();
    void add_heading(const QString& text);
    void add_row(const QString& keys, const QString& action);

    // Two sides, so the list stays lower than a screen: the window's, the
    // tabs' and Videos' keys on the left, the graphs' and Video Compare's on
    // the right. Each side a key column and an action column (side_ * 3).
    QGridLayout* grid_ = nullptr;
    QScrollArea* scroll_ = nullptr;  // holds the list
    int side_ = 0;
    int rows_[2] = {0, 0};
};

}  // namespace vml::app
