// Persistent header controls shared across all tabs: run progress button
// (with ProgressPanel popup), theme/look menu button, and conditional update
// badge. Placed in the custom Windows TitleBar when active, or at the right
// end of the main tab bar otherwise.
#pragma once

#include <QColor>
#include <QString>
#include <QWidget>

#include "vml/update_check.h"

class QActionGroup;
class QMenu;
class QProgressBar;
class QToolButton;

namespace vml::app {

class ProgressPanel;

class TitleButtons : public QWidget {
    Q_OBJECT

public:
    explicit TitleButtons(QWidget* parent = nullptr);

    // State for the progress button: label text, thin progress bar fraction
    // [0, 1], rich-text popup details, accessible state description, and tone.
    struct Progress {
        enum class Tone { normal, error, muted };
        QString text;
        double fraction = 0.0;
        QString details;
        QString state;
        Tone tone = Tone::normal;
    };
    void set_progress(const Progress& progress);
    // Shows the update badge for `version` (empty hides it). Recommended updates
    // use warning yellow; important updates use error red with a warning icon.
    void set_update(const QString& version, UpdateKind kind = UpdateKind::normal);
    // Checks the active theme ("", "light", "dark") and light/dark look actions.
    void set_theme(const QString& theme, const QString& light_look, const QString& dark_look);

    QWidget* progress_button() const;
    ProgressPanel* progress_panel() const;
    QWidget* update_button() const;

signals:
    void progress_clicked();
    // Emitted just before ProgressPanel opens so callers can refresh details.
    void progress_panel_opening();
    void update_clicked();
    void theme_chosen(const QString& theme);
    // Emitted when a look is selected from the Light look or Dark look submenu.
    void look_chosen(bool dark, const QString& look);
    // Emitted before the theme menu opens so callers can sync checked items.
    void theme_menu_opening();

protected:
    void changeEvent(QEvent* event) override;

private:
    // Rescales the theme button's icon font to match theme::text_scale().
    void size_glyphs();

    QToolButton* progress_ = nullptr;
    ProgressPanel* progress_panel_ = nullptr;
    QProgressBar* progress_bar_ = nullptr;
    QToolButton* theme_ = nullptr;
    QMenu* theme_menu_ = nullptr;
    QActionGroup* modes_ = nullptr;        // OS default, Light, Dark
    QActionGroup* light_looks_ = nullptr;  // Light look submenu actions
    QActionGroup* dark_looks_ = nullptr;   // Dark look submenu actions
    QToolButton* update_ = nullptr;
    QString theme_value_;
};

// Returns the Windows icon font family ("Segoe Fluent Icons" on Win 11,
// "Segoe MDL2 Assets" on Win 10), or empty on other platforms.
QString glyph_font();
// Returns a copy of `colour` with alpha set to `alpha` [0, 1].
QColor faded(QColor colour, double alpha);

}  // namespace vml::app
