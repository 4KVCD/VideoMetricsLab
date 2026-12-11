// TitleButtons is three small buttons any tab can use: a run's progress
// (always there: Ready, the run's progress, how it ended; its details in
// a panel under it, ProgressPanel; a click opens the Videos tab), the
// theme (a menu of the themes), and an update's badge (shown only when one
// is available; a click shows it). In VML Modern, on
// Windows they sit in the title bar; elsewhere, and on Windows where the
// title bar stays the system's, at the right end of the tab bar.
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

    // The progress button: `text` ("2 of 5 · 43 %") on it, `fraction` (0
    // to 1) as its thin bar, `details` (rich text) in its panel
    // (ProgressPanel), `state` for its accessible name ("2 of 5, 43 %"), and
    // its text and bar in the error colour or muted. The panel open is
    // updated in place.
    struct Progress {
        enum class Tone { normal, error, muted };
        QString text;
        double fraction = 0.0;
        QString details;
        QString state;
        Tone tone = Tone::normal;
    };
    void set_progress(const Progress& progress);
    // An update's version on its badge; empty: none, the badge hidden. A
    // recommended update's is yellow and an important one's red, and each says
    // so instead, with the warning sign.
    void set_update(const QString& version, UpdateKind kind = UpdateKind::normal);
    // The theme ticked in the theme menu ("", "light" or "dark"), and the
    // looks ticked in its Light look and Dark look menus.
    void set_theme(const QString& theme, const QString& light_look, const QString& dark_look);

    QWidget* progress_button() const;
    ProgressPanel* progress_panel() const;
    QWidget* update_button() const;

signals:
    void progress_clicked();
    // The progress button's panel is about to open: set_progress, with its
    // details as they are now.
    void progress_panel_opening();
    void update_clicked();
    void theme_chosen(const QString& theme);
    // A look picked in the Light look (`dark` false) or Dark look menu.
    void look_chosen(bool dark, const QString& look);
    // The theme menu is about to open: set_theme, with the theme saved now.
    void theme_menu_opening();

protected:
    void changeEvent(QEvent* event) override;

private:
    // The theme button's glyph at the text's size (theme::text_scale).
    void size_glyphs();

    QToolButton* progress_ = nullptr;
    ProgressPanel* progress_panel_ = nullptr;
    QProgressBar* progress_bar_ = nullptr;
    QToolButton* theme_ = nullptr;
    QMenu* theme_menu_ = nullptr;
    QActionGroup* modes_ = nullptr;        // the theme menu's Same as Windows, Light, Dark
    QActionGroup* light_looks_ = nullptr;  // its Light look menu's
    QActionGroup* dark_looks_ = nullptr;   // its Dark look menu's
    QToolButton* update_ = nullptr;
    QString theme_value_;
};

// The font Windows draws its title bar's glyphs in: Segoe Fluent Icons on
// Windows 11, Segoe MDL2 Assets on 10. Empty elsewhere.
QString glyph_font();
// `colour` at `alpha` (0 to 1): a hover's or a press's wash.
QColor faded(QColor colour, double alpha);

}  // namespace vml::app
