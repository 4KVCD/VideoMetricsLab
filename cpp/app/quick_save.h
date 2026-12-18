// One-click quick saves and split SaveButton widget (#224, #261; see docs/ARCHITECTURE.md).
#pragma once

#include <QIcon>
#include <QString>
#include <QPixmap>
#include <QPushButton>
#include <QWidget>

#include <filesystem>
#include <functional>
#include <set>
#include <string>
#include <vector>

#include "export_indicator.h"

class QMenu;

namespace vml {
struct Settings;
}

namespace vml::app {

class FileWrites;
struct QuickFile;

// Executes `save` off the UI thread and delivers the outcome to `done` on the UI thread.
using QuickSaveRunner = std::function<void(std::function<ExportOutcome()> save, ExportReport done)>;

// Window-provided quick-save configuration (export folder, enabled formats, and background writer).
struct QuickSaves {
    std::function<QString()> folder;
    std::function<std::vector<std::string>()> formats;
    QuickSaveRunner background;

    QString export_folder() const { return folder ? folder() : QString(); }
    std::vector<std::string> data_formats() const { return formats ? formats() : std::vector<std::string>{}; }
    // Write `files` into `into` (via `background` if set) and report outcome to `done`.
    void save(const QString& into, std::vector<QuickFile> files, const ExportReport& done) const;
    void save_in_export_folder(std::vector<QuickFile> files, const ExportReport& done) const;
};

// Wrap `FileWrites` as a QuickSaveRunner.
QuickSaveRunner written_by(FileWrites& writes);

// Enabled quick-save data formats from `settings` in canonical order (JSON, CSV).
std::vector<std::string> quick_formats(const Settings& settings);

// Human-readable format list for tooltips ("JSON and CSV", "JSON", "CSV").
QString formats_text(const std::vector<std::string>& formats);

QString no_format_text();
QString nothing_shown_text();

// Build quick-save tooltip for `what` and `formats` (empty `formats` = image only).
QString quick_save_tooltip(const QString& what, const std::vector<std::string>& formats);

// Tag `view` as non-exportable so appearance tests don't require a SaveButton on its card.
void not_exported(QWidget* view);
bool is_not_exported(const QWidget* view);

// Single file payload for a quick save; `write` runs off the UI thread and must
// only capture plain data (no QWidgets).
struct QuickFile {
    QString name;
    std::function<QString(const QString& path)> write;
};

// Snapshot text data in each enabled format on the UI thread into background-writable QuickFiles.
std::vector<QuickFile> data_files(const QString& stem, const std::vector<std::string>& formats,
                                  const std::function<std::string(const std::string& format)>& text);
// Render a QPixmap on the UI thread into a background-writable QImage QuickFile.
QuickFile image_file(const QString& name, const std::function<QPixmap()>& image);

// Resolve non-colliding output paths in `folder` (numbering all names together on collision).
std::vector<QString> quick_save_paths(const QString& folder, const std::vector<QString>& names,
                                      std::set<std::filesystem::path>& reserved);

// Write `files` sequentially into `folder` at unique paths, stopping on first error.
ExportOutcome save_quick(const QString& folder, const std::vector<QuickFile>& files);

// Vector tray+arrow icon for the tab-bar Export button, painted dynamically in the button's palette.
QIcon export_icon(QWidget* button);

// Visual glyph type for SaveButton (image vs. tabular data, #261).
enum class SaveKind { picture, data };

// Split quick-save button placed in card headers (#261): clicking the main area
// runs `save`; clicking the dropdown arrow (or Alt+Down / right-click) opens
// `save_as`. Collapses to glyph+arrow when space is tight. Set `save_as` before
// showing, since sizeHint() depends on it.
class SaveButton : public QPushButton {
    Q_OBJECT

public:
    SaveButton(const QString& label, SaveKind kind, QWidget* parent = nullptr);

    std::function<QString()> why_not;
    std::function<QString()> describe;
    std::function<void()> save;
    std::function<void(QMenu&)> save_as;
    // Attach `save_as` as the custom context menu on `view`.
    void offer_on(QWidget* view);

    SaveKind kind() const { return kind_; }
    // Re-evaluate `why_not` / `describe` to update enabled state and tooltip.
    void refresh();
    // First line of current tooltip (plain text) for accessibility.
    QString summary() const;
    void open_menu();
    QRect arrow_rect() const;
    // True when wide enough to display label text beside the glyph.
    bool shows_words() const;

    QSize sizeHint() const override;
    QSize minimumSizeHint() const override;

protected:
    bool event(QEvent* event) override;
    void contextMenuEvent(QContextMenuEvent* event) override;
    void mousePressEvent(QMouseEvent* event) override;
    void keyPressEvent(QKeyEvent* event) override;
    void paintEvent(QPaintEvent* event) override;

private:
    static constexpr int glyph_only_width = 30;
    static constexpr int padding_given_up = 12;
    int arrow_width() const;
    QRect label_rect() const;
    SaveKind kind_;
};

}  // namespace vml::app
