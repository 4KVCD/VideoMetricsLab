// The quick saves (issue #224, docs/ARCHITECTURE.md, "Exports"): each
// card's save button (SaveButton), which saves what the card shows at one click
// into the export folder, in the formats Settings' Quick saves names, and
// says how it went on the indicator (export_indicator.h).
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

// Runs a quick save's `save` off the window's thread, then `done` with how
// it went, on the window's thread.
using QuickSaveRunner = std::function<void(std::function<ExportOutcome()> save, ExportReport done)>;

// What a tab's save buttons need of the window: the export folder they save in
// (Settings' Export folder, or Documents where it is blank), the formats a
// quick save writes data in (quick_formats), and where its files are written
// (`background`: the window's file writer, file_writes.h). Unset: no folder,
// no format, written at once.
struct QuickSaves {
    std::function<QString()> folder;
    std::function<std::vector<std::string>()> formats;
    QuickSaveRunner background;

    QString export_folder() const { return folder ? folder() : QString(); }
    std::vector<std::string> data_formats() const { return formats ? formats() : std::vector<std::string>{}; }
    // Writes `files` in `into` (save_quick) by `background`, then says how
    // it went to `done` (report_to). A 2-hour film's bitrate data takes a few
    // hundred ms to make and write, more on a slow export folder: the window
    // answers meanwhile.
    void save(const QString& into, std::vector<QuickFile> files, const ExportReport& done) const;
    // The same in the export folder, as a card's save button saves.
    void save_in_export_folder(std::vector<QuickFile> files, const ExportReport& done) const;
};

// QuickSaves' background on `writes` (the window's file writer), after the
// writes queued before it. One that throws (out of memory, say) says so as
// its error.
QuickSaveRunner written_by(FileWrites& writes);

// The formats quick saves write data in, Settings' Quick saves
// (Settings::quick_save_formats), in Settings' order: JSON, then CSV.
std::vector<std::string> quick_formats(const Settings& settings);

// "JSON and CSV", "JSON" or "CSV": the formats as a tooltip names them.
QString formats_text(const std::vector<std::string>& formats);

// The refusal of a data save while Settings' Quick saves ticks no format.
QString no_format_text();
// The refusal of a save of a card that shows nothing yet.
QString nothing_shown_text();

// What a save button's tooltip says it saves: "Save {what}, as {formats}, in the
// export folder.", or, for an image or images alone, "Save {what} in the
// export folder."; then where Save as... is. `formats` empty: images alone.
QString quick_save_tooltip(const QString& what, const std::vector<std::string>& formats);

// Marks `view` (a table, list or chart) as not data to save: a list of files
// to read, a list to pick from. Every other one is on a card with a save button
// (the appearance tests check it: EveryCardThatShowsDataHasASaveIcon).
void not_exported(QWidget* view);
// Whether `view` is marked so.
bool is_not_exported(const QWidget* view);

// One file of a quick save: its name, and what writes it at the path given
// (the error, empty when written). `write` runs off the window's thread
// (QuickSaves::save): it must not touch a widget, so it holds plain data,
// taken when the save button was clicked.
struct QuickFile {
    QString name;
    std::function<QString(const QString& path)> write;
};

// A data file for each format (quick_formats' keys) of a quick save, named
// `stem` with the format's extension, its text made by `text` for that
// format now: `text` may read the card.
std::vector<QuickFile> data_files(const QString& stem, const std::vector<std::string>& formats,
                                  const std::function<std::string(const std::string& format)>& text);
// An image's file, `name`, drawn by `image` now, on the window's thread.
QuickFile image_file(const QString& name, const std::function<QPixmap()>& image);

// Where the files named go in `folder`: each name as it is, or all numbered
// alike where any is taken, on disk or in `reserved` (unique_output_names):
// never over a file already there.
std::vector<QString> quick_save_paths(const QString& folder, const std::vector<QString>& names,
                                      std::set<std::filesystem::path>& reserved);

// Writes `files` in `folder` at their quick_save_paths, in order, stopping at
// the first that fails: the files written, or why not.
ExportOutcome save_quick(const QString& folder, const std::vector<QuickFile>& files);

// The tab bar's Export button's icon (issue #224's mockup): an arrow rising
// out of a tray, drawn in `button`'s text color (grayed when it is
// disabled) each time it is painted, as SaveButton draws its disk: it
// follows every theme in both interfaces, with no icon file to keep. The
// glyph is square, at the left of the icon's size: any more is room before
// the button's text.
QIcon export_icon(QWidget* button);

// What a save button saves: a picture (PNG) or data (JSON, CSV). Each kind
// has its own glyph, so the two never look alike (issue #261).
enum class SaveKind { picture, data };

// A card's save button, in its top-right corner (issue #261): a glyph for
// its kind, words saying what it saves ("Save graph"), and an arrow on its
// right, divided from the words by a line: a split button. A click on the
// words saves what the card shows at once (`save`); the arrow (on the press,
// as a menu opens), Alt+Down, the menu key or a right-click opens Save as...
// (`save_as` fills the menu). Without `save_as` (a card whose Save as...
// would only repeat its right-click menu) it has no arrow: set `save_as`
// before it is first shown, as its size depends on it. Greyed while
// `why_not` gives a reason, which its tooltip says; else its tooltip is
// `describe`'s. Looked at again as the pointer comes to it, and on
// refresh(). Its accessible name is its words.
// Words when there's room: its minimum width is its glyph and arrow alone,
// so its row never widens the window; given less than its words need (a
// narrow window, a long translation), it shows the glyph and arrow only.
class SaveButton : public QPushButton {
    Q_OBJECT

public:
    SaveButton(const QString& label, SaveKind kind, QWidget* parent = nullptr);

    std::function<QString()> why_not;
    std::function<QString()> describe;
    std::function<void()> save;
    std::function<void(QMenu&)> save_as;
    // A right-click on `view` opens the Save as... items there, where there
    // are any: with no format ticked too, which greys the button alone.
    void offer_on(QWidget* view);

    SaveKind kind() const { return kind_; }
    // Greyed or not, and its tooltip, as things are now.
    void refresh();
    // What it saves, or why it can't: its tooltip's first line, as plain
    // text (the window may show tooltips as rich text).
    QString summary() const;
    // Opens Save as... under the button, from its start edge.
    void open_menu();
    // The arrow's part of the button, at its end: the right, or the left in
    // a right-to-left language, where the style mirrors its glyph and words.
    QRect arrow_rect() const;
    // Whether it is wide enough to show its words (else glyph and arrow).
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
    // The glyph's part of the button when it shows no words.
    static constexpr int glyph_only_width = 30;
    // How much of its side padding it gives up before showing no words.
    static constexpr int padding_given_up = 12;
    int arrow_width() const;
    // The rest of the button, beside the arrow: its glyph and words.
    QRect label_rect() const;
    SaveKind kind_;
};

}  // namespace vml::app
