// What a tab that saves charts and data asks of the window (docs/ARCHITECTURE.md,
// "Exports"): Metric Graphs, Worst Frames, Bitrate Viewer and BD-rate are
// given one in their constructor, the window's (MainWindow::ChartExports).
// A tab asks only what it uses.
#pragma once

#include <QPixmap>
#include <QString>

#include <functional>
#include <string>

#include "dialogs.h"
#include "export_indicator.h"
#include "quick_save.h"
#include "theme.h"

namespace vml::app {

class PanelExports {
public:
    virtual ~PanelExports() = default;

    // The colours an exported chart is drawn in (Settings' Exported graphs),
    // asked at each export.
    virtual theme::ChartColours export_colours() const = 0;
    // Says how an export went, on the window's indicator (export_indicator.h).
    virtual void report_export(const ExportOutcome& outcome) = 0;
    // The export folder and formats the tab's save buttons save in, asked at
    // each save (quick_save.h).
    virtual QuickSaves quick_saves() const = 0;
    // Says a failure where the window says what an action did: its line, and
    // the whole reason shown on asking.
    virtual void notify_failed(const QString& line, const QString& details) = 0;

    // report_export as an ExportReport, for report_to and QuickSaves::save.
    ExportReport reporter() {
        return [this](const ExportOutcome& outcome) { report_export(outcome); };
    }

    // Greys a data card's save button, or says what it saves (`what`), by
    // whether the card shows any (`shown`) and a format is ticked.
    void describe_data_save(SaveButton& button, const QString& what, const std::function<bool()>& shown) const;
    // The save button's click: a file of `text` in each of Settings' Quick
    // saves formats, or the picture `name`, in the export folder.
    void save_data(const QString& stem, const std::function<std::string(const std::string& format)>& text);
    void save_picture(const QString& name, const QPixmap& picture);

    // Save as...: asks where (the Save dialog titled `title`), writes there
    // and says how it went. The tab goes on changing behind a dialog (a run's
    // scores come in, a line goes), and what is saved is what was shown at
    // the click: `text` and `picture`, called once the place (or the title)
    // is known, own what they read and never ask the tab.
    void save_data_as(const Dialogs& dialogs, const QString& title, const QString& stem, const std::string& format,
                      const std::function<std::string()>& text);
    void save_picture_as(const Dialogs& dialogs, const QString& title, const QString& name, const QPixmap& picture);
    // save_picture_as of a graph, whose own title is asked for first,
    // starting at `graph_title`.
    void save_graph_as(const Dialogs& dialogs, const QString& title, const QString& name, const QString& graph_title,
                       const std::function<QPixmap(const QString& graph_title)>& picture);
};

}  // namespace vml::app
