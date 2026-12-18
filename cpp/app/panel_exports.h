// Host interface injected into tabs that export charts/data (Metric Graphs,
// Worst Frames, Bitrate Viewer, BD-rate; see docs/ARCHITECTURE.md).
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

    // Current exported-graph colour scheme (Settings > Exported graphs).
    virtual theme::ChartColours export_colours() const = 0;
    // Report export result on the window's status indicator.
    virtual void report_export(const ExportOutcome& outcome) = 0;
    // Current export folder and quick-save format selections.
    virtual QuickSaves quick_saves() const = 0;
    // Report a failure on the status indicator with optional details tooltip.
    virtual void notify_failed(const QString& line, const QString& details) = 0;

    ExportReport reporter() {
        return [this](const ExportOutcome& outcome) { report_export(outcome); };
    }

    // Wire a data SaveButton's enabled/tooltip callbacks for `what`.
    void describe_data_save(SaveButton& button, const QString& what, const std::function<bool()>& shown) const;
    // Quick-save data (in each enabled format) or a PNG into the export folder.
    void save_data(const QString& stem, const std::function<std::string(const std::string& format)>& text);
    void save_picture(const QString& name, const QPixmap& picture);

    // Prompt for a destination and save data/image. Callbacks must capture a
    // snapshot of the data at click time since the tab can change while the
    // Save dialog is open.
    void save_data_as(const Dialogs& dialogs, const QString& title, const QString& stem, const std::string& format,
                      const std::function<std::string()>& text);
    void save_picture_as(const Dialogs& dialogs, const QString& title, const QString& name, const QPixmap& picture);
    // Prompt for a custom graph title (starting from `graph_title`), then save PNG.
    void save_graph_as(const Dialogs& dialogs, const QString& title, const QString& name, const QString& graph_title,
                       const std::function<QPixmap(const QString& graph_title)>& picture);
};

}  // namespace vml::app
