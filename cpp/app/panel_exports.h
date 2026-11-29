// What a tab that saves charts and data asks of the window (docs/ARCHITECTURE.md,
// "Exports"): Metric Graphs, Worst Frames, Bitrate Viewer and BD-rate are
// given one in their constructor, the window's (MainWindow::ChartExports).
// A tab asks only what it uses.
#pragma once

#include <QString>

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
};

}  // namespace vml::app
