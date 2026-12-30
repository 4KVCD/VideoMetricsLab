// Keep the notice in a status row. A standalone native window can impose a
// minimum width on even the shortest notice.
#pragma once

#include <QFontMetrics>
#include <QHBoxLayout>
#include <QWidget>

#include "export_indicator.h"
#include "label_widgets.h"

namespace vml::app::test_widgets {

struct StatusRow {
    QWidget host;
    ElidedLabel progress;
    ExportIndicator indicator;

    StatusRow() {
        auto* row = new QHBoxLayout(&host);
        row->setContentsMargins(0, 0, 0, 0);
        row->addWidget(&progress, 1);
        row->addWidget(&indicator);
        // Like MainWindow, set an explicit minimum so a wide notice cannot
        // prevent the next resize. Leave room for wider offscreen fonts.
        host.setMinimumWidth(480);
        host.resize(qMax(1200, 200 * indicator.fontMetrics().averageCharWidth()), 44);
        host.show();
    }
};

}  // namespace vml::app::test_widgets
