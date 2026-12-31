// Small inline UI helpers shared across settings_*.cpp translation units.
#pragma once

#include <QDesktopServices>
#include <QHBoxLayout>
#include <QLabel>
#include <QString>
#include <QUrl>
#include <QWidget>

#include <filesystem>
#include <initializer_list>
#include <string>

#include "window_helpers.h"

namespace vml::app::settings_parts {

inline QString text_of(const std::string& text) { return QString::fromStdString(text); }

inline QHBoxLayout* control_row(const QString& label, std::initializer_list<QWidget*> controls) {
    auto* row = new QHBoxLayout;
    row->addWidget(new QLabel(label));
    for (QWidget* control : controls) row->addWidget(control);
    row->addStretch(1);
    return row;
}

// Shows `folder` in the system's file manager, made first if it is not there yet.
inline void open_folder(const std::filesystem::path& folder) {
    std::error_code ignored;
    std::filesystem::create_directories(folder, ignored);
    QDesktopServices::openUrl(QUrl::fromLocalFile(app::text_of(folder)));
}

}  // namespace vml::app::settings_parts
