// Content builder for the update popup panel and auto-opened UpdateNotice
// (update_offer.h). Normal updates show latest release notes with Download,
// Skip this version, and Later; recommended/important updates show a colored
// reason banner, summaries of all missed releases, Download, and Later.
#pragma once

#include <QString>

#include <functional>

#include "vml/update_check.h"

class QFrame;
class QPushButton;

namespace vml::app {

struct UpdatePanelText {
    UpdateAdvice advice;
    QString keeps;  // reassurance that saved scores and settings are stored separately
};

// Callbacks invoked after a panel button closes the panel (Later only closes).
struct UpdatePanelActions {
    std::function<void()> download;
    std::function<void()> skip;
};

// Translated heading ("Update available", "Update recommended", or "Important update").
QString update_heading(UpdateKind kind);

// Translated explanation of why an update is recommended or important.
QString update_reason(const UpdateAdvice& advice);

// Populates an empty `panel` QFrame and returns its Download button for focus.
QPushButton* fill_update_panel(QFrame* panel, const UpdatePanelText& text, const UpdatePanelActions& actions);

}  // namespace vml::app
