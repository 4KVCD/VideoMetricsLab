// What the update offered says, and its buttons: the contents of the panel
// the update's badge opens, and of the notice that opens by itself
// (update_offer.h). An update as any other: what the newest version brings
// (its notes), Download, Skip this version and Later. One recommended or
// important (UpdateKind): the reason, in yellow or red, what each release
// since this version brought, Download and Later.
#pragma once

#include <QString>

#include <functional>

#include "vml/update_check.h"

class QFrame;
class QPushButton;

namespace vml::app {

struct UpdatePanelText {
    UpdateAdvice advice;
    QString keeps;  // that updating keeps the saved results and settings, and where they are
};

// What its buttons do, once they have closed the panel; Later does no more.
struct UpdatePanelActions {
    std::function<void()> download;
    std::function<void()> skip;
};

// "Update available", "Update recommended" or "Important update": the panel's
// heading, and its name to a screen reader.
QString update_heading(UpdateKind kind);

// Why a recommended or important update is one: how far behind this version
// is, or which release fixed its bug.
QString update_reason(const UpdateAdvice& advice);

// Fills `panel`, a frame with no layout yet, whose close() its buttons call.
// Returns its Download button, for a panel that takes the focus.
QPushButton* fill_update_panel(QFrame* panel, const UpdatePanelText& text, const UpdatePanelActions& actions);

}  // namespace vml::app
