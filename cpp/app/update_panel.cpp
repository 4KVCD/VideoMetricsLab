#include "update_panel.h"

#include <QFrame>
#include <QHBoxLayout>
#include <QLabel>
#include <QPushButton>
#include <QScrollArea>
#include <QVBoxLayout>

#include <algorithm>
#include <string>
#include <vector>

#include "app_dialog.h"
#include "i18n.h"
#include "label_widgets.h"
#include "theme.h"
#include "vml/python_text.h"

namespace vml::app {

namespace {

// Always plain text so GitHub release notes are never interpreted as HTML.
QLabel* wrapped_label(const QString& text) {
    auto* label = new QLabel(text);
    label->setTextFormat(Qt::PlainText);
    label->setWordWrap(true);
    return label;
}

QLabel* title_label(const QString& text) {
    auto* label = new QLabel(text);
    label->setTextFormat(Qt::PlainText);
    theme::set_role(label, "title");
    return label;
}

// Selectable plain-text label for release notes.
QLabel* notes_label(const std::string& notes) {
    QLabel* label = wrapped_label(QString::fromStdString(notes));
    label->setTextInteractionFlags(Qt::TextSelectableByMouse | Qt::TextSelectableByKeyboard);
    return label;
}

// Panel width bounds in average characters.
constexpr int narrowest = 72;
constexpr int widest = 80;

// Wraps `notes` in a borderless, height-capped QScrollArea.
QScrollArea* scrolled(QWidget* notes) {
    notes->setObjectName(QStringLiteral("updateNotes"));
    auto* scroll = new QScrollArea;
    scroll->setWidget(notes);
    scroll->setWidgetResizable(true);
    // Inherit the panel's card background instead of QScrollArea's window fill.
    scroll->viewport()->setAutoFillBackground(false);
    notes->setAutoFillBackground(false);
    scroll->setFrameShape(QFrame::NoFrame);
    // Cap height to actual wrapped height (up to 14 lines) so short notes do
    // not leave blank space below them.
    const int room = notes->fontMetrics().averageCharWidth() * (narrowest - 8);
    const int whole = notes->hasHeightForWidth() ? notes->heightForWidth(room) : notes->sizeHint().height();
    scroll->setMaximumHeight(std::min(notes->fontMetrics().height() * 14, whole));
    return scroll;
}

// Builds the layout for a normal update (version headline + release notes).
void add_available(QVBoxLayout* layout, const UpdatePanelText& text) {
    const Release& release = text.advice.offered();
    layout->addWidget(title_label(update_heading(text.advice.kind)));
    QLabel* headline = wrapped_label(
        app::tr("{app} {version} is available. You have {current}.",
                {{"app", "VideoMetricsLab"}, {"version", release.version}, {"current", text.advice.current}}));
    theme::style(headline, "font-weight: 600;");
    layout->addWidget(headline);
    QLabel* keeps = wrapped_label(text.keeps);
    theme::set_role(keeps, "hint");
    layout->addWidget(keeps);
    if (!python_strip(release.notes).empty()) {
        layout->addWidget(scrolled(notes_label(release.notes)), 1);
    }
}

// Lists each missed release (newest first) with its first paragraph.
QWidget* missed_releases(const std::vector<Release>& missed) {
    auto* list = new QWidget;
    auto* layout = new QVBoxLayout(list);
    layout->setContentsMargins(0, 0, 0, 0);
    layout->setSpacing(theme::scaled(2));
    for (const Release& release : missed) {
        if (layout->count() > 0) {
            layout->addSpacing(theme::scaled(8));
        }
        layout->addWidget(title_label(QString::fromStdString(release.version)));
        if (const std::string brought = first_paragraph(release.notes); !brought.empty()) {
            layout->addWidget(notes_label(brought));
        }
    }
    layout->addStretch(1);
    return list;
}

// Builds the layout for a recommended or important update.
void add_recommended_or_important(QVBoxLayout* layout, const UpdatePanelText& text) {
    const bool important = text.advice.kind == UpdateKind::important;
    auto* heading = new QHBoxLayout;
    heading->addWidget(new WarningGlyph(important ? MessageKind::danger : MessageKind::warning));
    heading->addWidget(title_label(update_heading(text.advice.kind)), 1);
    layout->addLayout(heading);
    QLabel* reason = wrapped_label(update_reason(text.advice));
    // Scope stylesheet by object name so it does not cascade to child tooltips.
    reason->setObjectName(QStringLiteral("updateReason"));
    theme::style(reason, important ? "#updateReason { color: {failed}; font-weight: 600; "
                                     "border: 1px solid {error_border}; padding: 6px; }"
                                   : "#updateReason { background: {banner_background}; color: {banner_text}; "
                                     "border: 1px solid {banner_border}; padding: 6px; }");
    layout->addWidget(reason);
    if (!important) {
        layout->addWidget(wrapped_label(app::tr("Newer versions are faster and fix many bugs.")));
    }
    QLabel* keeps = wrapped_label(text.keeps);
    theme::set_role(keeps, "hint");
    layout->addWidget(keeps);
    layout->addWidget(title_label(app::tr("What you've missed")));
    layout->addWidget(scrolled(missed_releases(text.advice.missed)), 1);
}

}  // namespace

QString update_heading(UpdateKind kind) {
    switch (kind) {
    case UpdateKind::recommended:
        return app::tr("Update recommended");
    case UpdateKind::important:
        return app::tr("Important update");
    case UpdateKind::normal:
        break;
    }
    return app::tr("Update available");
}

QString update_reason(const UpdateAdvice& advice) {
    if (advice.kind == UpdateKind::important) {
        return advice.fixed_in == advice.offered().version
                   ? app::tr("Version {version} fixes an important bug in your version {current}. Update now.",
                             {{"version", advice.fixed_in}, {"current", advice.current}})
                   : app::tr("Your version {current} has an important bug, fixed since {fixed_in}. Update now to "
                             "{version}, the latest.",
                             {{"current", advice.current},
                              {"fixed_in", advice.fixed_in},
                              {"version", advice.offered().version}});
    }
    return ntr("Your version {current} is {count} version behind. The latest is {version}.",
               "Your version {current} is {count} versions behind. The latest is {version}.",
               static_cast<long long>(advice.missed.size()),
               {{"current", advice.current}, {"version", advice.offered().version}});
}

QPushButton* fill_update_panel(QFrame* panel, const UpdatePanelText& text, const UpdatePanelActions& actions) {
    const bool any_other = text.advice.kind == UpdateKind::normal;
    auto* layout = new QVBoxLayout(panel);
    (any_other ? add_available : add_recommended_or_important)(layout, text);

    auto* buttons = new QHBoxLayout;
    buttons->addStretch(1);
    // Close the panel before invoking the action (e.g. opening a browser URL).
    const auto add_button = [&](const QString& label, const std::function<void()>& action) {
        auto* button = new QPushButton(label);
        QObject::connect(button, &QPushButton::clicked, panel, [panel, action] {
            panel->close();
            if (action) {
                action();
            }
        });
        buttons->addWidget(button);
        return button;
    };
    QPushButton* download =
        add_button(any_other ? app::tr("Download")
                             : app::tr("Download {version}", {{"version", text.advice.offered().version}}),
                   actions.download);
    theme::set_role(download, "primary");
    if (any_other) {
        add_button(app::tr("Skip this version"), actions.skip);
    }
    add_button(app::tr("Later"), {});
    layout->addLayout(buttons);

    panel->setMinimumWidth(panel->fontMetrics().averageCharWidth() * narrowest);
    panel->setMaximumWidth(panel->fontMetrics().averageCharWidth() * widest);
    return download;
}

}  // namespace vml::app
