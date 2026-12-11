#include "title_buttons.h"

#include <QAction>
#include <QActionGroup>
#include <QBrush>
#include <QEvent>
#include <QFont>
#include <QFontDatabase>
#include <QHBoxLayout>
#include <QList>
#include <QMenu>
#include <QPainter>
#include <QPainterPath>
#include <QPalette>
#include <QRect>
#include <QRectF>
#include <QSize>
#include <QStyle>
#include <QStyleOptionToolButton>
#include <QStylePainter>
#include <QToolButton>
#include <QVariant>

#include <algorithm>
#include <optional>

#include "app_dialog.h"
#include "i18n.h"
#include "progress_panel.h"
#include "theme.h"
#include "update_panel.h"

namespace vml::app {

QString glyph_font() {
#ifdef _WIN32
    static const QString family = QFontDatabase::hasFamily(QStringLiteral("Segoe Fluent Icons"))
                                      ? QStringLiteral("Segoe Fluent Icons")
                                      : QStringLiteral("Segoe MDL2 Assets");
    return family;
#else
    return {};
#endif
}

QColor faded(QColor colour, double alpha) {
    colour.setAlphaF(static_cast<float>(alpha));
    return colour;
}

namespace {

// The progress button: its text, and under it a thin bar of how far the
// run has got, in the accent, or both in the error colour or muted. Its
// details are in its panel (ProgressPanel).
class ProgressButton : public QToolButton {
public:
    double fraction = 0.0;
    TitleButtons::Progress::Tone tone = TitleButtons::Progress::Tone::normal;

protected:
    void paintEvent(QPaintEvent*) override {
        // QToolButton's own, its text in the tone's colour.
        const std::optional<QColor> colour = tone_colour();
        QStylePainter painter(this);
        QStyleOptionToolButton option;
        initStyleOption(&option);
        if (colour) {
            for (const QPalette::ColorRole role : {QPalette::ButtonText, QPalette::WindowText, QPalette::Text}) {
                option.palette.setColor(role, *colour);
            }
        }
        painter.drawComplexControl(QStyle::CC_ToolButton, option);
        const QRect track(6, height() - 4, width() - 12, 2);
        painter.fillRect(track, faded(palette().windowText().color(), 0.15));
        painter.fillRect(QRect(track.left(), track.top(), static_cast<int>(track.width() * fraction), 2),
                         colour ? QBrush(*colour) : palette().highlight());
    }

private:
    std::optional<QColor> tone_colour() const {
        switch (tone) {
        case TitleButtons::Progress::Tone::error:
            return theme::color("failed");
        case TitleButtons::Progress::Tone::muted:
            return theme::color("muted");
        case TitleButtons::Progress::Tone::normal:
            break;
        }
        return std::nullopt;
    }
};

// The update's badge: its text on a pill in the accent, or, after the warning
// sign, in the warning banner's yellow (a recommended update) or the error
// colour (an important one).
class BadgeButton : public QToolButton {
public:
    UpdateKind kind = UpdateKind::normal;

    QSize sizeHint() const override {
        return QSize(2 * side_room + sign_room() + fontMetrics().horizontalAdvance(text()), theme::scaled(30));
    }

protected:
    void paintEvent(QPaintEvent*) override {
        QPainter painter(this);
        painter.setRenderHint(QPainter::Antialiasing);
        QColor fill = fill_colour();
        if (underMouse()) {
            fill = fill.lighter(112);
        }
        const QColor ink = kind == UpdateKind::recommended ? theme::color("banner_text") : theme::text_on(fill);
        const QRectF pill = QRectF(rect()).adjusted(2, 5, -2, -5);
        QPainterPath path;
        path.addRoundedRect(pill, pill.height() / 2, pill.height() / 2);
        painter.fillPath(path, fill);
        if (kind == UpdateKind::recommended) {
            painter.strokePath(path, theme::color("banner_border"));  // all a contrast theme's pill is seen by
        }
        const QRect inside = rect().adjusted(side_room, 0, -side_room, 0);
        if (sign_room() > 0) {
            const int side = sign_side();
            const QRect sign(inside.left(), (height() - side) / 2, side, side);
            painter.drawPixmap(QStyle::visualRect(layoutDirection(), rect(), sign),
                               message_icon(MessageKind::warning, side, devicePixelRatioF(), ink));
        }
        painter.setPen(ink);
        painter.drawText(QStyle::visualRect(layoutDirection(), rect(), inside.adjusted(sign_room(), 0, 0, 0)),
                         Qt::AlignCenter, text());
    }

private:
    static constexpr int side_room = 12;  // beside the text, at each end

    QColor fill_colour() const {
        switch (kind) {
        case UpdateKind::recommended:
            return theme::color("banner_background");
        case UpdateKind::important:
            return theme::color("error_border");
        case UpdateKind::normal:
            break;
        }
        return palette().highlight().color();
    }
    int sign_side() const { return fontMetrics().height(); }
    // The warning sign and the gap after it.
    int sign_room() const { return kind == UpdateKind::normal ? 0 : sign_side() + 4; }
};

}  // namespace

TitleButtons::TitleButtons(QWidget* parent) : QWidget(parent) {
    auto* row = new QHBoxLayout(this);
    row->setContentsMargins(0, 0, 0, 0);
    row->setSpacing(4);

    auto* progress = new ProgressButton;
    progress_ = progress;
    progress_->setAutoRaise(true);
    progress_->setCursor(Qt::PointingHandCursor);
    progress_panel_ = new ProgressPanel(progress_);
    progress_panel_->opening = [this] { emit progress_panel_opening(); };
    connect(progress_, &QToolButton::clicked, this, &TitleButtons::progress_clicked);
    row->addWidget(progress_);

    update_ = new BadgeButton;
    update_->setCursor(Qt::PointingHandCursor);
    update_->setVisible(false);
    connect(update_, &QToolButton::clicked, this, &TitleButtons::update_clicked);
    row->addWidget(update_);

    theme_ = new QToolButton;
    theme_->setAutoRaise(true);
    theme_->setPopupMode(QToolButton::InstantPopup);
    theme_->setToolTip(app::tr("Theme"));
    theme_->setAccessibleName(app::tr("Theme"));
    if (glyph_font().isEmpty()) {
        theme_->setText(QStringLiteral("\u25D0"));  // a circle half dark
    } else {
        size_glyphs();
        theme_->setText(QStringLiteral("\uE790"));  // Color
    }
    // No arrow: the button is its glyph alone.
    theme_->setStyleSheet(QStringLiteral("QToolButton::menu-indicator { image: none; width: 0; }"));
    theme_menu_ = new QMenu(theme_);
    modes_ = new QActionGroup(theme_menu_);
    for (const auto& [name, value] : theme::theme_choices()) {  // Settings > Appearance's
        QAction* action = theme_menu_->addAction(name);
        action->setCheckable(true);
        action->setData(value);
        modes_->addAction(action);
        connect(action, &QAction::triggered, this, [this, value] {
            if (value != theme_value_) {
                emit theme_chosen(value);
            }
        });
    }
    // Below them, Settings > Appearance's looks, ticked as the themes are (no
    // swatch: a checkable item's icon takes the place of its tick).
    theme_menu_->addSeparator();
    for (const bool dark : {false, true}) {
        QMenu* looks = theme_menu_->addMenu(dark ? app::tr("Dark look") : app::tr("Light look"));
        QActionGroup*& group = dark ? dark_looks_ : light_looks_;
        group = new QActionGroup(looks);
        for (const auto& [name, value] : theme::look_choices(dark)) {
            QAction* action = looks->addAction(name);
            action->setCheckable(true);
            action->setData(value);
            group->addAction(action);
            connect(action, &QAction::triggered, this, [this, dark, value] { emit look_chosen(dark, value); });
        }
    }
    // The theme ticked is the one saved when the menu opens: Settings may
    // have changed it meanwhile without changing the colours (the system's
    // and the one it is now), which no palette change would tell.
    connect(theme_menu_, &QMenu::aboutToShow, this, &TitleButtons::theme_menu_opening);
    theme_->setMenu(theme_menu_);
    row->addWidget(theme_);
}

void TitleButtons::size_glyphs() {
    if (!glyph_font().isEmpty()) {
        QFont font(glyph_font());
        font.setPixelSize(theme::scaled(14));
        theme_->setFont(font);
    }
}

void TitleButtons::changeEvent(QEvent* event) {
    if (event->type() == QEvent::FontChange) {  // a new text size: the glyph's too
        size_glyphs();
        for (QWidget* button : findChildren<QToolButton*>()) {
            button->updateGeometry();
        }
    }
    QWidget::changeEvent(event);
}

void TitleButtons::set_progress(const Progress& progress) {
    auto* button = static_cast<ProgressButton*>(progress_);
    if (progress_->text() != progress.text) {
        progress_->setText(progress.text);
    }
    const QString name = app::tr("Progress of the metrics being calculated: {state}", {{"state", progress.state}});
    if (progress_->accessibleName() != name) {
        progress_->setAccessibleName(name);  // a change is announced: only when there is one
    }
    if (progress_panel_->accessibleName() != name) {
        progress_panel_->setAccessibleName(name);
    }
    progress_panel_->set_text(progress.details);  // drawn at once while it is open, sized to it
    const double fraction = std::clamp(progress.fraction, 0.0, 1.0);
    if (button->fraction != fraction || button->tone != progress.tone) {
        button->fraction = fraction;
        button->tone = progress.tone;
        button->update();
    }
}

void TitleButtons::set_update(const QString& version, UpdateKind kind) {
    update_->setVisible(!version.isEmpty());
    if (version.isEmpty()) {
        return;
    }
    static_cast<BadgeButton*>(update_)->kind = kind;
    update_->setText(kind == UpdateKind::normal ? app::tr("Update to {version}", {{"version", version}})
                                                : update_heading(kind));
    update_->setToolTip(app::tr("{app} {version} is available. Click for what's new and the download.",
                                {{"app", "VideoMetricsLab"}, {"version", version}}));
    update_->updateGeometry();
    update_->update();
}

void TitleButtons::set_theme(const QString& theme, const QString& light_look, const QString& dark_look) {
    theme_value_ = theme;
    // Each group's match ticked; an unknown setting, its first (the
    // system's, Light's or Dark's own look).
    const auto tick = [](QActionGroup* group, const QString& value) {
        const QList<QAction*> actions = group->actions();
        const auto match = std::find_if(actions.begin(), actions.end(),
                                        [&value](const QAction* action) { return action->data().toString() == value; });
        (match != actions.end() ? *match : actions.front())->setChecked(true);
    };
    tick(modes_, theme);
    tick(light_looks_, light_look);
    tick(dark_looks_, dark_look);
}

QWidget* TitleButtons::progress_button() const { return progress_; }
ProgressPanel* TitleButtons::progress_panel() const { return progress_panel_; }
QWidget* TitleButtons::update_button() const { return update_; }

}  // namespace vml::app
