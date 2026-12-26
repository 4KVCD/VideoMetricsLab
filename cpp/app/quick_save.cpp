#include "quick_save.h"

#include <QAbstractScrollArea>
#include <QContextMenuEvent>
#include <QEvent>
#include <QIconEngine>
#include <QKeyEvent>
#include <QMouseEvent>
#include <QStringList>
#include <QStylePainter>
#include <QImage>
#include <QPointer>
#include <QMenu>
#include <QPainter>
#include <QPainterPath>
#include <QStyle>
#include <QStyleOptionButton>

#include <algorithm>
#include <memory>

#include "drawn_icon.h"
#include "file_writes.h"
#include "i18n.h"
#include "vml/export_csv.h"
#include "vml/settings.h"
#include "window_helpers.h"

namespace vml::app {

std::vector<std::string> quick_formats(const Settings& settings) {
    std::vector<std::string> formats;
    for (const std::string& key : export_format_keys()) {
        if (std::find(settings.quick_save_formats.begin(), settings.quick_save_formats.end(), key) !=
            settings.quick_save_formats.end()) {
            formats.push_back(key);
        }
    }
    return formats;
}

QString formats_text(const std::vector<std::string>& formats) {
    QStringList names;
    for (const std::string& format : formats) {
        names.append(QString::fromStdString(format).toUpper());
    }
    if (names.size() == 2) {
        return app::tr("{first} and {second}", {{"first", names[0]}, {"second", names[1]}});
    }
    return names.join(QStringLiteral(", "));
}

QString no_format_text() {
    return app::tr("Nothing to save: no format is checked in Settings > Storage > Quick saves.");
}

QString nothing_shown_text() { return app::tr("Nothing to save yet: this card shows nothing."); }

void not_exported(QWidget* view) { view->setProperty("vmlNotExported", true); }

bool is_not_exported(const QWidget* view) { return view->property("vmlNotExported").toBool(); }

std::vector<QuickFile> data_files(const QString& stem, const std::vector<std::string>& formats,
                                  const std::function<std::string(const std::string& format)>& text) {
    std::vector<QuickFile> files;
    for (const std::string& format : formats) {
        files.push_back({suggested_file_name(stem, "." + QString::fromStdString(format)),
                         [made = text(format)](const QString& path) { return write_export_file(path, made); }});
    }
    return files;
}

QuickFile image_file(const QString& name, const std::function<QPixmap()>& image) {
    // Convert to QImage on the UI thread since QPixmap is not thread-safe.
    return {name, [picture = image().toImage()](const QString& path) { return write_image_file(path, picture); }};
}

QuickSaveRunner written_by(FileWrites& writes) {
    return [&writes](std::function<ExportOutcome()> save, ExportReport done) {
        auto outcome = std::make_shared<ExportOutcome>();
        writes.submit(
            QStringLiteral("quick save"), [save = std::move(save), outcome] { *outcome = save(); },
            [outcome, done = std::move(done)](const QString& error) {
                if (!error.isEmpty()) {
                    outcome->error = tr_message(error);
                    outcome->details = outcome->error;
                }
                done(*outcome);
            });
    };
}

void QuickSaves::save(const QString& into, std::vector<QuickFile> files, const ExportReport& done) const {
    if (files.empty()) {
        return;
    }
    std::function<ExportOutcome()> write = [into, files = std::move(files)] { return save_quick(into, files); };
    const ExportReport report = [done](const ExportOutcome& outcome) { report_to(done, outcome); };
    if (background) {
        background(std::move(write), report);
    } else {
        report(write());
    }
}

void QuickSaves::save_in_export_folder(std::vector<QuickFile> files, const ExportReport& done) const {
    save(export_folder(), std::move(files), done);
}

QString quick_save_tooltip(const QString& what, const std::vector<std::string>& formats) {
    const QString saves =
        formats.empty()
            ? app::tr("Save {what} in the export folder.", {{"what", what}})
            : app::tr("Save {what}, as {formats}, in the export folder.", {{"what", what}, {"formats", formats_text(formats)}});
    return saves + QStringLiteral("\n") + app::tr("Arrow: Save as...");
}

std::vector<QString> quick_save_paths(const QString& folder, const std::vector<QString>& names,
                                      std::set<std::filesystem::path>& reserved) {
    std::vector<std::string> wanted;
    for (const QString& name : names) {
        wanted.push_back(name.toStdString());
    }
    std::vector<QString> paths;
    for (const std::filesystem::path& path : unique_output_names(path_of(folder), wanted, reserved)) {
        paths.push_back(text_of(path));
    }
    return paths;
}

ExportOutcome save_quick(const QString& folder, const std::vector<QuickFile>& files) {
    ExportOutcome outcome;
    if (files.empty()) {
        return outcome;
    }
    std::error_code ignored;
    std::filesystem::create_directories(path_of(folder), ignored);  // Recreate if deleted since chosen.
    std::vector<QString> names;
    for (const QuickFile& file : files) {
        names.push_back(file.name);
    }
    std::set<std::filesystem::path> reserved;
    const std::vector<QString> paths = quick_save_paths(folder, names, reserved);
    for (std::size_t index = 0; index < files.size(); ++index) {
        const QString error = files[index].write(paths[index]);
        if (!error.isEmpty()) {
            outcome.error = error;
            outcome.details = error;
            return outcome;
        }
        outcome.files.append(paths[index]);
    }
    return outcome;
}

// ----------------------------------------------------------- Export button icon

namespace {

// Configure `painter` with antialiased round strokes in `button`'s text colour.
QColor use_button_ink(QPainter* painter, const QWidget* button, QIcon::Mode mode, const QRect& rect) {
    const QPalette colors = button != nullptr ? button->palette() : QPalette();
    const QColor ink =
        colors.color(mode == QIcon::Disabled ? QPalette::Disabled : QPalette::Active, QPalette::ButtonText);
    painter->setRenderHint(QPainter::Antialiasing);
    QPen pen(ink, std::max<qreal>(1.3, rect.height() / 11.0));
    pen.setCapStyle(Qt::RoundCap);
    pen.setJoinStyle(Qt::RoundJoin);
    painter->setPen(pen);
    painter->setBrush(Qt::NoBrush);
    return ink;
}

class ExportIconEngine : public DrawnIconEngine {
public:
    explicit ExportIconEngine(QWidget* button) : button_(button) {}

    void paint(QPainter* painter, const QRect& rect, QIcon::Mode mode, QIcon::State) override {
        painter->save();
        use_button_ink(painter, button_, mode, rect);
        // Square glyph on the left of `rect`; remaining width pads before label text.
        const QRectF box = QRectF(rect.left(), rect.top(), rect.height(), rect.height()).adjusted(1.5, 1.0, -1.5, -1.5);
        // Open-top tray.
        const qreal tray = box.top() + box.height() * 0.62;
        QPainterPath outline;
        outline.moveTo(box.left(), tray);
        outline.lineTo(box.left(), box.bottom());
        outline.lineTo(box.right(), box.bottom());
        outline.lineTo(box.right(), tray);
        painter->drawPath(outline);
        // Upward arrow rising out of the tray.
        const qreal middle = box.center().x();
        const qreal head = box.width() * 0.3;
        painter->drawLine(QPointF(middle, box.top()), QPointF(middle, box.top() + box.height() * 0.76));
        QPainterPath arrow;
        arrow.moveTo(middle - head, box.top() + head);
        arrow.lineTo(middle, box.top());
        arrow.lineTo(middle + head, box.top() + head);
        painter->drawPath(arrow);
        painter->restore();
    }

    QIconEngine* clone() const override { return new ExportIconEngine(button_); }

private:
    QPointer<QWidget> button_;
};

}  // namespace

QIcon export_icon(QWidget* button) { return QIcon(new ExportIconEngine(button)); }

// ------------------------------------------------------------------ SaveButton

namespace {

// Vector glyph for SaveButton: landscape frame for images, table grid for data (#261).
class SaveGlyphEngine : public DrawnIconEngine {
public:
    SaveGlyphEngine(QWidget* button, SaveKind kind) : button_(button), kind_(kind) {}

    void paint(QPainter* painter, const QRect& rect, QIcon::Mode mode, QIcon::State) override {
        painter->save();
        const QColor ink = use_button_ink(painter, button_, mode, rect);
        const QRectF box = QRectF(rect.left(), rect.top(), rect.height(), rect.height()).adjusted(1.5, 2.0, -1.5, -2.0);
        painter->drawRoundedRect(box, 1.5, 1.5);
        if (kind_ == SaveKind::picture) {
            // Filled hills + sun (an outlined hill looked like a line chart at 16 px).
            QPainterPath hills;
            hills.moveTo(box.left(), box.bottom());
            hills.lineTo(box.left(), box.bottom() - box.height() * 0.12);
            hills.lineTo(box.left() + box.width() * 0.36, box.top() + box.height() * 0.45);
            hills.lineTo(box.left() + box.width() * 0.6, box.top() + box.height() * 0.72);
            hills.lineTo(box.left() + box.width() * 0.74, box.top() + box.height() * 0.58);
            hills.lineTo(box.right(), box.bottom() - box.height() * 0.15);
            hills.lineTo(box.right(), box.bottom());
            hills.closeSubpath();
            painter->setBrush(ink);
            painter->drawPath(hills);
            painter->setPen(Qt::NoPen);
            painter->drawEllipse(QPointF(box.left() + box.width() * 0.7, box.top() + box.height() * 0.28),
                                 box.width() * 0.13, box.width() * 0.13);
        } else {
            const qreal heading = box.top() + box.height() * 0.33;
            painter->drawLine(QPointF(box.left(), heading), QPointF(box.right(), heading));
            const qreal row = box.top() + box.height() * 0.66;
            painter->drawLine(QPointF(box.left(), row), QPointF(box.right(), row));
            const qreal column = box.left() + box.width() * 0.4;
            painter->drawLine(QPointF(column, heading), QPointF(column, box.bottom()));
        }
        painter->restore();
    }

    QIconEngine* clone() const override { return new SaveGlyphEngine(button_, kind_); }

private:
    QPointer<QWidget> button_;
    SaveKind kind_;
};

}  // namespace

SaveButton::SaveButton(const QString& label, SaveKind kind, QWidget* parent) : QPushButton(parent), kind_(kind) {
    setFocusPolicy(Qt::TabFocus);
    setText(label);
    setIcon(QIcon(new SaveGlyphEngine(this, kind)));
    setIconSize(QSize(20, 16));  // 16x16 glyph plus 4px gap before text.
    setSizePolicy(QSizePolicy::Preferred, QSizePolicy::Fixed);
    setAccessibleName(label);
    connect(this, &QPushButton::clicked, this, [this] {
        refresh();  // Re-check availability right before saving.
        if (isEnabled() && save) {
            save();
        }
    });
}

void SaveButton::refresh() {
    const QString why = why_not ? why_not() : QString();
    setEnabled(why.isEmpty());
    setToolTip(!why.isEmpty() ? why : describe ? describe() : QString());
    setAccessibleDescription(summary());
}

QString SaveButton::summary() const {
    const QString why = why_not ? why_not() : QString();
    const QString text = !why.isEmpty() ? why : describe ? describe() : QString();
    return text.section(QLatin1Char('\n'), 0, 0);
}

int SaveButton::arrow_width() const { return save_as ? fontMetrics().height() + 4 : 0; }

QRect SaveButton::arrow_rect() const {
    return {isRightToLeft() ? 0 : width() - arrow_width(), 0, arrow_width(), height()};
}

QRect SaveButton::label_rect() const {
    return {isRightToLeft() ? arrow_width() : 0, 0, width() - arrow_width(), height()};
}

QSize SaveButton::sizeHint() const {
    const QSize words = QPushButton::sizeHint();
    return {words.width() + arrow_width(), words.height()};
}

QSize SaveButton::minimumSizeHint() const {
    return {glyph_only_width + arrow_width(), sizeHint().height()};
}

bool SaveButton::shows_words() const {
    // Give up side padding before collapsing to glyph-only mode.
    return width() >= sizeHint().width() - padding_given_up;
}

bool SaveButton::event(QEvent* event) {
    // Refresh on hover/tooltip/show (works even while disabled).
    if (event->type() == QEvent::Enter || event->type() == QEvent::ToolTip || event->type() == QEvent::Show) {
        refresh();
    }
    return QPushButton::event(event);
}

void SaveButton::open_menu() {
    if (!save_as || !isEnabled()) {
        return;
    }
    QMenu menu(this);
    menu.setToolTipsVisible(true);
    save_as(menu);
    if (!menu.isEmpty()) {
        setDown(true);
        // Align menu to the button's leading edge (right edge in RTL).
        QPoint at = mapToGlobal(QPoint(0, height()));
        if (isRightToLeft()) {
            at.rx() += width() - menu.sizeHint().width();
        }
        menu.exec(at);
        setDown(false);
    }
}

void SaveButton::offer_on(QWidget* view) {
    view->setContextMenuPolicy(Qt::CustomContextMenu);
    connect(view, &QWidget::customContextMenuRequested, this, [this, view](const QPoint& at) {
        QMenu menu;
        menu.setToolTipsVisible(true);
        save_as(menu);
        if (!menu.isEmpty()) {
            const auto* scrolled = qobject_cast<const QAbstractScrollArea*>(view);
            menu.exec((scrolled != nullptr ? scrolled->viewport() : view)->mapToGlobal(at));
        }
    });
}

void SaveButton::contextMenuEvent(QContextMenuEvent* event) {
    event->accept();
    open_menu();
}

void SaveButton::mousePressEvent(QMouseEvent* event) {
    // Open Save as... on press in the arrow region (matching menu buttons).
    if (event->button() == Qt::LeftButton && arrow_rect().contains(event->position().toPoint())) {
        event->accept();
        open_menu();
        return;
    }
    QPushButton::mousePressEvent(event);
}

void SaveButton::keyPressEvent(QKeyEvent* event) {
    // Support Alt+Down (context menu key and Shift+F10 hit contextMenuEvent).
    if (event->key() == Qt::Key_Down && (event->modifiers() & Qt::AltModifier)) {
        open_menu();
        return;
    }
    QPushButton::keyPressEvent(event);
}

void SaveButton::paintEvent(QPaintEvent* /*event*/) {
    QStylePainter painter(this);
    QStyleOptionButton option;
    initStyleOption(&option);
    painter.drawControl(QStyle::CE_PushButtonBevel, option);
    QStyleOptionButton words = option;
    const QRect label = label_rect();
    words.rect = style()->subElementRect(QStyle::SE_PushButtonContents, &option, this) & label;
    if (shows_words() && width() < sizeHint().width()) {
        // Reclaim side padding when narrower than full sizeHint().
        words.rect = isRightToLeft() ? label.adjusted(0, 0, -4, 0) : label.adjusted(4, 0, 0, 0);
    }
    if (!shows_words()) {
        // Glyph-only fallback (tooltip and accessible name still hold the full label).
        words.text.clear();
        words.iconSize = QSize(16, 16);
        words.rect = label;
    }
    painter.drawControl(QStyle::CE_PushButtonLabel, words);
    if (!save_as) {
        return;  // No dropdown arrow without Save as... actions.
    }
    const QColor ink = palette().color(isEnabled() ? QPalette::Active : QPalette::Disabled, QPalette::ButtonText);
    painter.setRenderHint(QPainter::Antialiasing);
    const QRect arrow = arrow_rect();
    QColor line = ink;
    line.setAlphaF(0.35F);
    painter.setPen(QPen(line, 1));
    const qreal divider = isRightToLeft() ? arrow.right() + 0.5 : arrow.left() + 0.5;
    painter.drawLine(QPointF(divider, arrow.top() + 6), QPointF(divider, arrow.bottom() - 5));
    QPen chevron(ink, 1.4);
    chevron.setCapStyle(Qt::RoundCap);
    chevron.setJoinStyle(Qt::RoundJoin);
    painter.setPen(chevron);
    const QPointF middle(arrow.center().x() + (isRightToLeft() ? -1.0 : 1.0), arrow.center().y() + 1.0);
    QPainterPath path;
    path.moveTo(middle + QPointF(-3.5, -1.75));
    path.lineTo(middle + QPointF(0, 1.75));
    path.lineTo(middle + QPointF(3.5, -1.75));
    painter.drawPath(path);
}

}  // namespace vml::app
