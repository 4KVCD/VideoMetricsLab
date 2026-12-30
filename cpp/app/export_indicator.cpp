#include "export_indicator.h"

#include <QAccessible>
#include <QBuffer>
#include <QByteArray>
#include <QSize>
#include <QSizePolicy>
#include <QDesktopServices>
#include <QEvent>
#include <QFileInfo>
#include <QFontMetrics>
#include <QGraphicsOpacityEffect>
#include <QHBoxLayout>
#include <QHideEvent>
#include <QImage>
#include <QLabel>
#include <QKeyEvent>
#include <QMouseEvent>
#include <QPropertyAnimation>
#include <QShowEvent>
#include <QTextDocumentFragment>
#include <QTimer>
#include <QToolTip>
#include <QtMath>
#include <QUrl>

#include <algorithm>
#include <utility>

#include "i18n.h"
#include "theme.h"
#include "widgets.h"
#include "window_helpers.h"
#include "vml/temp_files.h"

namespace vml::app {

namespace {

// How long "Saved" stays before it fades, and how long the fade takes.
constexpr int saved_shown_ms = 6000;
constexpr int fade_ms = 600;
// Max displayed width in average characters (~600 px at 100%) before eliding; full text goes in tooltip.
constexpr int shown_chars = 90;

}  // namespace

void report_to(const ExportReport& report, const ExportOutcome& outcome) {
    if (report && (!outcome.files.isEmpty() || !outcome.error.isEmpty())) {
        report(outcome);
    }
}

QString could_not_write(const QString& path) { return app::tr("Could not write {path}", {{"path", path}}); }

QString write_export_file(const QString& path, std::string_view bytes) {
    try {
        write_file_whole(path_of(path), bytes);
    } catch (const std::runtime_error&) {
        return could_not_write(path);
    }
    return {};
}

std::string image_bytes(const QImage& image, const char* format) {
    QByteArray bytes;
    QBuffer buffer(&bytes);
    buffer.open(QIODevice::WriteOnly);
    if (!image.save(&buffer, format)) {
        return {};
    }
    return bytes.toStdString();
}

QString write_image_file(const QString& path, const QImage& image) {
    const QByteArray suffix = QFileInfo(path).suffix().toLatin1();
    const std::string bytes = image_bytes(image, suffix.isEmpty() ? "PNG" : suffix.constData());
    return bytes.empty() ? could_not_write(path) : write_export_file(path, bytes);
}

ExportOutcome save_as(const QString& path, const std::function<QString(const QString&)>& write) {
    ExportOutcome outcome;
    if (path.isEmpty()) {
        return outcome;  // Cancel
    }
    outcome.error = write(path);
    outcome.details = outcome.error;
    if (outcome.error.isEmpty()) {
        outcome.files.append(path);
    }
    return outcome;
}

// ------------------------------------------------------------ the indicator

QString saved_text(const QStringList& files) {
    if (files.size() == 1) {
        return app::tr("Saved {name}", {{"name", name_of(path_of(files.front()))}});
    }
    return app::ntr("Saved {count} file", "Saved {count} files", files.size(), {{"count", files.size()}});
}

QString note_from::notification(const QString& service) { return QStringLiteral("notification: ") + service; }

QString saved_folder(const QStringList& files) {
    return files.isEmpty() ? QString() : text_of(path_of(files.front()).parent_path());
}

ExportIndicator::ExportIndicator(QWidget* parent) : QWidget(parent) {
    auto* layout = new QHBoxLayout(this);
    layout->setContentsMargins(6, 0, 6, 0);
    set_accessible_role(this, QAccessible::StatusBar);  // a status line, said as it changes (show_text)
    label_ = new QLabel;
    label_->setTextFormat(Qt::RichText);
    label_->setWordWrap(false);
    label_->setTextInteractionFlags(Qt::LinksAccessibleByMouse | Qt::LinksAccessibleByKeyboard);
    // Reached with Tab only, for its links (Enter opens one) and Esc (a
    // failure or kept note dismissed): it never takes the focus from what
    // the user is doing as it appears or is clicked.
    label_->setFocusPolicy(Qt::TabFocus);
    dismissal_ = new QTimer(this);
    dismissal_->setSingleShot(true);
    connect(dismissal_, &QTimer::timeout, this, &ExportIndicator::dismiss_failure);
    connect(label_, &QLabel::linkActivated, this, [this](const QString& link) {
        cancel_dismissal();
        if (link == QStringLiteral("open")) {
            if (open_folder) {
                open_folder(saved_folder(outcome_.files));
            }
        } else if (link == QStringLiteral("details")) {
            // The whole reason, beside the indicator: no window. The failure
            // stays shown until the indicator itself is clicked.
            if (show_details) {
                show_details(outcome_.error, outcome_.details);
            }
        }
    });
    label_->installEventFilter(this);
    layout->addWidget(label_);
    // Hidden, it keeps its height, so that the status line doesn't move as
    // it comes and goes, but not its width (sizeHint): the line on the left
    // gets all of it, not cut short beside a gap the size of the last note.
    QSizePolicy keep = sizePolicy();
    keep.setRetainSizeWhenHidden(true);
    setSizePolicy(keep);
    opacity_ = new QGraphicsOpacityEffect(this);
    opacity_->setOpacity(1.0);
    setGraphicsEffect(opacity_);
    fading_ = new QPropertyAnimation(opacity_, "opacity", this);
    fading_->setDuration(fade_ms);
    fading_->setStartValue(1.0);
    fading_->setEndValue(0.0);
    connect(fading_, &QPropertyAnimation::finished, this, [this] {
        if (state_ == State::saved || state_ == State::note) {
            go_idle();
        }
    });
    fade_timer_ = new QTimer(this);
    fade_timer_->setSingleShot(true);
    fade_timer_->setInterval(saved_shown_ms);
    connect(fade_timer_, &QTimer::timeout, this, [this] { fade(); });
    open_folder = [](const QString& folder) { QDesktopServices::openUrl(QUrl::fromLocalFile(folder)); };
    show_details = [this](const QString& error, const QString& details) {
        // Headed as the windows that said it were; it is in the log too
        // (MainWindow::report_export).
        QToolTip::showText(mapToGlobal(QPoint(0, height())),
                           app::tr("Export failed") + QStringLiteral("\n\n") + (details.isEmpty() ? error : details),
                           this);
    };
    hide();
}

void ExportIndicator::show_saving(const QString& why) {
    // A failure shown stays until clicked, or until the next export: what
    // is said is always of the latest.
    queued_outcomes_.clear();
    show_saving_state(why);
}

void ExportIndicator::resume_saving() {
    if (!failed_) {
        show_saving_state({});
    }
}

void ExportIndicator::show_saving_state(const QString& why) {
    cancel_dismissal();
    stash_kept_note();  // a kept note comes back once the save is said (go_idle)
    state_ = State::saving;
    failed_ = false;
    saving_why_ = why;
    fade_timer_->stop();
    fading_->stop();
    opacity_->setOpacity(1.0);
    show_text();
}

void ExportIndicator::show_outcome(const ExportOutcome& outcome, bool begun_before) {
    if (outcome.error.isEmpty() && outcome.files.isEmpty()) {
        if (state_ == State::saving) {  // cancelled: nothing to say
            go_idle();
        }
        return;
    }
    if (begun_before && failed_) {
        queued_outcomes_.push_back(outcome);
        return;
    }
    cancel_dismissal();
    stash_kept_note();
    fading_->stop();
    opacity_->setOpacity(1.0);
    outcome_ = outcome;
    note_from_.clear();
    note_failed_ = false;
    failed_ = !outcome.error.isEmpty();
    state_ = failed_ ? State::failed : State::saved;
    show_text();
    if (is_sticky()) {  // a failure
        fade_timer_->stop();
    } else {
        fade_timer_->start();
    }
}

void ExportIndicator::show_note(const QString& note, Note kind, const QString& details, const QString& from) {
    // Even a transient update that cannot displace a save retires its own reminder.
    if (!from.isEmpty() && stashed_note_.from == from) stashed_note_ = {};
    const bool fades = kind == Note::done || kind == Note::info;
    // The sender's own failure or kept note shown: this note is the latest
    // word on it.
    if (fades && !is_showing_from(from) && (is_sticky() || state_ == State::saving)) {
        return;  // what stays, stays until clicked; a save under way says so
    }
    cancel_dismissal();
    if (!is_showing_from(from)) {  // the sender's own is replaced for good
        stash_kept_note();
    }
    if (kind == Note::kept && stashed_note_.text == note && stashed_note_.from == from) {
        stashed_note_ = {};  // shown again: not twice
    }
    fading_->stop();
    fade_timer_->stop();
    opacity_->setOpacity(1.0);
    note_ = note;
    note_from_ = from;
    note_details_ = details;
    note_failed_ = kind == Note::failed;
    note_done_ = kind == Note::done;
    failed_ = note_failed_;
    state_ = fades ? State::note : kind == Note::kept ? State::kept_note : State::failed;
    show_text();
    if (fades) {
        fade_timer_->start();
    }
}

void ExportIndicator::dismiss_note(const QString& note) {
    if (stashed_note_.text == note) {
        stashed_note_ = {};
    }
    if (state_ == State::kept_note && note_ == note) {
        go_idle();
    }
}

void ExportIndicator::stash_kept_note() {
    if (state_ == State::kept_note) {
        stashed_note_ = {note_, note_from_};
    }
}

void ExportIndicator::go_idle() {
    cancel_dismissal();
    state_ = State::idle;  // a resumed save must not keep the dismissed reminder again
    failed_ = false;
    if (!queued_outcomes_.empty()) {
        const ExportOutcome next = queued_outcomes_.front();
        queued_outcomes_.erase(queued_outcomes_.begin());
        show_outcome(next);
        return;
    }
    if (still_saving && still_saving()) {
        show_saving_state({});
        return;
    }
    if (stashed_note_.text.isEmpty()) {
        hide();
        return;
    }
    // The kept note another line took the place of, back until clicked.
    const auto reminder = std::exchange(stashed_note_, Reminder{});
    show_note(reminder.text, Note::kept, {}, reminder.from);
}

void ExportIndicator::dismiss_from(const QString& from) {
    if (!from.isEmpty() && stashed_note_.from == from) stashed_note_ = {};
    if (is_showing_from(from)) {
        dismiss_failure();
    }
}

QString ExportIndicator::text() const { return label_->text(); }

void ExportIndicator::show_text() {
    if (state_ == State::idle) {
        hide();
        return;
    }
    const auto link = [](const QString& target, const QString& text) {
        return QStringLiteral("<a href=\"%1\" style=\"color: %2;\">%3</a>")
            .arg(target, theme::color("link").name(), text.toHtmlEscaped());
    };
    const QString dot = QStringLiteral(" &middot; ");
    // The line, its own words (a note, a saved file's name, a failure's
    // reason) passed through `fit`.
    const auto compose = [&](const std::function<QString(const QString&)>& fit) -> QString {
        switch (state_) {
        case State::idle:
            break;
        case State::saving:
            return QStringLiteral("<span style=\"color: %1;\">%2</span>")
                .arg(theme::color("muted").name(), app::tr("Saving\xE2\x80\xA6").toHtmlEscaped());
        case State::note:
        case State::kept_note:
            return state_ == State::note && note_done_
                       ? QStringLiteral("<span style=\"color: %1;\">&#x2713;</span> %2")
                             .arg(theme::color("good").name(), fit(note_).toHtmlEscaped())
                       : fit(note_).toHtmlEscaped();
        case State::saved: {
            const QString file = fit(saved_text(outcome_.files));
            const QString note = outcome_.note.isEmpty() ? QString() : dot + fit(outcome_.note).toHtmlEscaped();
            return QStringLiteral("<span style=\"color: %1;\">&#x2713;</span> %2")
                       .arg(theme::color("good").name(), file.toHtmlEscaped()) +
                   note + dot + link(QStringLiteral("open"), app::tr("Open folder"));
        }
        case State::failed:
            if (note_failed_) {  // a note's: the cross and the line, all of it in the tooltip
                return QStringLiteral("<span style=\"color: %1;\">&#x2715; %2</span>")
                    .arg(theme::color("failed").name(), fit(note_).toHtmlEscaped());
            }
            // An export's: all of its reason is in Details and the tooltip.
            return QStringLiteral("<span style=\"color: %1;\">&#x2715; <b>%2</b> %3</span>")
                       .arg(theme::color("failed").name(), app::tr("Not saved:").toHtmlEscaped(),
                            fit(outcome_.error).toHtmlEscaped()) +
                   dot + link(QStringLiteral("details"), app::tr("Details"));
        }
        return QString();
    };
    const QFontMetrics metrics = label_->fontMetrics();
    // Share one budget across the filename and optional note. Leave room for
    // progress on the left and keep translated actions (Open folder, Details) intact.
    int budget = metrics.averageCharWidth() * shown_chars;
    if (const auto* parent = parentWidget()) {
        const QString fixed = compose([](const QString&) { return QString(); });
        const auto plain = QTextDocumentFragment::fromHtml(fixed).toPlainText();
        // Preserve transient short notices in full. Combined export messages and pinned
        // kept notes take at most three fifths of the row so run progress keeps room.
        const int available = state_ == State::saved || state_ == State::failed || state_ == State::kept_note
                                  ? parent->width() * 3 / 5
                                  : parent->width() - metrics.horizontalAdvance(app::tr("Paused")) - 12;
        budget = std::min(budget, available - metrics.horizontalAdvance(plain) - 24);
    }
    budget = std::max(budget, metrics.horizontalAdvance(QStringLiteral("\xE2\x80\xA6")) * 2);
    int file_width = budget;
    if (state_ == State::saved && !outcome_.note.isEmpty()) {
        // Rounded up: QFontMetrics rounds to the nearest pixel, but elidedText()
        // compares the exact width and would cut a text given half a pixel less.
        const auto room_for = [exact = QFontMetricsF(metrics)](const QString& words) {
            return qCeil(exact.horizontalAdvance(words.simplified()));
        };
        const int name = room_for(saved_text(outcome_.files));
        const int note = room_for(outcome_.note);
        file_width = std::min(name, budget - std::min(note, budget / 2));
    }
    const QString text = compose([&, width = file_width](const QString& words) mutable {
        const auto shown = metrics.elidedText(words.simplified(), Qt::ElideRight, width);
        width = budget - file_width;  // Remaining room for the optional note.
        return shown;
    });
    const QString whole = compose([](const QString& words) { return words.simplified(); });
    const bool cut = text != whole;
    label_->setText(text);
    QString tooltip;
    switch (state_) {
    case State::idle:
        break;
    case State::saving:
        tooltip = saving_why_;
        break;
    case State::note:
        tooltip = cut ? note_ : QString();
        break;
    case State::kept_note:
        tooltip = (cut ? note_ + QStringLiteral("\n\n") : QString()) + app::tr("Click to dismiss.");
        break;
    case State::saved:
        tooltip = outcome_.files.join(QLatin1Char('\n')) +
                  (outcome_.note.isEmpty() ? QString() : QStringLiteral("\n\n") + outcome_.note);
        break;
    case State::failed:
        tooltip = note_failed_ ? (note_details_.isEmpty() ? note_ : note_details_)
                               : (outcome_.details.isEmpty() ? outcome_.error : outcome_.details);
        break;
    }
    label_->setToolTip(tooltip);
    const bool appearing = isHidden();
    show();
    // Said to a screen reader as it appears or changes, as Windows' own
    // notices are: the indicator takes no focus, so nothing else would
    // read it. Not again when only restyled (changeEvent).
    const QString said = QTextDocumentFragment::fromHtml(whole).toPlainText().simplified();
    if (appearing || said != accessibleName()) {  // the same line again, after it went, is said again
        setAccessibleName(said);
        QAccessibleAnnouncementEvent announcement(this, said);
        QAccessible::updateAccessibility(&announcement);
    }
}

void ExportIndicator::fade() {
    if (state_ == State::saved || state_ == State::note) {
        fading_->start();
    }
}

bool ExportIndicator::eventFilter(QObject* watched, QEvent* event) {
    if (watched == parentWidget() && event->type() == QEvent::Resize && state_ != State::idle) {
        show_text();
    }
    // Esc, with the focus on it, dismisses what is_sticky (is_sticky()) as a click does.
    if (watched == label_ && event->type() == QEvent::KeyPress &&
        static_cast<QKeyEvent*>(event)->key() == Qt::Key_Escape && is_sticky()) {
        dismiss_failure();
        return true;
    }
    // Only a left click begun and ended inside this same notice dismisses it.
    if (watched == label_ && (event->type() == QEvent::MouseButtonPress || event->type() == QEvent::MouseButtonRelease)) {
        const auto* mouse = static_cast<QMouseEvent*>(event);
        if (mouse->button() == Qt::LeftButton) {
            const bool inside = is_sticky() && label_->rect().contains(mouse->position().toPoint());
            if (event->type() == QEvent::MouseButtonPress) {
                pressed_ = inside;
            } else if (std::exchange(pressed_, false) && inside) {
                dismissal_->start(0);  // linkActivated can cancel this before the next event loop
            }
        }
    }
    return QWidget::eventFilter(watched, event);
}

void ExportIndicator::cancel_dismissal() {
    pressed_ = false;
    dismissal_->stop();
}

bool ExportIndicator::is_sticky() const {
    return state_ == State::failed || state_ == State::kept_note;
}

bool ExportIndicator::is_showing_from(const QString& from) const {
    return !from.isEmpty() && from == note_from_ &&
           ((state_ == State::failed && note_failed_) || state_ == State::kept_note);
}

void ExportIndicator::dismiss_failure() {
    if (is_sticky()) {
        QToolTip::hideText();
        go_idle();
    }
}

QSize ExportIndicator::sizeHint() const {
    const QSize size = QWidget::sizeHint();
    return isHidden() ? QSize(0, size.height()) : size;
}

QSize ExportIndicator::minimumSizeHint() const {
    const QSize size = QWidget::minimumSizeHint();
    return isHidden() ? QSize(0, size.height()) : size;
}

void ExportIndicator::showEvent(QShowEvent* event) {
    updateGeometry();  // its width back (sizeHint)
    QWidget::showEvent(event);
}

void ExportIndicator::hideEvent(QHideEvent* event) {
    updateGeometry();  // its width given back (sizeHint)
    QWidget::hideEvent(event);
}

void ExportIndicator::changeEvent(QEvent* event) {
    // The status row adopts the indicator after construction.
    if (event->type() == QEvent::ParentChange && parentWidget()) parentWidget()->installEventFilter(this);
    if ((event->type() == QEvent::PaletteChange || event->type() == QEvent::StyleChange ||
         event->type() == QEvent::FontChange) && state_ != State::idle) {
        show_text();
    }
    QWidget::changeEvent(event);
}

}  // namespace vml::app
