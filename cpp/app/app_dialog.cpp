#include "app_dialog.h"

#include <QCheckBox>
#include <QColorDialog>
#include <QFontMetrics>
#include <QGuiApplication>
#include <QHBoxLayout>
#include <QIcon>
#include <QIconEngine>
#include <QLabel>
#include <QLineEdit>
#include <QPainter>
#include <QPainterPath>
#include <QPlainTextEdit>
#include <QProgressBar>
#include <QPushButton>
#include <QScreen>
#include <QShowEvent>
#include <QVBoxLayout>
#include <QWindow>

#include <algorithm>

#include "i18n.h"
#include "theme.h"
#include "title_bar.h"

namespace vml::app {

// =============================================================== AppDialog

AppDialog::AppDialog(QWidget* parent, const QString& title) : QDialog(parent) {
    setWindowTitle(title);
    auto* outer = new QVBoxLayout(this);
    outer->setContentsMargins(0, 0, 0, 0);
    outer->setSpacing(0);
#ifdef _WIN32
    if (TitleBar::wanted()) {
        bar_ = new TitleBar(this, true);
        bar_->prepare();  // Must run before the native window handle is created
        outer->addWidget(bar_);
    }
#endif
    body_ = new QWidget(this);
    outer->addWidget(body_, 1);
}

void AppDialog::showEvent(QShowEvent* event) {
    // Check before QDialog::showEvent clears WA_Moved so explicitly positioned dialogs stay put.
    const bool placed = testAttribute(Qt::WA_Moved);
#ifdef _WIN32
    if (bar_ != nullptr) {
        bar_->attach();  // Native window handle now exists
    }
#endif
    QDialog::showEvent(event);
    if (!event->spontaneous() && !placed) {
        center_over_parent();
    }
}

void AppDialog::center_over_parent() {
    // Work around a Qt 6.12 multi-monitor bug where QDialog::adjustPosition maps a maximized
    // parent's slightly off-screen origin (-2, -2) through an adjacent monitor with different DPI.
    // Using frameGeometry() directly avoids the bad mapping.
    if (parentWidget() == nullptr) {
        return;
    }
    const QWidget* parent = parentWidget()->window();
    if (!parent->isVisible()) {
        return;  // Parent geometry may not be finalized yet; keep Qt's default placement
    }
    const QRect over = parent->frameGeometry();
    QScreen* screen = QGuiApplication::screenAt(over.center());
    if (screen == nullptr) {
        screen = parent->screen();
    }
    if (screen == nullptr) {
        return;
    }
    // Move to the target screen first so coordinates use that screen's DPI scale.
    if (QWindow* handle = windowHandle(); handle != nullptr && handle->screen() != screen) {
        handle->setScreen(screen);
    }
    const QRect free = screen->availableGeometry();
    QRect own = frameGeometry();
    own.moveCenter(over.center());
    // Clamp inside the screen while keeping the title bar and left edge visible if oversized.
    own.moveRight(std::min(own.right(), free.right()));
    own.moveBottom(std::min(own.bottom(), free.bottom()));
    own.moveLeft(std::max(own.left(), free.left()));
    own.moveTop(std::max(own.top(), free.top()));
    move(own.topLeft());
    setAttribute(Qt::WA_Moved, false);  // Re-center on subsequent show() calls, matching Qt default
}

bool AppDialog::nativeEvent(const QByteArray& type, void* message, qintptr* result) {
#ifdef _WIN32
    if (bar_ != nullptr && bar_->native_event(message, result)) {
        return true;
    }
#endif
    return QDialog::nativeEvent(type, message, result);
}

void fit_button_labels(QPushButton* button, const QString& alternate) {
    const QFontMetrics metrics(button->font());
    const int extra = metrics.horizontalAdvance(alternate) - metrics.horizontalAdvance(button->text());
    button->setMinimumWidth(button->sizeHint().width() + std::max(0, extra));
}

QPushButton* add_dialog_buttons(AppDialog& dialog, QBoxLayout* layout, const QString& ok_text) {
    auto* row = new QHBoxLayout;
    row->addStretch(1);
    auto* ok = new QPushButton(ok_text.isEmpty() ? app::tr("OK") : ok_text);
    theme::set_role(ok, "primary");
    ok->setDefault(true);
    auto* cancel = new QPushButton(app::tr("Cancel"));
    cancel->setAutoDefault(false);
    QObject::connect(ok, &QPushButton::clicked, &dialog, &QDialog::accept);
    QObject::connect(cancel, &QPushButton::clicked, &dialog, &QDialog::reject);
    row->addWidget(ok);
    row->addWidget(cancel);
    layout->addSpacing(6);
    layout->addLayout(row);
    return ok;
}

// =================================================================== icons

namespace {

QColor ink_of(MessageKind kind) {
    switch (kind) {
    case MessageKind::warning:
        return theme::color("stale");  // amber
    case MessageKind::failure:
    case MessageKind::danger:
        return theme::color("failed");
    case MessageKind::information:
    case MessageKind::question:
        break;
    }
    return theme::accent_shown();
}

}  // namespace

QPixmap message_icon(MessageKind kind, int size, qreal ratio, const QColor& own_ink) {
    QPixmap pixmap(QSize(size, size) * ratio);
    pixmap.setDevicePixelRatio(ratio);
    pixmap.fill(Qt::transparent);
    QPainter painter(&pixmap);
    painter.setRenderHint(QPainter::Antialiasing);
    const QColor ink = own_ink.isValid() ? own_ink : ink_of(kind);
    const bool solid = kind == MessageKind::danger;
    const bool triangle = kind == MessageKind::warning || kind == MessageKind::danger;
    const qreal line = std::max(1.5, size / 16.0);

    // Circle for info/question/failure, rounded triangle for warning/danger;
    // soft wash fill with solid outline, or solid fill for danger.
    QPainterPath shape;
    QRectF glyph_area;
    if (triangle) {
        const qreal inset = line * 1.5;
        shape.moveTo(size / 2.0, inset);
        shape.lineTo(size - inset, size - inset * 1.4);
        shape.lineTo(inset, size - inset * 1.4);
        shape.closeSubpath();
        glyph_area = QRectF(0, size * 0.28, size, size * 0.66);
    } else {
        shape.addEllipse(QRectF(line, line, size - 2 * line, size - 2 * line));
        glyph_area = QRectF(0, 0, size, size);
    }
    QColor wash = ink;
    wash.setAlphaF(0.16f);
    painter.setPen(QPen(ink, line, Qt::SolidLine, Qt::RoundCap, Qt::RoundJoin));
    painter.setBrush(solid ? QBrush(ink) : QBrush(wash));
    painter.drawPath(shape);

    // The glyph: i, ?, ! or a cross.
    const QColor glyph_ink = solid ? theme::text_on(ink) : ink;
    if (kind == MessageKind::failure) {
        const qreal arm = size * 0.17;
        const QPointF centre(size / 2.0, size / 2.0);
        painter.setPen(QPen(glyph_ink, line * 1.25, Qt::SolidLine, Qt::RoundCap));
        painter.drawLine(centre + QPointF(-arm, -arm), centre + QPointF(arm, arm));
        painter.drawLine(centre + QPointF(-arm, arm), centre + QPointF(arm, -arm));
        return pixmap;
    }
    QFont font = painter.font();
    font.setBold(true);
    font.setPixelSize(qRound(size * (triangle ? 0.46 : 0.56)));
    painter.setFont(font);
    painter.setPen(glyph_ink);
    const QString glyph = kind == MessageKind::question      ? QStringLiteral("?")
                          : kind == MessageKind::information ? QStringLiteral("i")
                                                             : QStringLiteral("!");
    painter.drawText(glyph_area, Qt::AlignCenter, glyph);
    return pixmap;
}

namespace {

// Paints message_icon's warning dynamically so it always matches the active theme.
class WarningIconEngine : public QIconEngine {
public:
    void paint(QPainter* painter, const QRect& rect, QIcon::Mode /*mode*/, QIcon::State /*state*/) override {
        const int side = std::min(rect.width(), rect.height());
        const qreal ratio = painter->device() != nullptr ? painter->device()->devicePixelRatioF() : 1.0;
        const QRect square(rect.x() + (rect.width() - side) / 2, rect.y() + (rect.height() - side) / 2, side, side);
        painter->drawPixmap(square, message_icon(MessageKind::warning, side, ratio));
    }
    QPixmap pixmap(const QSize& size, QIcon::Mode /*mode*/, QIcon::State /*state*/) override {
        return message_icon(MessageKind::warning, std::min(size.width(), size.height()));
    }
    QIconEngine* clone() const override { return new WarningIconEngine; }
};

}  // namespace

QIcon warning_icon() { return QIcon(new WarningIconEngine); }

// ================================================================ messages

namespace {

void set_button_role(QPushButton* button, MessageButton::Role role) {
    if (role == MessageButton::Role::primary) {
        theme::set_role(button, "primary");
    } else if (role == MessageButton::Role::danger) {
        theme::set_role(button, "danger");
    }
}

// Builds a message dialog that writes the user's selection into `answer` on close.
AppDialog* make_message(QWidget* parent, const Message& message, MessageAnswer& answer, QCheckBox*& check) {
    auto* dialog = new AppDialog(parent, message.title);
    dialog->layout()->setSizeConstraint(QLayout::SetFixedSize);  // Fit content without manual resizing
    auto* layout = new QVBoxLayout(dialog->body());
    layout->setContentsMargins(theme::scaled(20), theme::scaled(18), theme::scaled(20), theme::scaled(16));
    layout->setSpacing(theme::scaled(14));

    auto* row = new QHBoxLayout;
    row->setSpacing(theme::scaled(14));
    auto* icon = new QLabel;
    const int size = theme::scaled(32);
    icon->setPixmap(message_icon(message.kind, size, dialog->devicePixelRatioF()));
    icon->setFixedSize(size, size);
    row->addWidget(icon, 0, Qt::AlignTop);
    auto* texts = new QVBoxLayout;
    texts->setSpacing(theme::scaled(6));
    if (!message.headline.isEmpty()) {
        auto* headline = new QLabel(message.headline);
        headline->setObjectName("messageHeadline");
        headline->setWordWrap(true);
        QFont font = headline->font();
        font.setBold(true);
        headline->setFont(font);
        if (message.kind == MessageKind::danger) {
            QPalette colours = headline->palette();
            colours.setColor(QPalette::WindowText, ink_of(MessageKind::danger));
            headline->setPalette(colours);
        }
        texts->addWidget(headline);
    }
    auto* text = new QLabel(message.text);
    text->setObjectName("messageText");
    text->setWordWrap(true);
    text->setMinimumWidth(theme::scaled(420));
    text->setMaximumWidth(theme::scaled(560));
    text->setTextInteractionFlags(Qt::TextSelectableByMouse | Qt::LinksAccessibleByMouse);
    text->setOpenExternalLinks(true);
    texts->addWidget(text);
    row->addLayout(texts, 1);
    layout->addLayout(row);

    check = nullptr;
    if (!message.check.isEmpty()) {
        check = new QCheckBox(message.check);
        layout->addWidget(check);
    }

    std::vector<MessageButton> buttons = message.buttons;
    if (buttons.empty()) {
        buttons.push_back({app::tr("OK"), MessageButton::Role::primary});
    }
    const int escape = message.escape_button >= 0 ? message.escape_button : static_cast<int>(buttons.size()) - 1;
    auto* bar = new QHBoxLayout;
    if (!message.details.isEmpty()) {
        // Expandable details area above the button row.
        auto* details = new QPlainTextEdit(message.details);
        details->setReadOnly(true);
        details->setFixedHeight(theme::scaled(180));
        details->setVisible(false);
        layout->addWidget(details);
        auto* toggle = new QPushButton(app::tr("Show details"));
        toggle->setAutoDefault(false);
        theme::set_role(toggle, "quiet");
        QObject::connect(toggle, &QPushButton::clicked, details, [details, toggle] {
            details->setVisible(!details->isVisible());
            toggle->setText(details->isVisible() ? app::tr("Hide details") : app::tr("Show details"));
        });
        bar->addWidget(toggle);
    }
    bar->addStretch(1);
    for (int i = 0; i < static_cast<int>(buttons.size()); ++i) {
        auto* button = new QPushButton(buttons[static_cast<std::size_t>(i)].text);
        set_button_role(button, buttons[static_cast<std::size_t>(i)].role);
        button->setAutoDefault(false);
        button->setDefault(i == message.default_button);
        QObject::connect(button, &QPushButton::clicked, dialog, [dialog, &answer, i] {
            answer.button = i;
            dialog->done(QDialog::Accepted);
        });
        bar->addWidget(button);
        if (i == message.default_button) {
            button->setFocus();
        }
    }
    layout->addLayout(bar);
    // Map Esc and window close to the escape button index.
    QObject::connect(dialog, &QDialog::rejected, dialog, [&answer, escape] { answer.button = escape; });
    return dialog;
}

}  // namespace

MessageAnswer show_message(QWidget* parent, const Message& message) {
    MessageAnswer answer;
    QCheckBox* check = nullptr;
    AppDialog* dialog = make_message(parent, message, answer, check);
    dialog->exec();
    answer.checked = check != nullptr && check->isChecked();
    delete dialog;
    return answer;
}

AppDialog* message_dialog(QWidget* parent, const Message& message, std::function<void(MessageAnswer)> answered) {
    // Heap-allocate answer so it outlives this call; freed when the dialog is destroyed.
    auto* answer = new MessageAnswer;
    QCheckBox* check = nullptr;
    AppDialog* dialog = make_message(parent, message, *answer, check);
    dialog->setAttribute(Qt::WA_DeleteOnClose);
    QObject::connect(dialog, &QDialog::finished, dialog, [answer, check, answered = std::move(answered)] {
        answer->checked = check != nullptr && check->isChecked();
        if (answered) {
            answered(*answer);
        }
    });
    QObject::connect(dialog, &QObject::destroyed, [answer] { delete answer; });
    return dialog;
}

// ============================================================ the others

ColorChoice choose_color(QWidget* parent, const QString& title, const QColor& initial, const QString& reset) {
    AppDialog dialog(parent, title);
    auto* layout = new QVBoxLayout(dialog.body());
    // Embed Qt's non-native colour picker without its built-in buttons.
    auto* picker = new QColorDialog(initial);
    picker->setWindowFlags(Qt::Widget);
    picker->setOptions(QColorDialog::DontUseNativeDialog | QColorDialog::NoButtons);
    layout->addWidget(picker);
    // Forward Enter/Esc from the embedded QColorDialog so it doesn't close inside our dialog.
    QObject::connect(picker, &QDialog::accepted, &dialog, &QDialog::accept);
    QObject::connect(picker, &QDialog::rejected, &dialog, &QDialog::reject);
    auto* bar = new QHBoxLayout;
    constexpr int reset_code = 2;  // Custom QDialog::done() code alongside Accepted/Rejected
    if (!reset.isEmpty()) {
        auto* back = new QPushButton(reset);
        back->setAutoDefault(false);
        QObject::connect(back, &QPushButton::clicked, &dialog, [&dialog] { dialog.done(reset_code); });
        bar->addWidget(back);
    }
    bar->addStretch(1);
    auto* ok = new QPushButton(app::tr("OK"));
    theme::set_role(ok, "primary");
    ok->setDefault(true);
    auto* cancel = new QPushButton(app::tr("Cancel"));
    cancel->setAutoDefault(false);
    QObject::connect(ok, &QPushButton::clicked, &dialog, &QDialog::accept);
    QObject::connect(cancel, &QPushButton::clicked, &dialog, &QDialog::reject);
    bar->addWidget(ok);
    bar->addWidget(cancel);
    layout->addLayout(bar);
    const int result = dialog.exec();
    if (result == reset_code) {
        return {ColorChoice::Outcome::reset, {}};
    }
    if (result != QDialog::Accepted) {
        return {};
    }
    return {ColorChoice::Outcome::chosen, picker->currentColor()};
}

std::optional<QString> ask_line(QWidget* parent, const QString& title, const QString& label, const QString& text) {
    AppDialog dialog(parent, title);
    auto* layout = new QVBoxLayout(dialog.body());
    layout->setContentsMargins(20, 18, 20, 16);
    layout->addWidget(new QLabel(label));
    auto* entry = new QLineEdit(text);
    entry->setMinimumWidth(theme::scaled(300));
    entry->selectAll();
    layout->addWidget(entry);
    add_dialog_buttons(dialog, layout);
    if (dialog.exec() != QDialog::Accepted) {
        return std::nullopt;
    }
    return entry->text();
}

ProgressDialog::ProgressDialog(QWidget* parent, const QString& title, const QString& label) : AppDialog(parent, title) {
    auto* layout = new QVBoxLayout(body());
    layout->setContentsMargins(20, 18, 20, 16);
    label_ = new QLabel(label);
    label_->setMinimumWidth(theme::scaled(360));
    label_->setWordWrap(true);
    layout->addWidget(label_);
    bar_ = new QProgressBar;
    bar_->setRange(0, 0);
    bar_->setTextVisible(false);
    layout->addWidget(bar_);
    auto* row = new QHBoxLayout;
    row->addStretch(1);
    auto* cancel = new QPushButton(app::tr("Cancel"));
    connect(cancel, &QPushButton::clicked, this, &QDialog::reject);
    row->addWidget(cancel);
    layout->addLayout(row);
}

void ProgressDialog::set_label(const QString& text) { label_->setText(text); }
void ProgressDialog::set_range(int minimum, int maximum) { bar_->setRange(minimum, maximum); }
void ProgressDialog::set_value(int value) { bar_->setValue(value); }

}  // namespace vml::app
