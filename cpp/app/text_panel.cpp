#include "text_panel.h"

#include <QApplication>
#include <QClipboard>
#include <QHBoxLayout>
#include <QLabel>
#include <QPushButton>
#include <QTimer>
#include <QVBoxLayout>


#include "i18n.h"
#include "label_widgets.h"
#include "theme.h"

namespace vml::app {

namespace {
constexpr int copied_ms = 1500;  // duration the Copy button displays "Copied"
}  // namespace

TextPanel::TextPanel(const QString& title, QWidget* parent) : PopupPanel(parent) {
    setAccessibleName(title);
    auto* layout = new QVBoxLayout(this);
    auto* head = new QHBoxLayout;
    auto* heading = title_label(title);
    head->addWidget(heading, 1);
    copy_ = new QPushButton(app::tr("Copy"));
    copy_->setToolTip(app::tr("Copy all text to the clipboard"));
    head->addWidget(copy_);
    layout->addLayout(head);
    text_ = new QLabel;
    text_->setObjectName(QStringLiteral("panelText"));
    text_->setTextFormat(Qt::PlainText);
    text_->setTextInteractionFlags(Qt::TextSelectableByMouse | Qt::TextSelectableByKeyboard);
    text_->setWordWrap(true);
    text_->setFocusPolicy(Qt::StrongFocus);  // reachable via Tab for keyboard text selection
    layout->addWidget(text_);
    setMaximumWidth(fontMetrics().averageCharWidth() * 90);  // wrap long lines instead of expanding wide
    copied_ = new QTimer(this);
    copied_->setSingleShot(true);
    connect(copied_, &QTimer::timeout, this, [this] { copy_->setText(app::tr("Copy")); });
    connect(copy_, &QPushButton::clicked, this, [this] {
        QApplication::clipboard()->setText(text());
        copy_->setText(app::tr("Copied"));
        copied_->start(copied_ms);
    });
}

void TextPanel::set_text(const QString& text) {
    if (text_->text() == text) {
        return;  // preserve existing text selection when unchanged
    }
    text_->setText(text);
    if (isVisible()) {
        adjustSize();
    }
}

QString TextPanel::text() const { return text_->text(); }

}  // namespace vml::app
