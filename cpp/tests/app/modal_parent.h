#pragma once

#include <QString>
#include <QWidget>

namespace vml::app {

// The test owns this parent while it drives one real modal dialog. The unexpected-dialog
// timer in main.cpp can fire inside exec(), even before the test's queued input runs.
class ModalParent final : public QWidget {
public:
    explicit ModalParent(const QString& title) : title_(title) {}

    static bool expects(const QWidget* dialog) {
        const auto* parent = dynamic_cast<const ModalParent*>(dialog->parentWidget());
        return parent && parent->title_ == dialog->windowTitle();
    }

private:
    QString title_;
};

}  // namespace vml::app
