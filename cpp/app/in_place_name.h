// Inline name editor that swaps a QComboBox for a QLineEdit in place
// (issue #239, used for creating/renaming weak-segment profiles without a modal
// dialog). Enter commits after validation; Esc or focus loss cancels; validation
// errors appear on `problem_line()`.
#pragma once

#include <QStackedWidget>
#include <QString>

#include <functional>
#include <optional>

class QComboBox;
class QLabel;
class QLineEdit;

namespace vml::app {

class InPlaceName : public QStackedWidget {
    Q_OBJECT

public:
    // Wraps `list` (shown by default until ask() is called).
    explicit InPlaceName(QComboBox* list, QWidget* parent = nullptr);

    // Switches to the line edit prefilled with `start` (selected). On commit,
    // `check` validates the trimmed name (returning an error string or nullopt);
    // if valid, `done` receives the accepted name.
    using Check = std::function<std::optional<QString>(const QString& name)>;
    void ask(const QString& start, Check check, std::function<void(const QString& name)> done);
    // Validates and accepts the typed name (triggered by Enter), or shows the error.
    void commit();
    // Restores the combo box without saving (triggered by Esc or focus loss).
    void cancel();
    bool asking() const;

    QLineEdit* line_edit() const { return edit_; }
    // Validation error label (owned by this widget, placed below the field by
    // the caller). Reserves one line of height so errors do not shift layout.
    QLabel* problem_line() const { return problem_; }

protected:
    bool eventFilter(QObject* watched, QEvent* event) override;

private:
    QComboBox* list_ = nullptr;
    QLineEdit* edit_ = nullptr;
    QLabel* problem_ = nullptr;
    Check check_;
    std::function<void(const QString&)> done_;
};

}  // namespace vml::app
