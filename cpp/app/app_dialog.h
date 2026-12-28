// Styled dialogs shared across the window (see docs/ARCHITECTURE.md, "Asking and telling the user").
//
// AppDialog is a QDialog with the app's custom Windows TitleBar (except under high-contrast themes
// or on non-Windows platforms, which use the native frame). Subclasses place content inside body().
//
// show_message renders themed message dialogs with custom-drawn icons, buttons, optional checkbox,
// and expandable details. Dialogs (dialogs.h) delegates to it instead of QMessageBox.
#pragma once

#include <QColor>
#include <QDialog>
#include <QIcon>
#include <QPixmap>
#include <QString>

#include <functional>
#include <optional>
#include <vector>

class QBoxLayout;
class QLabel;
class QProgressBar;
class QPushButton;

namespace vml::app {

class TitleBar;

class AppDialog : public QDialog {
public:
    AppDialog(QWidget* parent, const QString& title);

    // Container widget for dialog contents; attach a layout here.
    QWidget* body() const { return body_; }

protected:
    void showEvent(QShowEvent* event) override;
    bool nativeEvent(const QByteArray& type, void* message, qintptr* result) override;

private:
    void center_over_parent();

    QWidget* body_ = nullptr;
#ifdef _WIN32
    TitleBar* bar_ = nullptr;
#endif
};

// Keep adjacent controls in place when the button switches between two labels.
void fit_button_labels(QPushButton* button, const QString& alternate);

// Appends right-aligned OK (`ok_text`, default "OK") and Cancel buttons to `layout`.
// Returns the OK button so callers can toggle its enabled state.
QPushButton* add_dialog_buttons(AppDialog& dialog, QBoxLayout* layout, const QString& ok_text = QString());

// Visual severity of a message dialog: information/question use accent, warning uses amber,
// failure uses the error colour, and danger uses a filled error icon and error-coloured headline.
enum class MessageKind { information, question, warning, failure, danger };

// Renders a `size`x`size` icon for `kind` in the active theme (or `ink` if valid).
QPixmap message_icon(MessageKind kind, int size, qreal ratio = 1.0, const QColor& ink = {});

// Theme-aware warning QIcon that re-renders on paint so it updates when the theme changes.
QIcon warning_icon();

struct MessageButton {
    // primary: accent button (default action); danger: destructive error colour; plain: standard.
    enum class Role { plain, primary, danger };
    QString text;
    Role role = Role::plain;
};

struct Message {
    MessageKind kind = MessageKind::information;
    QString title;
    // Optional bold headline above `text` (error-coloured for danger).
    QString headline;
    QString text;
    std::vector<MessageButton> buttons;  // Empty defaults to a single OK button
    int default_button = 0;              // Triggered by Enter
    int escape_button = -1;              // Triggered by Esc/close; -1 means last button
    QString check;                       // Optional checkbox label
    QString details;                     // Optional expandable details text (e.g. release notes)
};

struct MessageAnswer {
    int button = -1;  // Index into Message::buttons (or escape_button on cancel/close)
    bool checked = false;
};

// Displays `message` modally over `parent` and returns the user's choice.
MessageAnswer show_message(QWidget* parent, const Message& message);

// Creates a non-modal self-deleting message dialog (unshown) that invokes `answered` on close.
AppDialog* message_dialog(QWidget* parent, const Message& message, std::function<void(MessageAnswer)> answered);

// Shows Qt's colour picker inside an AppDialog; optional `reset` label adds a reset-to-default button.
struct ColorChoice {
    enum class Outcome { cancelled, chosen, reset };
    Outcome outcome = Outcome::cancelled;
    QColor color;  // Valid when outcome == chosen
};
ColorChoice choose_color(QWidget* parent, const QString& title, const QColor& initial,
                         const QString& reset = QString());

// Prompts for a single line of text; returns std::nullopt if cancelled.
std::optional<QString> ask_line(QWidget* parent, const QString& title, const QString& label, const QString& text);

// Progress dialog with a label, progress bar (indeterminate when range is 0..0), and Cancel button.
class ProgressDialog : public AppDialog {
public:
    ProgressDialog(QWidget* parent, const QString& title, const QString& label);
    void set_label(const QString& text);
    void set_range(int minimum, int maximum);
    void set_value(int value);

private:
    QLabel* label_ = nullptr;
    QProgressBar* bar_ = nullptr;
};

}  // namespace vml::app
