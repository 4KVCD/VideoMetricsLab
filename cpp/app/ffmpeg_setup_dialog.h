// Non-blocking setup dialog shown when FFmpeg/ffprobe are missing or too old. Offers Download
// (Windows) and Locate buttons, displaying any follow-up errors inline so the user can retry.
#pragma once

#include <QString>

#include "app_dialog.h"

class QLabel;
class QPushButton;

namespace vml::app {

class FfmpegSetupDialog : public AppDialog {
    Q_OBJECT

public:
    FfmpegSetupDialog(QWidget* parent, const QString& text);

    void set_text(const QString& text);
    void show_problem(const QString& problem);  // Inline error in failure colour; empty hides it
    void set_busy(bool busy);                   // Disables action buttons while downloading/checking

    QLabel* problem_line() const { return problem_; }
    QPushButton* download_button() const { return download_; }  // nullptr outside Windows

signals:
    void download_requested();
    void locate_requested();

private:
    QLabel* text_ = nullptr;
    QLabel* problem_ = nullptr;
    QPushButton* download_ = nullptr;
    QPushButton* locate_ = nullptr;
};

}  // namespace vml::app
