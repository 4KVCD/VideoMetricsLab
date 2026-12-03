// Video Compare's "Frame pairs at times..." (Save stills' Save as...): the
// pair shown saved as stills at a list of times on the reference's own clock,
// typed or loaded from a text file, as compared or at each video's own
// resolution, into a folder. The panel saves them in the background
// (FrameComparePanel::save_stills_at); the dialog says how far it has got and
// can stop it. `vml-cli stills REFERENCE TEST --at TIMES` does the same.
#pragma once

#include <QString>

#include <optional>
#include <vector>

#include "app_dialog.h"
#include "frame_compare_panel.h"

class QComboBox;
class QLabel;
class QLineEdit;
class QPlainTextEdit;
class QPushButton;

namespace vml::app {

class StillsAtTimesDialog : public AppDialog {
public:
    StillsAtTimesDialog(FrameComparePanel& panel, FrameComparePanel::Host& host);

    // The controls, for tests.
    QPlainTextEdit* times() const { return times_; }
    QComboBox* size_choice() const { return size_; }
    QLineEdit* folder() const { return folder_; }
    QLabel* status() const { return status_; }
    QPushButton* save_button() const { return save_; }
    QPushButton* close_button() const { return close_; }

    // The pairs the times are, in order, a time given twice once; nothing,
    // with the reason in the status line, where one is not a time or past
    // the pair's frames, or none is given.
    std::optional<std::vector<StillPair>> pairs();
    // Save: the pairs saved, if they are all good and a folder is given.
    void save();

    // While saving: stops it (the pairs written are kept) rather than closing.
    void reject() override;

private:
    void set_saving(bool saving);

    FrameComparePanel& panel_;
    QPlainTextEdit* times_ = nullptr;
    QComboBox* size_ = nullptr;
    QLineEdit* folder_ = nullptr;
    QLabel* status_ = nullptr;
    QPushButton* save_ = nullptr;
    QPushButton* close_ = nullptr;
    bool saving_ = false;
    bool started_here_ = false;  // the save running is this dialog's
    bool told_ = false;          // its outcome is in the status line (saved or failed)
};

}  // namespace vml::app
