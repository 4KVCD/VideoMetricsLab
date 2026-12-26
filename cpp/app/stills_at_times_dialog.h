// "Frame pairs at times..." dialog in Video Compare: saves reference + test stills at
// user-entered or file-loaded reference timestamps, either at compared or native resolution.
// Delegates background saving to FrameComparePanel::save_stills_at(); matches `vml-cli stills --at`.
#pragma once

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

    // Test accessors.
    QPlainTextEdit* times() const { return times_; }
    QLineEdit* folder() const { return folder_; }
    QLabel* status() const { return status_; }
    QPushButton* save_button() const { return save_; }
    QPushButton* close_button() const { return close_; }

    // Parses and deduplicates entered timestamps into StillPairs, or reports the first error
    // in `status_` and returns nullopt.
    std::optional<std::vector<StillPair>> pairs();
    // Validates inputs and starts saving still pairs via FrameComparePanel::save_stills_at().
    void save();

    // Stops an in-progress save (keeping already-written files) instead of closing the dialog.
    void reject() override;

private:
    void set_saving(bool saving);

    FrameComparePanel& panel_;
    QPlainTextEdit* times_ = nullptr;
    QPushButton* load_ = nullptr;
    QComboBox* size_ = nullptr;
    QLineEdit* folder_ = nullptr;
    QPushButton* browse_ = nullptr;
    QLabel* status_ = nullptr;
    QPushButton* save_ = nullptr;
    QPushButton* close_ = nullptr;
    QString saving_folder_;      // Snapshot of folder_ when save() started
    bool saving_ = false;
    bool started_here_ = false;  // True while tracking a save started by this dialog
    bool told_ = false;          // True once still_saved or still_failed wrote the outcome to status_
};

}  // namespace vml::app
