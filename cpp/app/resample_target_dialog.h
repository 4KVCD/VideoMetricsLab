// Dialog for adding a resolution test: pick a preset size or enter a custom width/height
// (aspect-locked to the reference) and choose the scaling algorithm. Already-added
// combinations are marked disabled in the preset list and block OK when typed manually.
#pragma once

#include <functional>

#include <string>
#include <vector>

#include "app_dialog.h"
#include "vml/geometry.h"
#include "vml/options.h"

class QComboBox;
class QLabel;
class QPushButton;
class QSpinBox;

namespace vml::app {

class ResampleTargetDialog : public AppDialog {
public:
    // Predicate returning true if the given (width, scaler) target is already added.
    using Added = std::function<bool(const ResampleTarget&)>;

    // `reference` is the reference resolution (must allow downscaling per resample_smallest_width),
    // `scaler` is the initial scaling algorithm, and `added` checks for duplicates.
    ResampleTargetDialog(Size reference, const std::string& scaler, QWidget* parent, Added added = {});

    // Returns the chosen target, committing any unconfirmed text in the spin boxes.
    ResampleTarget target() const;

private:
    void show_size(Size size);
    void list_chosen(int index);
    void height_entered(int height);
    // Updates disabled preset entries, the duplicate warning label, and the OK button.
    void show_added();

    Size reference_;
    std::vector<ResampleTarget> listed_;  // Preset targets; "Custom" is appended after these
    Size shown_;
    QComboBox* sizes_;
    QSpinBox* width_;
    QSpinBox* height_;
    QComboBox* scalers_;
    Added added_;
    QLabel* added_line_ = nullptr;
    QPushButton* ok_ = nullptr;
};

}  // namespace vml::app
