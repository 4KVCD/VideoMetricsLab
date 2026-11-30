// The form that adds a resolution test: a listed size, or a width or a height
// typed, the other following from the reference's shape, and the scaling
// algorithm of both steps. A test the reference has already is not offered:
// its size is listed disabled, "already added" beside it, and a size typed
// that it has says so under the boxes, with OK disabled.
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
    // Whether the reference has a test of a target (its width and scaling
    // algorithm) already.
    using Added = std::function<bool(const ResampleTarget&)>;

    // `reference` is the reference's size, which has widths to test
    // (resample_smallest_width), `scaler` the algorithm shown first, and
    // `added` the tests it has (none: none).
    ResampleTargetDialog(Size reference, const std::string& scaler, QWidget* parent, Added added = {});

    // The test chosen, with what is typed in a box not left yet.
    ResampleTarget target() const;

private:
    void show_size(Size size);
    void list_chosen(int index);
    void height_entered(int height);
    // The listed sizes the scaling algorithm chosen has a test of already
    // disabled, and the line and OK for the size shown.
    void show_added();

    Size reference_;
    std::vector<ResampleTarget> listed_;  // the list's entries; "Custom" follows them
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
