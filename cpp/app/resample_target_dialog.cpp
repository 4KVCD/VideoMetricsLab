#include "resample_target_dialog.h"

#include <QComboBox>
#include <QVBoxLayout>
#include <QFormLayout>
#include <QLabel>
#include <QPushButton>
#include <QSignalBlocker>
#include <QSizePolicy>
#include <QSpinBox>
#include <QString>

#include <algorithm>
#include <string_view>
#include <utility>

#include "i18n.h"
#include "theme.h"
#include "widgets.h"

namespace vml::app {

namespace {

// A box of even numbers, which says a value only when it is entered: a height
// half typed must not change the width.
QSpinBox* size_box(int low, int high, const char* name) {
    auto* box = new QSpinBox;
    box->setRange(low, high);
    box->setSingleStep(2);
    box->setKeyboardTracking(false);
    box->setObjectName(name);
    return box;
}

}  // namespace

ResampleTargetDialog::ResampleTargetDialog(Size reference, const std::string& scaler, QWidget* parent, Added added)
    : AppDialog(parent, app::tr("Add resolution test")), reference_(reference), added_(std::move(added)) {
    const int smallest = resample_smallest_width(reference);
    const int largest = resample_largest_width(reference);
    sizes_ = new QComboBox;
    for (const ResampleTarget& target : resample_target_choices()) {
        if (target.width >= smallest && target.width <= largest) {
            listed_.push_back(target);
            sizes_->addItem(QString::fromStdString(target.label));
        }
    }
    sizes_->addItem(app::tr("Custom"));
    width_ = size_box(smallest, largest, "resample_width");
    height_ = size_box(resample_down_height(smallest, reference), resample_down_height(largest, reference),
                       "resample_height");
    scalers_ = new QComboBox;
    for (const std::string_view name : scalers) {
        scalers_->addItem(QString::fromUtf8(name.data(), static_cast<qsizetype>(name.size())));
    }
    scalers_->setCurrentText(QString::fromStdString(scaler));

    auto* outer = new QVBoxLayout(body());
    auto* form = new QFormLayout;
    outer->addLayout(form);
    form->addRow(app::tr("Downscale to (then scale back up):"), sizes_);
    form->addRow(app::tr("Width:"), width_);
    form->addRow(app::tr("Height:"), height_);
    // Its room kept while it is hidden: nothing below moves as a size or an
    // algorithm is chosen (the algorithm's list is below it).
    added_line_ = new QLabel(app::tr("This size is already added with this scaling algorithm."));
    added_line_->setObjectName("resample_added");
    added_line_->setWordWrap(true);
    theme::set_role(added_line_, "hint");
    QSizePolicy keep_room = added_line_->sizePolicy();
    keep_room.setRetainSizeWhenHidden(true);
    added_line_->setSizePolicy(keep_room);
    // In a box of its own: a form layout drops a hidden row whatever its
    // size policy says.
    auto* line_room = new QWidget;
    auto* line_layout = new QVBoxLayout(line_room);
    line_layout->setContentsMargins(0, 0, 0, 0);
    line_layout->addWidget(added_line_);
    form->addRow(line_room);
    auto* black_bars_note = new QLabel(app::tr("With black bars cut, the height follows the picture without them."));
    black_bars_note->setWordWrap(true);
    form->addRow(black_bars_note);
    form->addRow(app::tr("Scaling algorithm:"), scalers_);
    ok_ = add_dialog_buttons(*this, outer);

    // The second listed size, as the list has always opened, or the first
    // after it (else before it) the reference has no test of; half the width
    // where the reference is too small for any.
    std::size_t first = std::min<std::size_t>(1, listed_.empty() ? 0 : listed_.size() - 1);
    const auto is_added = [this](ResampleTarget target) {
        target.scaler = scalers_->currentText().toStdString();
        return added_ && added_(target);
    };
    for (std::size_t step = 0; step < listed_.size(); ++step) {
        const std::size_t at = (first + step) % listed_.size();
        if (!is_added(listed_[at])) {
            first = at;
            break;
        }
    }
    show_size(resample_size_for_width(listed_.empty() ? reference.first / 2 : listed_[first].width, reference));
    connect(scalers_, &QComboBox::currentIndexChanged, this, &ResampleTargetDialog::show_added);
    connect(sizes_, &QComboBox::currentIndexChanged, this, &ResampleTargetDialog::list_chosen);
    connect(width_, &QSpinBox::valueChanged, this,
            [this](int width) { show_size(resample_size_for_width(width, reference_)); });
    connect(height_, &QSpinBox::valueChanged, this, &ResampleTargetDialog::height_entered);
}

ResampleTarget ResampleTargetDialog::target() const {
    width_->interpretText();  // a click on OK does not leave the box on a Mac
    height_->interpretText();
    ResampleTarget target = resample_target_of_width(width_->value());
    target.scaler = scalers_->currentText().toStdString();
    return target;
}

void ResampleTargetDialog::show_size(Size size) {
    shown_ = size;
    const QSignalBlocker width_quiet(width_);
    const QSignalBlocker height_quiet(height_);
    const QSignalBlocker list_quiet(sizes_);
    width_->setValue(size.first);
    height_->setValue(size.second);
    const auto listed = std::find_if(listed_.begin(), listed_.end(),
                                     [&size](const ResampleTarget& target) { return target.width == size.first; });
    sizes_->setCurrentIndex(static_cast<int>(listed - listed_.begin()));  // "Custom" follows the listed sizes
    show_added();
}

void ResampleTargetDialog::show_added() {
    if (ok_ == nullptr) {
        return;  // while it is built
    }
    const std::string scaler = scalers_->currentText().toStdString();
    for (std::size_t i = 0; i < listed_.size(); ++i) {
        ResampleTarget target = listed_[i];
        target.scaler = scaler;
        set_choice_refused(sizes_, static_cast<int>(i), added_ && added_(target) ? app::tr("already added") : QString());
    }
    const bool added = added_ && added_(target());
    added_line_->setVisible(added);
    ok_->setEnabled(!added);
}

void ResampleTargetDialog::list_chosen(int index) {
    if (static_cast<std::size_t>(index) < listed_.size()) {
        show_size(resample_size_for_width(listed_[static_cast<std::size_t>(index)].width, reference_));
    }
}

void ResampleTargetDialog::height_entered(int height) {
    Size size = resample_size_for_height(height, reference_);
    // On a tall picture one step of the width moves the height by more than the
    // box's own step: an arrow that found the same size would never get past it.
    if (size.second == shown_.second) {
        size = resample_size_for_width(size.first + (height > shown_.second ? 2 : -2), reference_);
    }
    show_size(size);
}

}  // namespace vml::app
