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

// Even-numbered spin box that emits valueChanged only on commit so partial typing
// does not jump the paired dimension.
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
    sizes_->setToolTip(
        app::tr("Target resolution to downscale the reference to, then upscale back to its original size to measure "
                "scaling quality loss."));
    auto* sizes_label = new QLabel(app::tr("Downscale to (then scale back up):"));
    sizes_label->setBuddy(sizes_);
    sizes_label->setToolTip(sizes_->toolTip());
    form->addRow(sizes_label, sizes_);
    form->addRow(app::tr("Width:"), width_);
    form->addRow(app::tr("Height:"), height_);
    // Retain layout space while hidden so toggling the warning does not shift controls below it.
    added_line_ = new QLabel(app::tr("This size is already added with this scaling algorithm."));
    added_line_->setObjectName("resample_added");
    added_line_->setWordWrap(true);
    theme::set_role(added_line_, "hint");
    QSizePolicy keep_room = added_line_->sizePolicy();
    keep_room.setRetainSizeWhenHidden(true);
    added_line_->setSizePolicy(keep_room);
    // Wrap in a container widget because QFormLayout collapses hidden rows regardless of sizePolicy.
    auto* line_room = new QWidget;
    auto* line_layout = new QVBoxLayout(line_room);
    line_layout->setContentsMargins(0, 0, 0, 0);
    line_layout->addWidget(added_line_);
    form->addRow(line_room);
    auto* black_bars_note = new QLabel(app::tr("With black bars cut, the height follows the picture without them."));
    black_bars_note->setWordWrap(true);
    form->addRow(black_bars_note);
    scalers_->setToolTip(app::tr("Resampling filter used for both the downscale and upscale pass."));
    auto* scalers_label = new QLabel(app::tr("Scaling algorithm:"));
    scalers_label->setBuddy(scalers_);
    scalers_label->setToolTip(scalers_->toolTip());
    form->addRow(scalers_label, scalers_);
    ok_ = add_dialog_buttons(*this, outer);

    // Default to the second preset (or the first unadded preset wrapping around from it);
    // fall back to half the reference width if no presets fit.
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
    width_->interpretText();  // Clicking OK on macOS does not move focus out of the spin box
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
    sizes_->setCurrentIndex(static_cast<int>(listed - listed_.begin()));  // Index past listed_ selects "Custom"
    show_added();
}

void ResampleTargetDialog::show_added() {
    if (ok_ == nullptr) {
        return;  // Still under construction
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
    // On tall aspect ratios, one width step (2 px) changes height by more than 2 px;
    // nudge width explicitly so clicking the height spin-box arrows does not get stuck.
    if (size.second == shown_.second) {
        size = resample_size_for_width(size.first + (height > shown_.second ? 2 : -2), reference_);
    }
    show_size(size);
}

}  // namespace vml::app
