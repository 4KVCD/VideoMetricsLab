// The form that adds a resolution test: a width or a height typed gives the
// other, and the test the row will have.
#include <QApplication>
#include <QComboBox>
#include <QLabel>
#include <QPushButton>
#include <QSpinBox>

#include <gtest/gtest.h>

#include "resample_target_dialog.h"
#include "widgets.h"

namespace vml::app {
namespace {

TEST(ResampleTargetDialog, AWidthOrHeightTypedGivesTheOther) {
    ResampleTargetDialog dialog({3840, 2160}, "lanczos", nullptr);
    auto* width = dialog.findChild<QSpinBox*>("resample_width");
    auto* height = dialog.findChild<QSpinBox*>("resample_height");
    ASSERT_NE(width, nullptr);
    ASSERT_NE(height, nullptr);

    height->setValue(720);  // as Return, or leaving the box, enters it
    EXPECT_EQ(width->value(), 1280);
    EXPECT_EQ(dialog.target().label, "720p");
    EXPECT_EQ(dialog.target().scaler, "lanczos");

    width->setValue(1003);  // odd: the nearest even number, a half to even
    EXPECT_EQ(width->value(), 1004);
    EXPECT_EQ(height->value(), 564);
    EXPECT_EQ(dialog.target().width, 1004);
    EXPECT_EQ(dialog.target().label, "1004w");
}

// On a tall picture one step of the width moves the height by more than the
// arrows' 2, so the arrows must move the width.
TEST(ResampleTargetDialog, TheHeightsArrowsMoveItOnATallPicture) {
    ResampleTargetDialog dialog({1080, 1920}, "bicubic", nullptr);
    auto* height = dialog.findChild<QSpinBox*>("resample_height");
    ASSERT_NE(height, nullptr);
    height->setValue(1280);
    for (int step = 1; step <= 10; ++step) {
        const int shown = height->value();
        height->stepUp();
        EXPECT_GT(height->value(), shown) << "step " << step;
    }
}

// A test the reference has already (its width with its scaling algorithm)
// is not offered: its listed size is disabled with "already added" beside
// it, and the dialog opens on another; the same size with another
// algorithm is offered. A size typed that it has says so under the boxes,
// and OK is disabled until another is chosen.
TEST(ResampleTargetDialog, ATestAddedAlreadyIsNotOffered) {
    const auto added = [](const ResampleTarget& target) { return target.width == 1920 && target.scaler == "lanczos"; };
    ResampleTargetDialog dialog({3840, 2160}, "lanczos", nullptr, added);
    auto* sizes = dialog.findChildren<QComboBox*>().value(0);
    auto* width = dialog.findChild<QSpinBox*>("resample_width");
    auto* line = dialog.findChild<QLabel*>("resample_added");
    QPushButton* ok = nullptr;
    for (QPushButton* button : dialog.findChildren<QPushButton*>()) {
        ok = button->text() == "OK" ? button : ok;
    }
    ASSERT_NE(sizes, nullptr);
    ASSERT_NE(width, nullptr);
    ASSERT_NE(line, nullptr);
    ASSERT_NE(ok, nullptr);
    const int full_hd = sizes->findText("1080p");
    ASSERT_GE(full_hd, 0);
    const auto offered = [sizes](int index) {
        return (sizes->model()->index(index, 0).flags() & Qt::ItemIsEnabled) != 0;
    };
    EXPECT_FALSE(offered(full_hd));
    EXPECT_EQ(sizes->itemData(full_hd, choice_note_role).toString(), "already added");
    EXPECT_NE(dialog.target().width, 1920);  // opened on another size
    EXPECT_TRUE(line->isHidden());
    EXPECT_TRUE(ok->isEnabled());

    auto* algorithms = dialog.findChildren<QComboBox*>().value(1);
    ASSERT_NE(algorithms, nullptr);
    dialog.show();
    const QRect below = algorithms->geometry();
    width->setValue(1920);  // typed
    EXPECT_FALSE(line->isHidden());
    EXPECT_FALSE(ok->isEnabled());
    QApplication::sendPostedEvents(nullptr, QEvent::LayoutRequest);
    EXPECT_EQ(algorithms->geometry(), below);  // the line's room was kept: nothing under it moves
    algorithms->setCurrentText("bicubic");  // the same size by another algorithm is another test
    EXPECT_TRUE(offered(full_hd));
    EXPECT_FALSE(sizes->itemData(full_hd, choice_note_role).isValid());
    EXPECT_TRUE(line->isHidden());
    EXPECT_TRUE(ok->isEnabled());
    dialog.hide();
}

}  // namespace
}  // namespace vml::app
