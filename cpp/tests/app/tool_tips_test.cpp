#include <QLabel>
#include <QTextDocument>

#include <gtest/gtest.h>

#include "widgets.h"

namespace vml::app {
namespace {

// Qt wraps rich text. Preserve literal markup and line breaks when converting plain text.
TEST(ToolTips, LongPlainTooltipsWrap) {
    const QString long_tip =
        "After each video is scored, saves its weak segments by the rules above as JSON and CSV, named after the "
        "video (<video>.vmaf.segments.json).\nExisting files of the same names are replaced.";
    WrapLongToolTips filter(nullptr);
    QLabel label;
    label.setToolTip(long_tip);
    EXPECT_TRUE(Qt::mightBeRichText(label.toolTip()));
    QTextDocument shown;
    shown.setHtml(label.toolTip());
    EXPECT_EQ(shown.toPlainText(), long_tip);

    const QString rich = "<p>Already <b>rich</b> text, which Qt wraps, and which is long enough to wrap on its own</p>";
    for (const auto& tip : {QStringLiteral("Open the log folder"), rich, QString()}) {
        label.setToolTip(tip);
        EXPECT_EQ(label.toolTip(), tip);
    }
}

}  // namespace
}  // namespace vml::app
