// The running videos' lines (video_lines.h).

#include <gtest/gtest.h>

#include <QLabel>

#include "video_lines.h"

namespace vml::app {
namespace {

// Whatever a video says, also where it has fewer lines to say than before, its lines keep their height, so that nothing
// below them moves; a video that ends gives its place to the next.
TEST(VideoLines, ANewTextMovesNothing) {
    VideoLines lines(2);
    const VideoLine starts{.name = "film a.mkv", .done = 0.0, .beside = "Starting", .below = {"CPU metrics: PSNR", "Decoder"}};
    const VideoLine runs{.name = "film a.mkv",
                         .done = 0.382,
                         .percent = "38.2%",
                         .beside = "0:02:10 remaining",
                         .below = {"CPU metrics: PSNR   38.2%", QString()}};
    const VideoLine counts{.name = "film a.mkv", .percent = "1,200 frames done", .below = {"CPU metrics: PSNR"}};
    const VideoLine finishes{.name = "film a.mkv", .done = 0.999, .percent = "99.9%", .beside = "Finishing"};
    const VideoLine waits{.name = "film b.mkv", .done = 0.0, .beside = "Waiting for its turn", .below = {"CPU metrics", "GPU metrics", "Decoder"}};

    lines.set(0, starts);
    const int one = lines.sizeHint().height();
    for (const VideoLine& line : {runs, counts, finishes}) {
        lines.set(0, line);
        EXPECT_EQ(lines.sizeHint().height(), one) << line.beside.toStdString();
    }
    lines.set(1, waits);
    EXPECT_GE(lines.sizeHint().height(), 2 * one);
    EXPECT_GE(lines.sizeHint().height(), 2 * one);
    lines.close(0);
    EXPECT_LT(lines.sizeHint().height(), 2 * one);
    QStringList shown;
    for (const QLabel* label : lines.findChildren<QLabel*>()) {
        if (label->isVisibleTo(&lines)) {
            shown.append(label->text());
        }
    }
    EXPECT_TRUE(shown.contains(waits.name) && shown.contains(waits.beside)) << shown.join("|").toStdString();
    EXPECT_FALSE(shown.contains(finishes.name) || shown.contains(finishes.percent));
}

}  // namespace
}  // namespace vml::app
