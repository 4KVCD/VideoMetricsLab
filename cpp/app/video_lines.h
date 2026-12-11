// The running videos under the Run button, some lines each: the video's name, its bar, its percent and the time left (or
// what happens instead); below them what the CPU and the GPU do for it, and where it is decoded. The columns are the
// same for all of them, so that the bars and the figures stand under one another. A new text never moves what is below:
// a video keeps all the lines it once had, whatever they say. Nothing is said in a tooltip.
#pragma once

#include <QString>
#include <QStringList>
#include <QWidget>

#include <map>
#include <memory>
#include <optional>
#include <vector>

class QGridLayout;

namespace vml::app {

// What one video's lines say, every text as it is drawn.
struct VideoLine {
    QString name;
    std::optional<double> done{};  // 0 to 1: how full its bar is; none: no bar (its number of frames is not known)
    QString percent{};             // empty before the first frame
    QString beside{};              // the time left, or what happens
    QStringList below{};           // a line each, at most most_below
    bool operator==(const VideoLine&) const = default;
};

class VideoLines : public QWidget {
    Q_OBJECT

public:
    static constexpr int most_below = 3;  // the CPU's, the GPU's and the decoders'

    // Room for `most` videos at a time.
    explicit VideoLines(int most, QWidget* parent = nullptr);
    ~VideoLines() override;

    // What video `index` says now: its lines stand in the videos' order.
    void set(int index, VideoLine line);
    // Video `index` is over: the later ones move up.
    void close(int index);
    void clear();

protected:
    void resizeEvent(QResizeEvent* event) override;
    void changeEvent(QEvent* event) override;
    // No tooltip, a cut text's neither: its labels' are kept from showing.
    bool eventFilter(QObject* watched, QEvent* event) override;

private:
    struct Row;

    // Each row shows its video's line, those without a video hidden.
    void show_lines();
    // `row` shows `line`; null: no video has it.
    void show(Row& row, const VideoLine* line);
    // The names' column as wide as the widest name shown, or cut; the figures' as wide as the widest figure.
    void fit_columns();

    QGridLayout* grid_;
    std::vector<std::unique_ptr<Row>> rows_;
    std::map<int, VideoLine> lines_;
};

}  // namespace vml::app
