#include "video_lines.h"

#include "label_widgets.h"
#include "theme.h"

#include <QEvent>
#include <QFontMetrics>
#include <QGridLayout>
#include <QLabel>
#include <QPainter>

#include <algorithm>
#include <array>
#include <cstddef>
#include <utility>

namespace vml::app {

namespace {

// Its lines, and the gap above the next video's
constexpr int rows_of_a_video = 1 + VideoLines::most_below + 1;

enum Column { name_column, bar_column, percent_column, beside_column };

// A thin bar without a figure of its own: the percent beside it is text, which a screen reader reads when it is asked.
// (It is told each change of a QProgressBar, and NVDA beeps at each.)
class ThinBar : public QWidget {
public:
    ThinBar() { setFixedSize(theme::scaled(220), theme::scaled(6)); }

    void set_done(double done) {
        if (done != done_) {
            done_ = done;
            update();
        }
    }

protected:
    void paintEvent(QPaintEvent* /*event*/) override {
        QPainter painter(this);
        painter.setRenderHint(QPainter::Antialiasing);
        painter.setPen(Qt::NoPen);
        const double round = height() / 2.0;
        painter.setBrush(theme::modern_colour("border_strong", theme::is_dark()));
        painter.drawRoundedRect(rect(), round, round);
        if (done_ <= 0) {
            return;
        }
        // Never narrower than its round ends, so that a start is seen
        QRectF full(rect());
        full.setWidth(std::max<double>(height(), width() * std::min(done_, 1.0)));
        if (layoutDirection() == Qt::RightToLeft) {
            full.moveRight(width());
        }
        painter.setBrush(palette().color(QPalette::Highlight));
        painter.drawRoundedRect(full, round, round);
    }

private:
    double done_ = 0;
};

}  // namespace

// One video's place: its widgets, made once, hidden while no video has it.
struct VideoLines::Row {
    ElidedLabel* name = new ElidedLabel;
    ThinBar* bar = new ThinBar;
    QLabel* percent = new QLabel;
    ElidedLabel* beside = new ElidedLabel;
    std::array<ElidedLabel*, most_below> below{};
    int at = 0;                          // the grid's row of its first line
    Column beside_from = beside_column;  // where `beside` starts
};

VideoLines::VideoLines(int most, QWidget* parent) : QWidget(parent), grid_(new QGridLayout(this)) {
    grid_->setContentsMargins(0, 0, 0, 0);
    grid_->setHorizontalSpacing(theme::scaled(12));
    grid_->setVerticalSpacing(theme::scaled(1));
    grid_->setColumnStretch(beside_column, 1);
    for (int index = 0; index < most; ++index) {
        auto row = std::make_unique<Row>();
        row->at = index * rows_of_a_video;
        row->name->set_elide_mode(Qt::ElideMiddle);
        theme::style(row->name, "color: {run_line}; font-weight: 600;");
        theme::style(row->percent, "color: {run_line};");
        theme::style(row->beside, "color: {run_line};");
        row->percent->setAlignment(Qt::AlignRight | Qt::AlignVCenter);
        grid_->addWidget(row->name, row->at, name_column);
        grid_->addWidget(row->bar, row->at, bar_column, Qt::AlignVCenter);
        grid_->addWidget(row->percent, row->at, percent_column);
        grid_->addWidget(row->beside, row->at, beside_column);
        for (int line = 0; line < most_below; ++line) {
            auto* const label = new ElidedLabel;
            label->set_elide_mode(Qt::ElideMiddle);  // its figures stand at the end
            theme::style(label, "color: {muted};");
            grid_->addWidget(label, row->at + 1 + line, name_column, 1, beside_column + 1);
            row->below[static_cast<std::size_t>(line)] = label;
        }
        show(*row, nullptr);
        rows_.push_back(std::move(row));
    }
    for (QLabel* label : findChildren<QLabel*>()) {
        label->installEventFilter(this);
    }
}

VideoLines::~VideoLines() = default;

void VideoLines::set(int index, VideoLine line) {
    if (const auto shown = lines_.find(index); shown != lines_.end()) {
        while (line.below.size() < shown->second.below.size()) {
            line.below.append(QString());
        }
        if (shown->second == line) {
            return;
        }
    }
    lines_[index] = std::move(line);
    show_lines();
}

void VideoLines::close(int index) {
    if (lines_.erase(index) > 0) {
        show_lines();
    }
}

void VideoLines::clear() {
    lines_.clear();
    show_lines();
}

void VideoLines::show_lines() {
    auto line = lines_.begin();
    for (const std::unique_ptr<Row>& row : rows_) {
        show(*row, line != lines_.end() ? &(line++)->second : nullptr);
    }
    fit_columns();
}

void VideoLines::show(Row& row, const VideoLine* line) {
    const bool has_bar = line != nullptr && line->done.has_value();
    const bool has_percent = line != nullptr && !line->percent.isEmpty();
    if (line != nullptr) {  // before they are shown, so that no row appears with another video's
        row.name->set_text(line->name);
        row.bar->set_done(line->done.value_or(0));
        row.percent->setText(line->percent);
        row.beside->set_text(line->beside);
        // Words without a percent stand right after the bar, and without a bar right after the name
        const Column from = has_percent ? beside_column : has_bar ? percent_column : bar_column;
        if (from != row.beside_from) {
            row.beside_from = from;
            grid_->removeWidget(row.beside);
            grid_->addWidget(row.beside, row.at, from, 1, beside_column + 1 - from);
        }
    }
    for (qsizetype at = 0; at < most_below; ++at) {
        ElidedLabel* const label = row.below[static_cast<std::size_t>(at)];
        const bool has_line = line != nullptr && at < line->below.size();
        label->set_text(has_line ? line->below[at] : QString());
        label->setVisible(has_line);
    }
    row.name->setVisible(line != nullptr);
    row.beside->setVisible(line != nullptr);
    row.bar->setVisible(has_bar);
    row.percent->setVisible(has_percent);
    if (row.at > 0) {
        grid_->setRowMinimumHeight(row.at - 1, line != nullptr ? theme::scaled(6) : 0);
    }
}

void VideoLines::fit_columns() {
    int widest = 0;
    for (const std::unique_ptr<Row>& row : rows_) {
        if (!row->name->isHidden()) {
            row->name->ensurePolished();
            row->percent->ensurePolished();
            widest = std::max(widest, row->name->fontMetrics().horizontalAdvance(row->name->full_text()) + 2);
            grid_->setColumnMinimumWidth(percent_column, row->percent->fontMetrics().horizontalAdvance("100.0%"));
        }
    }
    grid_->setColumnMinimumWidth(name_column, std::min(widest, width() * 2 / 5));
}

void VideoLines::resizeEvent(QResizeEvent* event) {
    QWidget::resizeEvent(event);
    fit_columns();
}

bool VideoLines::eventFilter(QObject* watched, QEvent* event) {
    return event->type() == QEvent::ToolTip || QWidget::eventFilter(watched, event);
}

void VideoLines::changeEvent(QEvent* event) {
    QWidget::changeEvent(event);
    if (event->type() == QEvent::FontChange || event->type() == QEvent::StyleChange) {
        fit_columns();
    }
}

}  // namespace vml::app
