// Layout helpers: ScrollingPage (auto-scrolling tab wrapper), FlowLayout
// (wrapping horizontal layout with optional separators and right-aligned end group),
// and WrapRow (fixed-height wrapper around FlowLayout).
#pragma once

#include <QLayout>
#include <QList>
#include <QScrollArea>
#include <QWidget>

class QFormLayout;

namespace vml::app {

int control_spacing(const QWidget* parent, Qt::Orientation axis);
void add_labelled_field(QFormLayout* form, const QString& title, QWidget* field);

// Scrollable tab page wrapper that fills the tab seamlessly when space permits
// and scrolls automatically to keep newly focused controls in view.
class ScrollingPage : public QScrollArea {
    Q_OBJECT

public:
    explicit ScrollingPage(QWidget* page);
    ~ScrollingPage() override;

private:
    void show_focus(QWidget* old, QWidget* now);
};

// Wrapping horizontal layout whose minimum width is its widest item rather than
// the sum of all items. Supports grouped sub-layouts, line-break-aware
// separators, and a trailing right-aligned group.
class FlowLayout : public QLayout {
public:
    FlowLayout() = default;
    ~FlowLayout() override;
    FlowLayout(const FlowLayout&) = delete;
    FlowLayout& operator=(const FlowLayout&) = delete;

    // Adds a child layout whose items stay together on one line.
    void addLayout(QLayout* layout);
    // Keeps the item added last on one line with the item added next: where the two do
    // not both fit beside what comes before them, the first of them starts a new line.
    void keep_with_next();
    // Adds a separator widget that is automatically hidden at line breaks.
    void add_separator(QWidget* separator);
    // Adds a trailing group anchored to the right end of the final line (wrapping
    // to its own line if it cannot fit at minimum width; expands if horizontally expanding).
    void add_end(QLayout* layout);

    void addItem(QLayoutItem* item) override;
    int count() const override { return static_cast<int>(items_.size()); }
    QLayoutItem* itemAt(int index) const override;
    QLayoutItem* takeAt(int index) override;
    Qt::Orientations expandingDirections() const override { return {}; }
    bool hasHeightForWidth() const override { return true; }
    int heightForWidth(int width) const override;
    QSize minimumSize() const override;
    QSize sizeHint() const override;
    void setGeometry(const QRect& rect) override;

private:
    int gap() const;
    int line_gap() const;
    // Computes wrapped layout in `rect` (applying geometries when `place` is true); returns total height.
    int lay_out(const QRect& rect, bool place) const;

    QList<QLayoutItem*> items_;
    QList<const QLayoutItem*> separators_;
    QList<const QLayoutItem*> kept_with_next_;
    QLayoutItem* end_ = nullptr;
};

// Wraps a FlowLayout while reporting a plain fixed height for its current width
// (hasHeightForWidth() == false). Avoids Qt's height-for-width propagation
// causing parent scroll areas to request preferred height instead of minimum height.
class WrapRow : public QWidget {
    Q_OBJECT

public:
    explicit WrapRow(QWidget* parent = nullptr);

    FlowLayout* flow() const { return flow_; }

    bool hasHeightForWidth() const override { return false; }
    QSize sizeHint() const override;
    QSize minimumSizeHint() const override;

protected:
    void resizeEvent(QResizeEvent* event) override;

private:
    int height_at(int width) const;

    FlowLayout* flow_ = nullptr;
    int fitted_height_ = -1;  // Last height reported to the parent layout.
};

}  // namespace vml::app
