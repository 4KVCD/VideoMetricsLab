// This program shares one window. Exercise light before switching the app's
// style. VML_TEST_ON_SCREEN=1 enables dark where offscreen Qt cannot.
#include <QAbstractButton>
#include <QAbstractSpinBox>
#include <QAccessible>
#include <QCheckBox>
#include <QApplication>
#include <QComboBox>
#include <QDir>
#include <QBoxLayout>
#include <QFontDatabase>
#include <QFontInfo>
#include <QHelpEvent>
#include <QAbstractItemView>
#include <QGroupBox>
#include <QGridLayout>
#include <QHeaderView>
#include <QIcon>
#include <QImage>
#include <QLabel>
#include <QLineEdit>
#include <QMargins>
#include <QPainter>
#include <QPalette>
#include <QPushButton>
#include <QRegularExpression>
#include <QMouseEvent>
#include <QEnterEvent>
#include <QScreen>
#include <QSet>
#include <QSlider>
#include <QSpinBox>
#include <QScrollArea>
#include <QSplitter>
#include <QStyle>
#include <QStyleOption>
#include <QTabWidget>
#include <QTextDocument>
#include <QToolTip>
#include <QWidget>
#include <QTabBar>

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <string_view>
#include <vector>

#include "chart.h"
#include "keyboard.h"
#include "export_indicator.h"
#include "label_widgets.h"
#include "layout_widgets.h"
#include "main_window.h"
#include "options_panel.h"
#include "table_widgets.h"
#include "videos_table.h"
#include "row_cells.h"
#include "test_window.h"
#include "quick_save.h"
#include "rate_curve_chart.h"
#include "app_dialog.h"
#include "formatting.h"
#include "theme.h"
#include "video_lines.h"
#include "vml/cvvdp.h"

namespace vml::app {
namespace {

const QColor accent("#4f8fe8");

QImage drawn_unscaled(QWidget& widget) {
    QImage image(widget.size(), QImage::Format_ARGB32_Premultiplied);
    image.fill(Qt::transparent);
    widget.render(&image);
    return image;
}

void settle() {
    QApplication::processEvents();
    QApplication::processEvents();  // moves the focus ring after focus changes
}

void snapshot(QWidget& widget, const QString& file) {
    const auto folder = qEnvironmentVariable("VML_UI_SNAPSHOTS");
    if (!folder.isEmpty()) widget.grab().save(QDir(folder).filePath(file));
}

// Qt silently discards unreadable rules unless its diagnostic is caught.
struct StyleDiagnostics {
    QtMessageHandler previous = qInstallMessageHandler([](QtMsgType type, const QMessageLogContext&, const QString& text) {
        if (type != QtDebugMsg && type != QtInfoMsg && !text.contains("propagateSizeHints")) {
            ADD_FAILURE() << text.toStdString();
        }
    });
    ~StyleDiagnostics() { qInstallMessageHandler(previous); }
};

class Appearance : public WindowTest {
protected:
    static void SetUpTestSuite() {
        // Let Qt report its offscreen font directory before we check stylesheet diagnostics.
        (void)QFontDatabase::families();
        // The offscreen Mac platform resolves its "Sans Serif" alias on first use.
        (void)QFontInfo(QApplication::font()).family();
        const StyleDiagnostics diagnostics;
        theme::apply_theme("light");
        theme::apply_appearance(accent);
        make_window(Settings::load(), {1600, 1000});
        ASSERT_NE(tabs_, nullptr);
        ASSERT_EQ(tabs_->tabText(0), "Videos");
        // Force lazy construction before checking all the window's controls.
        tabs_->setCurrentIndex(tab_settings);
        QApplication::processEvents();
        tabs_->setCurrentIndex(tab_videos);
        QApplication::processEvents();
    }

    // Restore the baseline for the next case even when Dark or Mocha ran
    // first. Keep the shared window alive across palette changes.
    void TearDown() override {
        if (theme::is_dark()) {
            theme::apply_theme("light");
            theme::apply_appearance(accent);
        }
    }

    static void check_look(bool dark) {
        const StyleDiagnostics diagnostics;
        ASSERT_EQ(theme::is_dark(), dark);
        const auto* metrics = window_->findChild<QGroupBox*>("metricSettings");
        ASSERT_NE(metrics, nullptr);
        EXPECT_EQ(metrics->layout()->contentsMargins(), QMargins());
        EXPECT_EQ(metrics->contentsRect().top(), 0);

        QWidget probes;
        auto* column = new QVBoxLayout(&probes);
        QBoxLayout* inside = nullptr;
        auto* card = theme::container("card", true, &inside);
        auto* child = new QLabel("inside");
        inside->addWidget(child);
        auto* primary = new QPushButton("Run");
        auto* toolbar = new QWidget;
        toolbar->setMinimumHeight(40);
        theme::set_role(primary, "primary");
        theme::set_role(toolbar, "toolbar");
        column->addWidget(card);
        column->addWidget(primary);
        column->addWidget(toolbar);
        probes.resize(400, 300);
        probes.show();
        QApplication::processEvents();
        EXPECT_GE(child->x(), 12);
        EXPECT_GE(child->y(), 10);
        EXPECT_EQ(drawn_unscaled(*primary).pixelColor(6, primary->height() / 2), accent);
        EXPECT_EQ(drawn_unscaled(*card).pixelColor(6, 20), theme::modern_colour("card", dark));
        EXPECT_EQ(drawn_unscaled(*toolbar).pixelColor(60, 20), theme::modern_colour("raised", dark));
    }

    static constexpr auto dark_unavailable =
        "This platform does not take the app's dark (Qt's offscreen one): run with VML_TEST_ON_SCREEN=1.";

    static bool draw_dark(const QString& look) {
        const bool switching_scheme = !theme::is_dark();
        theme::apply_theme("dark", "light", look);
        if (!theme::is_dark()) return false;
        // A change of look within Dark already refreshes the whole window.
        if (switching_scheme) theme::apply_appearance(accent);
        check_look(true);
        draw_tabs("modern-" + look);
        return true;
    }

    static void draw_tabs(const QString& name) {
        const StyleDiagnostics diagnostics;
        const auto folder = qEnvironmentVariable("VML_UI_SNAPSHOTS");
        for (int index = 0; index < tabs_->count(); ++index) {
            tabs_->setCurrentIndex(index);
            // grab() paints synchronously. Settle geometry without painting a second time.
            if (folder.isEmpty()) QApplication::sendPostedEvents(nullptr, QEvent::LayoutRequest);
            else QApplication::processEvents();
            auto* page = tabs_->currentWidget();
            ASSERT_TRUE(page->isVisible());
            // The check only examines the page. Keep full windows for requested snapshots.
            QWidget* target = folder.isEmpty() ? page : window_;
            const auto image = target->grab().toImage();
            ASSERT_FALSE(image.isNull());
            const auto origin = folder.isEmpty() ? QPoint() : page->mapTo(window_, QPoint());
            const auto at = [&](int x, int y) { return image.pixel((origin + QPoint(x, y)) * image.devicePixelRatio()); };
            const auto ground = at(8, 8);
            // The empty Worst Frames page may have just one line of centered text.
            // A sparse grid can miss every glyph at 175% scaling. Start at the center and stop at the first mark.
            const int height = page->height() - 24;
            bool painted = false;
            for (int row = 0; row < height && !painted; ++row) {
                const int y = 12 + (row + height / 2) % height;
                for (int x = 12; x < page->width() - 12 && !painted; ++x) painted = at(x, y) != ground;
            }
            EXPECT_TRUE(painted) << tabs_->tabText(index).toStdString();
            if (!folder.isEmpty()) {
                const auto tab = tabs_->tabText(index).toLower().replace(' ', '-').remove('&');
                image.save(QDir(folder).filePath(QString("%1-%2-%3.png").arg(name).arg(index + 1, 2, 10, QChar('0')).arg(tab)));
            }
        }
        tabs_->setCurrentIndex(0);
    }
};

TEST_F(Appearance, ModernLight) {
    check_look(false);
    const QImage bar = drawn_unscaled(*tabs_->tabBar());
    const QRect selected = tabs_->tabBar()->tabRect(0);
    const QRect other = tabs_->tabBar()->tabRect(1);
    const QColor ground = bar.pixelColor(selected.left() + 2, selected.center().y());  // the padding, not the text
    for (int y = 0; y < 3; ++y) {
        EXPECT_EQ(bar.pixelColor(selected.center().x(), y), ground) << "above the selected tab, row " << y;
        EXPECT_EQ(bar.pixelColor(other.center().x(), y), ground) << "above another tab, row " << y;
    }
}

// Drawing alone takes most of the time budget.
TEST_F(Appearance, EveryTabIsDrawnInModernLight) {
    ASSERT_FALSE(theme::is_dark());
    draw_tabs("modern-light");
}

// Nearest card, group or page. A combo popup belongs to its field.
QWidget* data_card(QWidget* view, QWidget* page) {
    const bool items = qobject_cast<QAbstractItemView*>(view) && !qobject_cast<QHeaderView*>(view);
    if (!items && !qobject_cast<ChartWidget*>(view) && !qobject_cast<RateCurveChart*>(view)) return nullptr;
    if (is_not_exported(view)) return nullptr;
    QWidget* card = page;
    for (auto* up = view->parentWidget(); up && up != page; up = up->parentWidget()) {
        if (qobject_cast<QComboBox*>(up)) return nullptr;
        if (card == page && (qobject_cast<QGroupBox*>(up) || up->property("vmlRole").toString() == "card")) card = up;
    }
    return card;
}

TEST_F(Appearance, WindowRolesAndDataCards) {
    EXPECT_EQ(window_->findChild<QSplitter*>(), nullptr);
    QSet<QString> styled;
    const QRegularExpression rule(R"re(\[vmlRole="([a-z]+)"\])re");
    for (bool dark : {false, true}) {
        auto it = rule.globalMatch(theme::modern_style_sheet(dark, accent));
        while (it.hasNext()) styled.insert(it.next().captured(1));
    }
    bool table = false, chart = false;
    QSet<QString> given;
    for (auto* widget : window_->findChildren<QWidget*>()) {
        const auto role = widget->property("vmlRole").toString();
        if (role.isEmpty()) continue;
        given.insert(role);
        EXPECT_TRUE(styled.contains(role)) << role.toStdString() << " on " << widget->metaObject()->className()
                                           << " " << widget->objectName().toStdString();
    }
    for (int i = 0; i < tabs_->count(); ++i) {
        if (tabs_->tabText(i) == "Settings") continue;
        auto* page = tabs_->widget(i);
        for (auto* view : page->findChildren<QWidget*>()) {
            if (auto* card = data_card(view, page)) {
                table |= qobject_cast<QTableView*>(view) != nullptr;
                chart |= qobject_cast<ChartWidget*>(view) != nullptr;
                EXPECT_NE(card->findChild<SaveButton*>(), nullptr)
                    << tabs_->tabText(i).toStdString() << " " << view->metaObject()->className()
                    << " " << view->objectName().toStdString() << " in " << card->objectName().toStdString();
            }
        }
    }
    EXPECT_TRUE(given.contains("primary"));
    EXPECT_TRUE(given.contains("card"));
    EXPECT_TRUE(table);
    EXPECT_TRUE(chart);
}

bool accessible_control(QWidget* widget) {
    auto* parent = widget->parentWidget();
    if (qobject_cast<QLineEdit*>(widget) && (qobject_cast<QAbstractSpinBox*>(parent) || qobject_cast<QComboBox*>(parent))) {
        return false;  // the enclosing field is the control
    }
    if (qobject_cast<QTabWidget*>(widget) || widget->metaObject() == &QScrollArea::staticMetaObject) return false;
    return (widget->focusPolicy() & Qt::TabFocus) || qobject_cast<QAbstractButton*>(widget) ||
           qobject_cast<ExportIndicator*>(widget) || widget->property("vmlRole").toString() == "tile";
}

TEST_F(Appearance, ControlsHaveAccessibleNamesAndRolesOnEveryTab) {
    auto* indicator = window_->findChild<ExportIndicator*>();
    auto* status = window_->findChild<ElidedLabel*>("statusLine");
    ASSERT_NE(indicator, nullptr);
    ASSERT_NE(status, nullptr);
    const QString note = "Saved example.csv";
    indicator->show_note(note, ExportIndicator::Note::kept);
    EXPECT_EQ(indicator->accessibleName(), note);
    QSet<QWidget*> seen;
    for (int i = 0; i < tabs_->count(); ++i) {
        tabs_->setCurrentIndex(i);
        EXPECT_EQ(status->isVisibleTo(window_), i == 0) << tabs_->tabText(i).toStdString();
        QApplication::processEvents();
        for (auto* widget : window_->findChildren<QWidget*>()) {
            if (!widget->isVisible() || seen.contains(widget) || !accessible_control(widget)) continue;
            seen.insert(widget);
            auto* control = QAccessible::queryAccessibleInterface(widget);
            const auto name = control ? control->text(QAccessible::Name).trimmed() : QString();
            const auto role = control ? control->role() : QAccessible::NoRole;
            if (name.isEmpty() || role == QAccessible::NoRole || role == QAccessible::Client) {
                QStringList names;
                for (auto* p = widget; p; p = p->parentWidget()) {
                    if (!p->objectName().isEmpty()) names << p->objectName();
                }
                ADD_FAILURE() << tabs_->tabText(i).toStdString() << " " << widget->metaObject()->className()
                              << " " << names.join('/').toStdString() << " " << widget->toolTip().left(40).toStdString()
                              << (name.isEmpty() ? " has no name" : " has no role");
            }
        }
    }
    tabs_->setCurrentIndex(0);
    EXPECT_TRUE(status->isVisibleTo(window_));
    indicator->dismiss_note(note);
    EXPECT_TRUE(seen.contains(button_saying(window_, "Calculate metrics")));
}

TEST(VideoLines, ProgressFillsFromTheReadingEdge) {
    VideoLines row(1);
    row.set(0, VideoLine{.name = "film", .done = 0.382});
    auto* grid = qobject_cast<QGridLayout*>(row.layout());
    ASSERT_NE(grid, nullptr);
    ASSERT_NE(grid->itemAtPosition(0, 1), nullptr);
    QWidget* bar = grid->itemAtPosition(0, 1)->widget();
    ASSERT_NE(bar, nullptr);
    QPalette colours = bar->palette();
    colours.setColor(QPalette::Highlight, Qt::magenta);
    bar->setPalette(colours);
    for (auto direction : {Qt::LeftToRight, Qt::RightToLeft}) {
        row.setLayoutDirection(direction);
        const QImage fill = drawn_unscaled(*bar);
        const auto lit = [&](int x) { return fill.pixelColor(x, fill.height() / 2) == QColor(Qt::magenta); };
        EXPECT_EQ(lit(fill.width() / 4), direction == Qt::LeftToRight);
        EXPECT_EQ(lit(3 * fill.width() / 4), direction == Qt::RightToLeft);
        EXPECT_FALSE(lit(fill.width() / 2));
    }
}

TEST(RowMarks, AreSaidAsWhatAClickDoes) {
    RowsModel rows;
    std::unique_ptr<FillColumnTable> table;
    VideosTable videos({.rows = rows,
                        .removal_locked = [] { return false; },
                        .highlighted = [] { return true; },
                        .before_best_worst = [] {}});
    videos.build({}, [] {});
    table.reset(&videos.table());
    for (const auto* path : {"first.mkv", "second.mkv"}) {
        auto row = std::make_shared<RowData>();
        row->path = path;
        const int index = videos.append(row);
        videos.show_metric_cells(index, [index](const MetricColumn& column) {
            MetricCellLook look;
            if (column.column == col_psnr) {
                look.kind = MetricCellLook::Kind::score;
                look.score = index == 0 ? 30.0 : 40.0;
                look.text = QString::number(*look.score);
            }
            return look;
        });
    }
    const QPersistentModelIndex first = videos.index(0, col_remove);
    ASSERT_TRUE(videos.reorder({1, 0}));
    EXPECT_TRUE(videos.index(0, col_remove).data(Qt::AccessibleTextRole).toString().contains("second.mkv"));
    EXPECT_EQ(first.row(), 1);
    EXPECT_TRUE(first.data(Qt::AccessibleTextRole).toString().contains("first.mkv"));
    EXPECT_TRUE(first.data().toString().isEmpty());  // nothing drawn under the mark

    // Check the actual selected-cell paint after a reorder, before any timer can run.
    videos.apply_best_worst();
    const auto highlight = [&](int row) {
        const auto cell = videos.index(row, col_psnr);
        QImage image(160, 36, QImage::Format_ARGB32_Premultiplied);
        image.fill(Qt::transparent);
        QStyleOptionViewItem option;
        option.initFrom(table.get());
        option.widget = table.get();
        option.rect = image.rect();
        option.state = QStyle::State_Enabled | QStyle::State_Selected;
        QPainter painter(&image);
        table->itemDelegateForIndex(cell)->paint(&painter, option, cell);
        return image.pixelColor(image.width() - 8, image.height() / 2);
    };
    EXPECT_EQ(highlight(0), theme::color("best"));
    EXPECT_EQ(highlight(1), theme::color("worst"));
}

// Watch only the ring itself for restacking or painting, or a tab and its
// children for the first paint after a switch.
struct PaintCount : QObject {
    QWidget* page = nullptr;
    int count = 0;
    bool eventFilter(QObject* watched, QEvent* event) override {
        if (!page) {
            if (event->type() == QEvent::Paint || event->type() == QEvent::ZOrderChange) ++count;
        } else if (event->type() == QEvent::Paint) {
            auto* widget = qobject_cast<QWidget*>(watched);
            if (widget && (widget == page || page->isAncestorOf(widget))) ++count;
        }
        return false;
    }
};

void left_press(QWidget& widget, QPointF press, QPointF release) {
    QMouseEvent down(QEvent::MouseButtonPress, press, widget.mapToGlobal(press), Qt::LeftButton, Qt::LeftButton,
                     Qt::NoModifier);
    QApplication::sendEvent(&widget, &down);
    QMouseEvent up(QEvent::MouseButtonRelease, release, widget.mapToGlobal(release), Qt::LeftButton, Qt::NoButton,
                   Qt::NoModifier);
    QApplication::sendEvent(&widget, &up);
}

TEST_F(Appearance, KeyboardFocusAndTheSwitchOutOfVideoCompare) {
    ASSERT_TRUE(activate(window_));
    tabs_->setCurrentIndex(0);
    QPushButton* add = button_saying(window_, "Add files");
    ASSERT_NE(add, nullptr);
    add->clearFocus();  // focused anew
    add->setFocus(Qt::TabFocusReason);
    settle();
    ASSERT_TRUE(keyboard::focus_visible());
    keyboard::FocusRing* ring = keyboard::ring_in(window_);
    ASSERT_NE(ring, nullptr);
    ASSERT_TRUE(ring->isVisible());
    const QRect button(add->mapTo(window_, QPoint()), add->size());
    const int out = keyboard::FocusRing::gap + keyboard::FocusRing::width;
    EXPECT_EQ(ring->geometry(), button.adjusted(-out, -out, out, out));
    // Drawn in the accent, along the middle of its top edge, over what is under it.
    const QImage drawn = drawn_unscaled(*window_);
    EXPECT_EQ(drawn.pixelColor(button.center().x(), button.top() - out), accent);
    EXPECT_EQ(drawn.pixelColor(button.center().x(), button.top() - out + 1), accent);
    settle();
    PaintCount paints;
    ring->installEventFilter(&paints);
    ring->follow(add);
    settle();
    EXPECT_EQ(paints.count, 0);
    ring->removeEventFilter(&paints);
    left_press(*add, {4, 4}, {-50, -50});  // release off the button to avoid a dialog
    settle();
    EXPECT_FALSE(keyboard::focus_visible());
    EXPECT_FALSE(ring->isVisible());

    // Ctrl+4 hands focus to a control without making Space click it.
    add->clearFocus();
    add->setFocus(Qt::TabFocusReason);
    settle();
    ASSERT_TRUE(keyboard::focus_visible());
    tabs_->setCurrentIndex(3);  // Video Compare, as Ctrl+4 opens it
    settle();
    ASSERT_NE(QApplication::focusWidget(), add);
    EXPECT_TRUE(tabs_->currentWidget()->isAncestorOf(QApplication::focusWidget()));  // handed over, as Qt has it
    EXPECT_FALSE(keyboard::focus_visible());
    tabs_->tabBar()->setFocus(Qt::BacktabFocusReason);  // Shift+Tab shows it again
    settle();
    EXPECT_TRUE(keyboard::focus_visible());

    // KI-24. Leaving the native video window must repaint before the event loop runs.
    paints.page = tabs_->widget(1);
    paints.count = 0;
    qApp->installEventFilter(&paints);
    tabs_->setCurrentIndex(1);
    qApp->removeEventFilter(&paints);
    EXPECT_GT(paints.count, 0);
    tabs_->setCurrentIndex(0);
    settle();
}

bool has_warning_ink(const QImage& image) {
    const auto ink = theme::color("stale");
    for (int y = 0; y < image.height(); ++y) {
        for (int x = 0; x < image.width(); ++x) {
            const auto c = image.pixelColor(x, y);
            if (c.alpha() > 200 && std::abs(c.red() - ink.red()) < 24 && std::abs(c.green() - ink.green()) < 24 &&
                std::abs(c.blue() - ink.blue()) < 24) return true;
        }
    }
    return false;
}

TEST_F(Appearance, RunWarningsAndLongStatusMessagesFitTheWindow) {
    auto* note = window_->findChild<WarningNote*>("runNotice");
    ASSERT_NE(note, nullptr);
    EXPECT_TRUE(note->text().isEmpty());
    const auto* calculate = button_saying(window_, "Calculate metrics");
    ASSERT_NE(calculate, nullptr);
    EXPECT_LE(calculate->width(), calculate->sizeHint().width() + 8);
    auto* glyph = note->findChild<WarningGlyph*>();
    auto* text = note->findChild<QLabel*>("warningNoteText");
    ASSERT_NE(glyph, nullptr);
    ASSERT_NE(text, nullptr);
    EXPECT_FALSE(glyph->isVisible());
    const QString warning = "Encode.mkv is 4.400 s shorter than the reference (2:10:04.8).";
    note->set_text(warning, "names");
    QApplication::processEvents();
    EXPECT_TRUE(glyph->isVisible());
    EXPECT_EQ(note->text(), warning);
    EXPECT_TRUE(has_warning_ink(glyph->grab().toImage()));
    EXPECT_TRUE(text->styleSheet().startsWith("#warningNoteText")) << text->styleSheet().toStdString();
    note->set_text("Ready", {}, false);
    EXPECT_FALSE(glyph->isVisible());
    EXPECT_EQ(note->text(), "Ready");
    note->clear();
    EXPECT_FALSE(glyph->isVisible());
    EXPECT_TRUE(note->text().isEmpty());
    const auto icon = warning_icon().pixmap(16, 16).toImage();
    EXPECT_TRUE(has_warning_ink(icon));

    auto* status = window_->findChild<ElidedLabel*>("statusLine");
    auto* indicator = window_->findChild<ExportIndicator*>();
    ASSERT_NE(status, nullptr);
    ASSERT_NE(indicator, nullptr);
    const int widest = window_->minimumSizeHint().width();
    const QString going_on = QStringLiteral("Reading Y:/") + QString(600, 'x');
    const QString done = QStringLiteral("Graphs exported to Y:/") + QString(600, 'y');
    status->set_text(going_on);
    indicator->show_note(done, ExportIndicator::Note::kept);
    QApplication::processEvents();
    EXPECT_LE(window_->minimumSizeHint().width(), widest);
    EXPECT_EQ(status->toolTip(), going_on);
    snapshot(*window_, "status-line-long.png");
    indicator->dismiss_note(done);
    status->clear_text();
}

TEST(LengthWarning, TheDifferenceIsShownToTheMillisecond) {
    EXPECT_EQ(length_difference_string(1.0 / 24).toStdString(), "0.042 s");
    EXPECT_EQ(length_difference_string(10.0).toStdString(), "10.000 s");
    EXPECT_EQ(length_difference_string(59.9996).toStdString(), "0:01:00.000");  // a minute, as shown
    EXPECT_EQ(length_difference_string(7195.0).toStdString(), "1:59:55.000");
}

TEST_F(Appearance, VideosTableTakesTheSpareHeightAndFitsItsHeadings) {
    auto* scroll = tabs_->widget(0)->findChild<QScrollArea*>(QString(), Qt::FindDirectChildrenOnly);
    ASSERT_NE(scroll, nullptr);
    auto* page = scroll->widget();
    auto* options = page->findChild<OptionsPanel*>();
    auto* footer = page->findChild<QWidget*>("testsFooter");
    auto* table = page->findChild<FillColumnTable*>();
    auto* calculate = button_saying(window_, "Calculate metrics");
    ASSERT_NE(options, nullptr);
    ASSERT_NE(footer, nullptr);
    ASSERT_NE(table, nullptr);
    ASSERT_NE(calculate, nullptr);
    EXPECT_FALSE(scroll->isAncestorOf(calculate));
    EXPECT_LT(footer->minimumSizeHint().width(), footer->sizeHint().width());
    EXPECT_LE(footer->minimumSizeHint().width(), options->minimumSizeHint().width());
    window_->resize(1600, 900);
    QApplication::processEvents();
    const int options_before = options->height();
    const int table_before = table->height();
    const int page_before = page->height();
    const int window_before = window_->height();
    window_->resize(1600, 1200);
    QApplication::processEvents();
    // Cocoa clamps both requests to the same height on a laptop display.
    // Give the real scroll area the extra space without resizing the desktop.
    auto* layout = scroll->parentWidget()->layout();
    const QRect original = scroll->geometry();
    const bool clamped = window_->height() == window_before && window_before < 900;
    if (clamped) {
        ASSERT_NE(layout, nullptr);
        layout->setEnabled(false);
        scroll->resize(original.width(), original.height() + 300);
        QApplication::processEvents();
    }
    EXPECT_EQ(options->height(), options_before);
    EXPECT_GT(page->height(), page_before);
    EXPECT_EQ(table->height() - table_before, page->height() - page_before);
    if (clamped) {
        scroll->setGeometry(original);
        layout->setEnabled(true);
        layout->activate();
    }
    window_->resize(1600, 1000);
    QApplication::processEvents();

    window_->fit_to_style();
    QString long_heading;
    const auto* header = dynamic_cast<const CheckableHeaderView*>(table->horizontalHeader());
    ASSERT_NE(header, nullptr);
    int tallest = 0;
    for (const MetricColumn& item : metric_columns()) {
        const QSize needed = header->content_size(item.column);
        const bool hidden = table->isColumnHidden(item.column);
        const QString heading = table->model()->headerData(item.column, Qt::Horizontal).toString();
        ASSERT_FALSE(heading.isEmpty());
        if (std::string_view(item.key) == "psnr_yuv_mse") long_heading = heading;
        table->setColumnHidden(item.column, false);
        EXPECT_GE(table->columnWidth(item.column), needed.width())
            << heading.toStdString();
        table->setColumnHidden(item.column, hidden);
        tallest = std::max(tallest, needed.height());
    }
    EXPECT_GE(header->minimumHeight(), tallest);  // as tall as the tallest heading, shown or not
    EXPECT_EQ(long_heading.count(QLatin1Char('\n')), 1) << long_heading.toStdString();
    auto* gap = window_->findChild<QWidget*>("tableHeadingGap");
    ASSERT_NE(gap, nullptr);
    EXPECT_EQ(gap->height(), theme::scaled(8));
    EXPECT_EQ(gap->maximumHeight(), QWIDGETSIZE_MAX);  // not fixed
}

TEST_F(Appearance, TheOptionsPanelFitsAtEveryWidth) {
    auto* page = new QWidget;
    auto* layout = new QVBoxLayout(page);
    auto* panel = new OptionsPanel({GpuVendor::nvidia});
    layout->addWidget(new QWidget, 1);
    layout->addWidget(panel);
    ScrollingPage scrolled(page);
    panel->show_options(VmafOptions{}, {VmafOptions{}});
    const auto presets = cvvdp_presets("");
    ASSERT_FALSE(presets.empty());
    panel->show_cvvdp({presets.front().settings}, presets.front().name, "", true);
    scrolled.setUpdatesEnabled(!qEnvironmentVariableIsEmpty("VML_UI_SNAPSHOTS"));
    scrolled.resize(1000, 900);
    scrolled.show();
    const auto check_labels = [&] {
        QApplication::sendPostedEvents(nullptr, QEvent::LayoutRequest);
        for (const QLabel* label : panel->findChildren<QLabel*>()) {
            if (!label->isVisibleTo(panel) || !label->wordWrap() || label->text().isEmpty()) continue;
            EXPECT_GE(label->height(), label->heightForWidth(label->width())) << label->text().toStdString();
        }
    };
    check_labels();  // The automatic description includes the preset name.
    panel->show_cvvdp({presets.back().settings}, presets.back().name, "", false);
    const auto bottom = [&](QWidget* box) { return box->mapTo(panel, box->rect().bottomLeft()).y(); };
    for (const int width : {1000, 1240, 1720}) {
        SCOPED_TRACE(width);
        scrolled.resize(width, 900);
        check_labels();
        const int level = bottom(panel->crop_combo->parentWidget());
        EXPECT_EQ(bottom(panel->gpu_checkbox->parentWidget()), level);
        EXPECT_EQ(bottom(panel->cvvdp_preset_combo->parentWidget()), level);
        if (panel->range_start_edit->y() != panel->range_end_edit->y()) {
            EXPECT_EQ(panel->range_start_edit->x(), panel->range_end_edit->x());
        }
        snapshot(*panel, QString("options-%1.png").arg(width));
    }
}

// Detect the left inset of rendered text or a chevron, allowing for antialiasing.
int first_ink(const QImage& image, const QRect& area, const QColor& background) {
    for (int x = area.left(); x <= area.right(); ++x) {
        for (int y = area.top(); y <= area.bottom(); ++y) {
            const QColor c = image.pixelColor(x, y);
            if (std::abs(c.red() - background.red()) + std::abs(c.green() - background.green()) +
                    std::abs(c.blue() - background.blue()) > 90) {
                return x;
            }
        }
    }
    return -1;
}

TEST_F(Appearance, PointerControls) {
    QSlider slider(Qt::Horizontal);
    slider.setRange(0, 1000);
    slider.resize(400, 24);
    slider.show();
    QApplication::processEvents();
    const QPointF at(300, 12);  // three quarters along
    left_press(slider, at, at);
    EXPECT_NEAR(slider.value(), 750, 30);  // not 10, one page step

    QWidget host;
    auto* combo = new QComboBox(&host);
    const QString longest = QStringLiteral("An entry much longer than the field it is chosen in");
    combo->addItems({QStringLiteral("0 short"), longest});
    combo->setGeometry(10, 10, 140, 28);
    auto* spin = new QSpinBox(&host);
    spin->setGeometry(10, 50, 140, 28);
    host.resize(400, 300);
    host.show();
    QApplication::processEvents();
    ASSERT_TRUE(activate(&host));
    combo->setFocus(Qt::MouseFocusReason);
    QApplication::processEvents();
    ASSERT_TRUE(combo->hasFocus());
    EXPECT_NE(drawn_unscaled(*combo).pixelColor(combo->width() / 2, 0), accent);  // its top border, as unfocused
    const QPointF over(5, 12);
    QEnterEvent enter(over, combo->mapTo(&host, over), combo->mapToGlobal(over));
    QApplication::sendEvent(combo, &enter);
    const auto hovered = drawn_unscaled(*combo);
    QEvent leave(QEvent::Leave);
    QApplication::sendEvent(combo, &leave);
    QStyle* style = combo->style();
    const QRect field = combo->rect();

    QStyleOptionComboBox option;
    option.initFrom(combo);
    option.subControls = QStyle::SC_All;
    EXPECT_EQ(style->styleHint(QStyle::SH_ComboBox_Popup, &option, combo), 0);
    const QRect arrow = style->subControlRect(QStyle::CC_ComboBox, &option, QStyle::SC_ComboBoxArrow, combo);
    EXPECT_TRUE(field.adjusted(1, 1, -1, -1).contains(arrow)) << arrow.x() << "," << arrow.y();
    EXPECT_EQ(arrow.right(), field.right() - 1);
    const QImage drawn = drawn_unscaled(*combo);
    EXPECT_NE(hovered.copy(arrow), drawn.copy(arrow));
    const QRect text = style->subControlRect(QStyle::CC_ComboBox, &option, QStyle::SC_ComboBoxEditField, combo);
    EXPECT_LT(text.right(), arrow.left());
    const QColor background = theme::modern_colour("field", false);
    const int chevron = first_ink(drawn, arrow, background);
    EXPECT_GE(chevron, arrow.left() + 2);
    EXPECT_EQ(drawn.pixelColor(arrow.center().x(), arrow.top() + 1), background);
    // Its icon: painted, sharp at any scale, in the colour its name gives.
    const QPixmap red = QIcon(QStringLiteral(":/chevron-down-ff0000.vmlchevron")).pixmap(QSize(20, 12), 1.5);
    ASSERT_FALSE(red.isNull());
    const QImage red_image = red.toImage();
    EXPECT_EQ(red_image.pixelColor(red_image.width() / 2, red_image.height() * 3 / 4).red(), 255);
    EXPECT_EQ(red_image.pixelColor(0, red_image.height() - 1).alpha(), 0);

    combo->showPopup();
    QApplication::processEvents();
    QWidget* list = combo->view()->window();
    ASSERT_NE(list, combo->window());
    EXPECT_TRUE(list->isVisible());
    const QPoint below = combo->mapToGlobal(QPoint(0, combo->height()));
    EXPECT_GE(list->geometry().top(), below.y());
    EXPECT_EQ(list->geometry().left(), below.x());
    EXPECT_GE(list->width(), combo->view()->fontMetrics().horizontalAdvance(longest));
    EXPECT_TRUE(list->testAttribute(Qt::WA_TranslucentBackground));
    combo->hidePopup();
    // With no room below, above it, the same distance away.
    const QRect screen = combo->screen()->availableGeometry();
    host.move(screen.left(), screen.bottom() - 45);
    QApplication::processEvents();
    combo->showPopup();
    QApplication::processEvents();
    const int field_top = combo->mapToGlobal(QPoint(0, 0)).y();
    EXPECT_GT(field_top + combo->height() + list->height(), screen.bottom())
        << "the field is not near enough the screen's bottom";
    EXPECT_LE(list->geometry().bottom(), field_top - 1);
    EXPECT_GE(list->geometry().bottom(), field_top - 4);
    combo->hidePopup();
    QStyleOptionSpinBox spin_option;
    spin_option.initFrom(spin);
    spin_option.subControls = QStyle::SC_All;
    spin_option.buttonSymbols = QAbstractSpinBox::UpDownArrows;
    spin_option.stepEnabled = QAbstractSpinBox::StepUpEnabled;
    const QRect spin_field = spin->rect().adjusted(1, 1, -1, -1);
    for (const auto step : {QStyle::SC_SpinBoxUp, QStyle::SC_SpinBoxDown}) {
        const QRect rect = style->subControlRect(QStyle::CC_SpinBox, &spin_option, step, spin);
        EXPECT_TRUE(spin_field.contains(rect)) << rect.x() << "," << rect.y() << " " << rect.width() << "x" << rect.height();
    }
    const int combo_text = first_ink(drawn, QRect(2, 4, 30, field.height() - 8), background);
    const int spin_text = first_ink(drawn_unscaled(*spin), QRect(2, 4, 30, spin->height() - 8), background);
    EXPECT_GE(combo_text, 6);
    EXPECT_NEAR(spin_text, combo_text, 1);
}

TEST_F(Appearance, NarrowDropDownElidesTheTextAndExpandsItsTooltip) {
    QWidget host;
    const QString whole = QStringLiteral("Automatic (matches reference SDR/HDR)");
    const QString own = QStringLiteral("The display the scores are for.");
    auto* combo = new QComboBox(&host);
    combo->addItem(whole);
    combo->setToolTip(own);
    combo->setGeometry(10, 10, 140, 28);
    auto* drawn_short = new QComboBox(&host);
    drawn_short->setGeometry(10, 50, 140, 28);
    host.resize(700, 100);
    host.show();
    QApplication::processEvents();

    const QString shown = theme::combo_field_text(*combo);
    ASSERT_TRUE(shown.endsWith(QChar(0x2026))) << shown.toStdString();
    EXPECT_TRUE(whole.startsWith(shown.chopped(1)));
    drawn_short->addItem(shown);
    EXPECT_EQ(theme::combo_field_text(*drawn_short), shown);  // fits: drawn by Qt
    EXPECT_EQ(combo->grab().toImage(), drawn_short->grab().toImage());

    const auto tooltip = [&](const QString& text) {
        combo->setToolTip(text);
        const QPoint at = combo->rect().center();
        QHelpEvent help(QEvent::ToolTip, at, combo->mapToGlobal(at));
        QApplication::sendEvent(combo, &help);
        const auto shown_text = QToolTip::text();
        QToolTip::hideText();
        return shown_text;
    };
    EXPECT_EQ(tooltip(own), whole + "\n\n" + own);
    const QString rich = "<p>The display the scores are for.</p>";
    EXPECT_EQ(tooltip(rich), Qt::convertFromPlainText(whole) + rich);
    combo->resize(600, 28);
    QApplication::processEvents();
    EXPECT_EQ(theme::combo_field_text(*combo), whole);
    EXPECT_EQ(tooltip(own), own);
}

TEST_F(Appearance, ModernDark) {
    const StyleDiagnostics diagnostics;
    if (!draw_dark("dark")) GTEST_SKIP() << dark_unavailable;
}

TEST_F(Appearance, ModernMocha) {
    const StyleDiagnostics diagnostics;
    if (!draw_dark("mocha")) GTEST_SKIP() << dark_unavailable;
    EXPECT_EQ(theme::look(), "mocha");
    EXPECT_EQ(theme::modern_colour("card", true), QColor("#251c16"));
    EXPECT_NE(theme::modern_colour("card", true), theme::modern_colour("card", false));
    EXPECT_EQ(QApplication::palette().color(QPalette::Accent), accent);  // the one chosen
}

// Exercise palette changes after the main window has closed.
TEST(ModernLooks, DarkThemesReleaseTheAccentBackToQt) {
    const StyleDiagnostics diagnostics;
    theme::apply_theme("dark", "light", "mocha");
    if (!theme::is_dark()) GTEST_SKIP() << "This platform does not take the app's dark.";
    theme::apply_appearance(accent);
    EXPECT_EQ(QApplication::palette().color(QPalette::Accent), accent);
    theme::apply_appearance(std::nullopt);
    EXPECT_EQ(QApplication::palette().color(QPalette::Accent), *theme::look_accent("mocha"));
    // Back to Dark's own look: Modern's own dark colours, at once.
    theme::apply_theme("dark", "light", "dark");
    EXPECT_EQ(theme::look(), "dark");
    EXPECT_EQ(QApplication::palette().color(QPalette::Base), theme::modern_colour("card", true));
    EXPECT_NE(theme::modern_colour("card", true), QColor("#251c16"));
    EXPECT_NE(QApplication::palette().color(QPalette::Accent), *theme::look_accent("mocha"));  // the system's again
}

TEST(ModernLooks, LightThemesReleaseTheAccentBackToQt) {
    theme::apply_theme("light", "dim", "dark");
    theme::apply_appearance(std::nullopt);
    if (theme::is_dark()) {
        GTEST_SKIP() << "This platform does not take the app's light.";
    }
    EXPECT_EQ(theme::look(), "dim");
    EXPECT_EQ(QApplication::palette().color(QPalette::Base), QColor("#e4e4e4"));
    EXPECT_EQ(theme::chart_colours().background, QColor("#e4e4e4"));
    EXPECT_EQ(theme::chart_colours(false).background, QColor("white"));  // exported light graphs keep theirs
    // A graph is drawn in the look too, and again when the look changes.
    ChartWidget chart;
    chart.resize(200, 120);
    EXPECT_EQ(chart.grab().toImage().pixelColor(2, 2), QColor("#e4e4e4"));
    theme::apply_theme("light", "desert", "dark");
    EXPECT_EQ(chart.grab().toImage().pixelColor(2, 2), QColor("#fffaef"));
    EXPECT_EQ(theme::look(), "desert");
    EXPECT_EQ(QApplication::palette().color(QPalette::Base), QColor("#fffaef"));
    EXPECT_EQ(QApplication::palette().color(QPalette::Accent), QColor("#903909"));
    EXPECT_EQ(theme::accent_shown(), QColor("#903909"));  // Settings' accent box shows it
    EXPECT_EQ(theme::color("link"), QColor("#1c5e75"));
    // A styled widget has the look's colours too (Desert's banner and muted text were Light's).
    QWidget panel;
    QVBoxLayout layout(&panel);
    QLabel banner(&panel);
    theme::style(&banner, "color: {banner_text}; background: {banner_background}; border-color: {muted};");
    EXPECT_EQ(banner.styleSheet(), "color: #202020; background: #fff0c8; border-color: #676767;");
    EXPECT_TRUE(QApplication::palette().isBrushSet(QPalette::Active, QPalette::Accent));  // Desert's own
    // A refresh should reapply both the contrast rule and the scaled margins.
    theme::contrast_only(&banner);
    theme::modern_margins(&panel, QMargins(12, 9, 12, 9));
    const auto margins = layout.contentsMargins();
    layout.setContentsMargins(QMargins());
    banner.show();
    theme::apply_appearance(accent);
    EXPECT_EQ(QApplication::palette().color(QPalette::Accent), accent);  // the one chosen
    EXPECT_EQ(layout.contentsMargins(), margins);
    EXPECT_EQ(banner.isHidden(), !theme::in_contrast_theme());
    theme::apply_appearance(std::nullopt);
    theme::apply_theme("light", "mocha", "desert");  // each side's own looks only
    EXPECT_EQ(theme::look(), "light");
    theme::apply_theme("light", "light", "dark");
    EXPECT_EQ(theme::look(), "light");
    EXPECT_EQ(QApplication::palette().color(QPalette::Base), theme::modern_colour("card", false));
    EXPECT_EQ(theme::modern_colour("card", false), QColor("#ffffff"));
    EXPECT_NE(QApplication::palette().color(QPalette::Accent), QColor("#903909"));  // the system's again
    EXPECT_NE(theme::accent_shown(), QColor("#903909"));
    EXPECT_FALSE(QApplication::palette().isBrushSet(QPalette::Active, QPalette::Accent));
    EXPECT_FALSE(QApplication::palette().isBrushSet(QPalette::Active, QPalette::Highlight));
    EXPECT_EQ(theme::accent_shown(), QApplication::palette().color(QPalette::Accent));
}

}  // namespace
}  // namespace vml::app
