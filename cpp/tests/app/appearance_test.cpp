// The window in VML Modern (theme.h): every role a widget is given is one
// its style sheet styles, and the window is drawn in Modern dark and light
// without a style sheet Qt cannot read.
//
// Applying the appearance changes the whole application's style, so these
// tests are a program of their own (vml_appearance_tests), run in the order
// written. They share one window, built once, as main builds it: after the
// appearance is applied.
//
// Modern dark needs a platform that takes the app's light or dark (Windows',
// macOS'): Qt's offscreen one, the tests' own, does not, so there it is
// skipped. VML_TEST_ON_SCREEN=1 runs it, on the display (tests/app/main.cpp).
//
// With VML_UI_SNAPSHOTS set to a folder, each test also saves the window's
// tabs there as PNGs (modern-light-01-videos.png, modern-dark-01-videos.png,
// ...), for a review to look at the window without starting the app.
#include <QAbstractButton>
#include <QAbstractSpinBox>
#include <QAccessible>
#include <QCheckBox>
#include <QApplication>
#include <QComboBox>
#include <QDir>
#include <QBoxLayout>
#include <QHelpEvent>
#include <QAbstractItemView>
#include <QGroupBox>
#include <QHeaderView>
#include <QIcon>
#include <QImage>
#include <QLabel>
#include <QLineEdit>
#include <QMargins>
#include <QPalette>
#include <QPushButton>
#include <QRegularExpression>
#include <QMouseEvent>
#include <QScreen>
#include <QSet>
#include <QSlider>
#include <QSpinBox>
#include <QScrollArea>
#include <QSplitter>
#include <QStyle>
#include <QStyleOption>
#include <QTabWidget>
#include <QTableWidget>
#include <QTextDocument>
#include <QTimeEdit>
#include <QToolTip>
#include <QWidget>
#include <QWindow>

#include <gtest/gtest.h>

#include <cmath>
#include <string>
#include <vector>

#include "chart.h"
#include "keyboard.h"
#include "export_indicator.h"
#include "label_widgets.h"
#include "layout_widgets.h"
#include "main_window.h"
#include "options_panel.h"
#include "table_widgets.h"
#include "test_window.h"
#include "quick_save.h"
#include "app_dialog.h"
#include "formatting.h"
#include "theme.h"
#include "vml/cvvdp.h"

namespace vml::app {
namespace {

const QColor accent("#4f8fe8");

// The roles VML Modern's style sheet has a rule for.
QSet<QString> styled_roles() {
    QSet<QString> roles;
    const QRegularExpression rule(R"re(\[vmlRole="([a-z]+)"\])re");
    for (const bool dark : {false, true}) {
        auto it = rule.globalMatch(theme::modern_style_sheet(dark, accent));
        while (it.hasNext()) {
            roles.insert(it.next().captured(1));
        }
    }
    return roles;
}

// Qt's warnings while `draw` runs: a style sheet it cannot read says so here,
// and is otherwise dropped without a word.
std::vector<std::string> warnings_while(const std::function<void()>& draw) {
    static std::vector<std::string>* caught = nullptr;
    std::vector<std::string> warnings;
    caught = &warnings;
    const QtMessageHandler previous = qInstallMessageHandler([](QtMsgType type, const QMessageLogContext&, const QString& text) {
        // Qt's offscreen platform remarks on any window's size hints: not a sheet's.
        if (type != QtDebugMsg && type != QtInfoMsg && caught != nullptr &&
            !text.contains("propagateSizeHints")) {
            caught->push_back(text.toStdString());
        }
    });
    draw();
    qInstallMessageHandler(previous);
    caught = nullptr;
    return warnings;
}

// Draws each tab of `window`, and saves it when VML_UI_SNAPSHOTS names a folder.
void draw_tabs(QWidget& window, const QString& name) {
    auto* tabs = window.findChild<QTabWidget*>();
    ASSERT_NE(tabs, nullptr);
    const QString folder = qEnvironmentVariable("VML_UI_SNAPSHOTS");
    for (int index = 0; index < tabs->count(); ++index) {
        tabs->setCurrentIndex(index);
        QApplication::processEvents();
        const QImage image = window.grab().toImage();
        EXPECT_FALSE(image.isNull()) << tabs->tabText(index).toStdString();
        if (!folder.isEmpty()) {
            const QString tab = tabs->tabText(index).toLower().replace(' ', '-').remove('&');
            image.save(QDir(folder).filePath(QStringLiteral("%1-%2-%3.png").arg(name).arg(index + 1, 2, 10, QChar('0')).arg(tab)));
        }
    }
    tabs->setCurrentIndex(0);
}

// The colour a widget is drawn in at (x, y), drawn alone.
QColor pixel(QWidget& widget, int x, int y) {
    return widget.grab().toImage().pixelColor(x, y);
}

// A widget drawn with one pixel to a pixel of its size, whatever the screen's scaling (grab() has the screen's).
QImage drawn_unscaled(QWidget& widget) {
    QImage image(widget.size(), QImage::Format_ARGB32_Premultiplied);
    image.fill(Qt::transparent);
    widget.render(&image);
    return image;
}

class Appearance : public ::testing::Test {
protected:
    static void SetUpTestSuite() {
        // Modern light, which EveryTabIsDrawnInModernLight draws the window
        // in, set before the window is built: set after, it restyles every
        // widget there is.
        theme::apply_theme("light", "light", "dark");
        // A container's room (theme::container), checked in each look.
        theme::apply_appearance(accent);
        layouts_ = new QWidget;
        auto* column = new QVBoxLayout(layouts_);
        QBoxLayout* inside = nullptr;
        padded_ = theme::container("card", true, &inside);
        padded_child_ = new QLabel("inside");
        inside->addWidget(padded_child_);
        column->addWidget(padded_);
        layouts_->resize(400, 300);
        layouts_->show();
        window_ = new MainWindow(Settings::load(), test_session(), tools_found());
        window_->resize(1600, 1000);
        window_->show();
        QApplication::processEvents();
        // The Settings tab opened once, as it is built when first opened
        // (a tenth of a second): the window whole before the tests draw it.
        auto* tabs = window_->findChild<QTabWidget*>();
        for (int index = 0; index < tabs->count(); ++index) {
            if (tabs->tabText(index).remove('&') == "Settings") {
                tabs->setCurrentIndex(index);
                QApplication::processEvents();
            }
        }
        tabs->setCurrentIndex(0);
        QApplication::processEvents();
    }
    static void TearDownTestSuite() {
        delete layouts_;
        delete window_;
        window_ = nullptr;
    }
    static MainWindow* window_;
    static QWidget* layouts_;
    static QWidget* padded_;
    static QLabel* padded_child_;

    // Where padded_child_ sits in its container, laid out now.
    static QPoint child_place() {
        padded_->layout()->activate();
        QApplication::processEvents();
        return padded_child_->pos();
    }

    // Modern in dark, light or Mocha (dark, in its own colours): each role
    // drawn as its rule says, a style sheet Qt reads (check_modern_look), and
    // the window's tabs drawn in it (check_modern_tabs).
    static void check_modern(bool dark, bool mocha = false) {
        check_modern_look(dark, mocha);
        check_modern_tabs(mocha ? "modern-mocha" : dark ? "modern-dark" : "modern-light");
    }

    static void check_modern_look(bool dark, bool mocha) {
        theme::apply_theme(dark || mocha ? "dark" : "light", "light", mocha ? "mocha" : "dark");
        std::vector<std::string> warnings = warnings_while([] {
            theme::apply_appearance(accent);
        });
        ASSERT_TRUE(theme::appearance_applied());
        const char* name = mocha ? "modern-mocha" : dark ? "modern-dark" : "modern-light";
        // The container padded.
        EXPECT_GE(child_place().x(), 12) << name;
        EXPECT_GE(child_place().y(), 10) << name;
        // The Options' middle column: no margins, so that its cards line up
        // (#182).
        const auto* metric_box = window_->findChild<QGroupBox*>("metricSettings");
        ASSERT_NE(metric_box, nullptr);
        EXPECT_EQ(metric_box->layout()->contentsMargins(), QMargins()) << name;
        // And no padding of the sheet's either: the cards' tops level with the
        // side boxes'.
        EXPECT_EQ(metric_box->contentsRect().top(), 0) << name;

        QWidget probes;
        auto* primary = new QPushButton("Run", &probes);
        theme::set_role(primary, "primary");
        auto* card = new QWidget(&probes);
        theme::set_role(card, "card");
        auto* toolbar = new QWidget(&probes);
        theme::set_role(toolbar, "toolbar");
        for (QWidget* probe : {static_cast<QWidget*>(primary), card, toolbar}) {
            probe->resize(120, 40);
        }
        probes.show();
        QApplication::processEvents();
        EXPECT_EQ(pixel(*primary, 6, 20), accent) << name;
        EXPECT_EQ(pixel(*card, 60, 20), theme::modern_colour("card", dark)) << name;
        EXPECT_EQ(pixel(*toolbar, 60, 20), theme::modern_colour("raised", dark)) << name;
        for (const std::string& warning : warnings) ADD_FAILURE() << name << ": " << warning;
    }

    // The window's tabs drawn in the look applied, with no warning.
    static void check_modern_tabs(const char* name) {
        for (const std::string& warning : warnings_while([&] { draw_tabs(*window_, name); })) {
            ADD_FAILURE() << name << ": " << warning;
        }
    }
};

MainWindow* Appearance::window_ = nullptr;
QWidget* Appearance::layouts_ = nullptr;
QWidget* Appearance::padded_ = nullptr;
QLabel* Appearance::padded_child_ = nullptr;

void settle() {
    QApplication::processEvents();  // the focus's change, then the ring's move queued after it
    QApplication::processEvents();
}

// Every widget given a role is given one the style sheet styles: a role
// misspelt, or one added without its rule, would be drawn as no role at all,
// and only where the sheet is drawn.
TEST_F(Appearance, EveryRoleInTheWindowIsOneModernStyles) {
    const QSet<QString> styled = styled_roles();
    EXPECT_TRUE(styled.contains("primary"));
    EXPECT_TRUE(styled.contains("card"));
    int given = 0;
    for (const QWidget* widget : window_->findChildren<QWidget*>()) {
        const QString role = widget->property("vmlRole").toString();
        if (!role.isEmpty()) {
            ++given;
            EXPECT_TRUE(styled.contains(role)) << role.toStdString() << " on " << widget->metaObject()->className()
                                               << " " << widget->objectName().toStdString();
        }
    }
    EXPECT_GT(given, 0);  // the window's roles were found at all
}

// Every table, list or chart on a tab that shows data has a save button on its
// card (docs/ARCHITECTURE.md, "Exports"): the nearest card, framed box or, with
// neither, the tab's page around it holds a SaveButton. A view that is not data
// to save (a list of files to read, one to pick from) is marked so
// (not_exported), with why where it is made. A new card without a save button
// fails here.
TEST_F(Appearance, EveryCardThatShowsDataHasASaveIcon) {
    const QTabWidget* tabs = nullptr;
    for (const QTabWidget* each : window_->findChildren<QTabWidget*>()) {
        if (each->count() > 0 && each->tabText(0) == "Videos") {
            tabs = each;
        }
    }
    ASSERT_NE(tabs, nullptr);
    int views = 0;
    for (int index = 0; index < tabs->count(); ++index) {
        QWidget* page = tabs->widget(index);
        if (tabs->tabText(index) == "Settings") {
            continue;  // its lists are settings, not data
        }
        for (QWidget* view : page->findChildren<QWidget*>()) {
            const bool shows = (qobject_cast<QAbstractItemView*>(view) != nullptr &&
                                qobject_cast<QHeaderView*>(view) == nullptr) ||
                               qobject_cast<ChartWidget*>(view) != nullptr ||
                               QString(view->metaObject()->className()).endsWith("RateCurveChart");
            if (!shows || is_not_exported(view)) {
                continue;
            }
            bool in_a_combo = false;  // a combo box's list, not a view of its own
            QWidget* holder = view->parentWidget();
            for (QWidget* up = view->parentWidget(); up != nullptr && up != page; up = up->parentWidget()) {
                in_a_combo = in_a_combo || qobject_cast<QComboBox*>(up) != nullptr;
            }
            if (in_a_combo) {
                continue;
            }
            while (holder != page && holder->property("vmlRole").toString() != "card" &&
                   qobject_cast<QGroupBox*>(holder) == nullptr) {
                holder = holder->parentWidget();
            }
            ++views;
            EXPECT_FALSE(holder->findChildren<SaveButton*>().isEmpty())
                << tabs->tabText(index).toStdString() << ": " << view->metaObject()->className() << " "
                << view->objectName().toStdString() << " in " << holder->metaObject()->className() << " "
                << holder->objectName().toStdString() << " has no save button on its card";
        }
    }
    EXPECT_GE(views, 8);  // the tabs' tables, lists and charts were found at all
}

// Modern light's look, then its tabs, in the light the suite starts in: a
// test each, as drawing every tab takes most of a tenth of a second.
TEST_F(Appearance, ModernLight) {
    check_modern_look(false, false);
}

TEST_F(Appearance, EveryTabIsDrawnInModernLight) {
    ASSERT_FALSE(theme::is_dark());
    check_modern_tabs("modern-light");
}

// The window's tabs have nothing drawn above them in Modern. Qt's base line
// for a tab bar ran along their top, broken under the selected tab: a
// thinner edge there in the light looks, none in the dark ones.
TEST_F(Appearance, NoLineAboveTheWindowsTabsInModern) {
    theme::apply_theme("light", "light", "dark");
    theme::apply_appearance(accent);
    auto* tabs = window_->findChild<QTabWidget*>();
    ASSERT_NE(tabs, nullptr);
    tabs->setCurrentIndex(0);
    QApplication::processEvents();
    const QImage bar = tabs->tabBar()->grab().toImage();
    const QRect selected = tabs->tabBar()->tabRect(0);
    const QRect other = tabs->tabBar()->tabRect(1);
    const QColor ground = bar.pixelColor(selected.left() + 2, selected.center().y());  // the padding, not the text
    for (int y = 0; y < 3; ++y) {
        EXPECT_EQ(bar.pixelColor(selected.center().x(), y), ground) << "above the selected tab, row " << y;
        EXPECT_EQ(bar.pixelColor(other.center().x(), y), ground) << "above another tab, row " << y;
    }
}

// The control the keys moved to has a ring of the accent around it in VML
// Modern, whose style sheet draws the buttons' own focus too faintly to see
// (keyboard.h); a click takes the ring away, as on Windows.
namespace {

// Counts a widget's paints and restacks.
struct PaintCount : QObject {
    int count = 0;
    bool eventFilter(QObject* /*watched*/, QEvent* event) override {
        count += event->type() == QEvent::Paint || event->type() == QEvent::ZOrderChange ? 1 : 0;
        return false;
    }
};

}  // namespace

TEST_F(Appearance, AFocusRingAroundTheControlTheKeysMovedToInModern) {
    window_->activateWindow();
    QApplication::processEvents();
    ASSERT_EQ(QApplication::activeWindow(), window_);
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
    // Asked again with nothing moved (a parent's layout, a label changed by
    // Video Compare's playback), it is neither painted nor raised again.
    settle();
    PaintCount paints;
    ring->installEventFilter(&paints);
    ring->follow(add);
    settle();
    EXPECT_EQ(paints.count, 0);
    ring->removeEventFilter(&paints);

    const QPointF at(4, 4);
    QMouseEvent press(QEvent::MouseButtonPress, at, add->mapToGlobal(at), Qt::LeftButton, Qt::LeftButton,
                      Qt::NoModifier);
    QApplication::sendEvent(add, &press);
    QMouseEvent release(QEvent::MouseButtonRelease, QPointF(-50, -50), add->mapToGlobal(QPointF(-50, -50)),
                        Qt::LeftButton, Qt::NoButton, Qt::NoModifier);  // released off it: not a click
    QApplication::sendEvent(add, &release);
    settle();
    EXPECT_FALSE(keyboard::focus_visible());
    EXPECT_FALSE(ring->isVisible());
}

// A drop-down chosen from with the mouse kept the focus, and with it an
// accent border, until another control took it: only the keys' ring marks
// the focus. Its chevron lit only under the pointer: the pointer anywhere on
// it marks it.
TEST_F(Appearance, ADropDownIsRingedOnlyByTheKeysAndLitWhereverThePointerIs) {
    QWidget holder;
    auto* layout = new QVBoxLayout(&holder);
    auto* combo = new QComboBox;
    combo->addItems({"bicubic", "lanczos"});
    layout->addWidget(combo);
    holder.resize(240, 80);
    holder.show();
    holder.activateWindow();
    QApplication::processEvents();
    combo->setFocus(Qt::MouseFocusReason);
    QApplication::processEvents();
    ASSERT_TRUE(combo->hasFocus());
    EXPECT_NE(pixel(*combo, combo->width() / 2, 0), accent);  // its top border, as unfocused
    QEvent enter(QEvent::Enter);
    QApplication::sendEvent(combo, &enter);
    EXPECT_TRUE(combo->property("vmlHover").toBool());
    QEvent leave(QEvent::Leave);
    QApplication::sendEvent(combo, &leave);
    EXPECT_FALSE(combo->property("vmlHover").toBool());
}

// The videos that do not last as long as the reference were a muted line
// beside Start over, behind the font's yellow warning sign: easily missed,
// and unlike the app's own glyphs. A warning is the dialogs' glyph and the
// text in the attention colour, on Calculate metrics' line, which it stops.
TEST_F(Appearance, AWarningIsTheAppsGlyphAndTextInTheAttentionColour) {
    const auto* on_run_line = window_->findChild<WarningNote*>("runNotice");
    ASSERT_NE(on_run_line, nullptr);
    EXPECT_TRUE(on_run_line->text().isEmpty());  // no videos: no warning
    // Empty, an empty space in the line: hidden, it left Calculate metrics,
    // Pause and Cancel to stretch across it (seen on the test VM).
    const QPushButton* calculate = button_saying(window_, "Calculate metrics");
    ASSERT_NE(calculate, nullptr);
    EXPECT_LE(calculate->width(), calculate->sizeHint().width() + 8);

    QWidget holder;
    auto* layout = new QVBoxLayout(&holder);
    auto* note = new WarningNote;
    layout->addWidget(note);
    holder.resize(480, 60);
    holder.show();
    QApplication::processEvents();
    const auto* glyph = note->findChild<WarningGlyph*>();
    ASSERT_NE(glyph, nullptr);
    EXPECT_FALSE(glyph->isVisible());
    note->set_text("Encode.mkv is 4.400 s shorter than the reference (2:10:04.8).", "names");
    QApplication::processEvents();
    ASSERT_TRUE(glyph->isVisible());
    EXPECT_EQ(note->text().toStdString(), "Encode.mkv is 4.400 s shorter than the reference (2:10:04.8).");
    // The glyph's ring, in the attention colour, somewhere along its middle row.
    const QImage drawn = note->grab().toImage();
    const QColor attention = theme::color("stale");
    const auto near = [&attention](const QColor& colour) {  // anti-aliased: within a few levels
        return std::abs(colour.red() - attention.red()) < 24 && std::abs(colour.green() - attention.green()) < 24 &&
               std::abs(colour.blue() - attention.blue()) < 24;
    };
    bool ringed = false;
    for (int x = 0; x < note->fontMetrics().height() && !ringed; ++x) {
        for (int y = 0; y < drawn.height() && !ringed; ++y) {
            ringed = near(drawn.pixelColor(x, y));
        }
    }
    EXPECT_TRUE(ringed);
    // Its colour by the label's name: a sheet without a selector is its
    // tooltip's too (seen on the test VM: the tooltip amber and bold).
    const auto* text = note->findChild<QLabel*>("warningNoteText");
    ASSERT_NE(text, nullptr);
    EXPECT_TRUE(text->styleSheet().startsWith("#warningNoteText")) << text->styleSheet().toStdString();
    note->clear();
    EXPECT_FALSE(glyph->isVisible());
    EXPECT_TRUE(note->text().isEmpty());

    // A table cell's warning (the Videos list's file name and Scaling) is the
    // same glyph, as its icon.
    const QImage cell = warning_icon().pixmap(16, 16).toImage();
    ASSERT_FALSE(cell.isNull());
    bool cell_ringed = false;
    for (int x = 0; x < cell.width() && !cell_ringed; ++x) {
        for (int y = 0; y < cell.height() && !cell_ringed; ++y) {
            cell_ringed = cell.pixelColor(x, y).alpha() > 200 && near(cell.pixelColor(x, y));
        }
    }
    EXPECT_TRUE(cell_ringed);
}

// The length warning said "1 test video does not last as long as the
// reference", not which video nor by how much: it names the video and the
// difference, to the millisecond under a minute, where a frame's and ten
// seconds' must look different.
TEST(LengthWarning, TheDifferenceIsShownToTheMillisecond) {
    EXPECT_EQ(length_difference_string(1.0 / 24).toStdString(), "0.042 s");
    EXPECT_EQ(length_difference_string(10.0).toStdString(), "10.000 s");
    EXPECT_EQ(length_difference_string(59.9996).toStdString(), "0:01:00.000");  // a minute, as shown
    EXPECT_EQ(length_difference_string(7195.0).toStdString(), "1:59:55.000");
}

// A tab switched to by a key hands the focus to its page's first control (as
// Qt has it), which is not one the keys moved to: no ring, so Video Compare's
// Space plays rather than pressing its first button (seen on the test VM:
// Ctrl+4, then Space, went to the previous test video).
TEST_F(Appearance, ATabSwitchedToLeavesTheControlItHandsTheFocusToUnringed) {
    window_->activateWindow();
    QApplication::processEvents();
    ASSERT_EQ(QApplication::activeWindow(), window_);
    auto* tabs = window_->findChild<QTabWidget*>();
    ASSERT_NE(tabs, nullptr);
    tabs->setCurrentIndex(0);
    QPushButton* add = button_saying(window_, "Add files");
    ASSERT_NE(add, nullptr);
    add->clearFocus();
    add->setFocus(Qt::TabFocusReason);
    settle();
    ASSERT_TRUE(keyboard::focus_visible());
    tabs->setCurrentIndex(3);  // Video Compare, as Ctrl+4 opens it
    settle();
    ASSERT_NE(QApplication::focusWidget(), add);
    EXPECT_TRUE(tabs->currentWidget()->isAncestorOf(QApplication::focusWidget()));  // handed over, as Qt has it
    EXPECT_FALSE(keyboard::focus_visible());
    tabs->tabBar()->setFocus(Qt::BacktabFocusReason);  // Shift+Tab shows it again
    settle();
    EXPECT_TRUE(keyboard::focus_visible());
    tabs->setCurrentIndex(0);
}

// KI-24: Video Compare's video is a native window over the window's own
// picture, which is not drawn under it, so there the picture still held the
// tab open before it. Leaving Video Compare hides that window at once; the
// tab opened was drawn only at the next pass of the event loop, and for a
// frame or two (5 to 34 ms, measured on screen) the old tab showed through.
// The tab opened is drawn before the switch returns.
TEST_F(Appearance, LeavingVideoCompareDrawsTheTabOpenedAtOnce) {
    auto* tabs = window_->findChild<QTabWidget*>();
    ASSERT_NE(tabs, nullptr);
    tabs->setCurrentIndex(3);  // Video Compare
    settle();
    QWidget* graphs = tabs->widget(1);
    struct Paints : QObject {
        QWidget* page = nullptr;
        int count = 0;
        bool eventFilter(QObject* watched, QEvent* event) override {
            auto* widget = qobject_cast<QWidget*>(watched);
            if (event->type() == QEvent::Paint && widget != nullptr && (widget == page || page->isAncestorOf(widget))) {
                ++count;
            }
            return false;
        }
    } paints;
    paints.page = graphs;
    qApp->installEventFilter(&paints);
    tabs->setCurrentIndex(1);  // Metric Graphs, no event loop between
    qApp->removeEventFilter(&paints);
    EXPECT_GT(paints.count, 0);
    tabs->setCurrentIndex(0);
    settle();
}

// The names of `widget`'s named parents, nearest first: where a control
// listed without a name is.
QString named_parents(const QWidget* widget) {
    QStringList names;
    for (const QWidget* parent = widget->parentWidget(); parent != nullptr; parent = parent->parentWidget()) {
        if (!parent->objectName().isEmpty()) {
            names << parent->objectName();
        }
    }
    return names.join('/');
}

// Issue #249: a row's mark (the Videos table's remove and send-to-graph
// marks) is said to a screen reader as what a click on it does, for the row
// it is on now: the delegate's tooltip, asked as it is read.
TEST(RowMarks, AreSaidAsWhatAClickDoes) {
    QTableWidget table(2, 1);
    auto* marks = new RemoveMarkDelegate(&table);
    marks->tooltip = [](const QModelIndex& index) { return QStringLiteral("Remove row %1").arg(index.row()); };
    table.setItemDelegateForColumn(0, marks);
    table.setItem(0, 0, marks->new_item());
    table.setItem(1, 0, marks->new_item());
    QTableWidgetItem* first = table.takeItem(0, 0);
    QTableWidgetItem* second = table.takeItem(1, 0);
    table.setItem(0, 0, second);  // the rows swapped, as the Videos table reorders them
    table.setItem(1, 0, first);
    EXPECT_EQ(table.model()->index(0, 0).data(Qt::AccessibleTextRole).toString(), "Remove row 0");
    EXPECT_EQ(first->data(Qt::AccessibleTextRole).toString(), "Remove row 1");
    EXPECT_TRUE(first->text().isEmpty());  // nothing drawn under the mark
}

// Issue #249: every control in VML Modern that can be clicked or reached
// with Tab says what it is to a screen reader: a name, and a role that is
// not a plain widget's. Each tab is shown in turn, so its controls are
// visible; the test lists every one that has no name or no role.
TEST_F(Appearance, EveryControlInModernHasANameAndARole) {
    theme::apply_appearance(accent);
    auto* tabs = window_->findChild<QTabWidget*>();
    ASSERT_NE(tabs, nullptr);
    // The export indicator, shown with a note kept until clicked, as after
    // an export: said to a screen reader as its line reads.
    auto* indicator = window_->findChild<ExportIndicator*>();
    ASSERT_NE(indicator, nullptr);
    indicator->show_note(QStringLiteral("Saved example.csv"), ExportIndicator::Note::kept);
    EXPECT_EQ(indicator->accessibleName(), QStringLiteral("Saved example.csv"));
    QStringList missing;
    QSet<QWidget*> seen;
    for (int index = 0; index < tabs->count(); ++index) {
        tabs->setCurrentIndex(index);
        QApplication::processEvents();
        for (QWidget* widget : window_->findChildren<QWidget*>()) {
            if (!widget->isVisible() || seen.contains(widget)) {
                continue;
            }
            // Not a control of its own: a tab widget (its tab bar is), a
            // spin box's or drop-down's text box (the box is), a scroll area
            // (what it holds is).
            const QWidget* parent = widget->parentWidget();
            const bool part = qobject_cast<QTabWidget*>(widget) != nullptr ||
                              (qobject_cast<QLineEdit*>(widget) != nullptr &&
                               (qobject_cast<const QAbstractSpinBox*>(parent) != nullptr ||
                                qobject_cast<const QComboBox*>(parent) != nullptr)) ||
                              QString::fromLatin1(widget->metaObject()->className()) == "QScrollArea";
            // Drawn by Modern and read, not reached: the export indicator,
            // the saved scores' tiles.
            const bool drawn = widget->inherits("vml::app::ExportIndicator") ||
                               widget->property("vmlRole").toString() == "tile";
            const bool reachable = (widget->focusPolicy() & Qt::TabFocus) != 0 ||
                                   qobject_cast<QAbstractButton*>(widget) != nullptr;
            if (part || !(reachable || drawn)) {
                continue;
            }
            seen.insert(widget);
            QAccessibleInterface* control = QAccessible::queryAccessibleInterface(widget);
            const QString name = control != nullptr ? control->text(QAccessible::Name).trimmed() : QString();
            const QAccessible::Role role = control != nullptr ? control->role() : QAccessible::NoRole;
            if (name.isEmpty() || role == QAccessible::NoRole || role == QAccessible::Client) {
                missing << QStringLiteral("%1 %2 \"%3\" (tab %4)%5")
                               .arg(QString::fromLatin1(widget->metaObject()->className()), widget->objectName(),
                                    widget->toolTip().left(40) + " in " + named_parents(widget), tabs->tabText(index),
                                    name.isEmpty() ? QStringLiteral(": no name") : QStringLiteral(": no role"));
            }
        }
    }
    tabs->setCurrentIndex(0);
    indicator->dismiss_note(QStringLiteral("Saved example.csv"));
    EXPECT_GT(seen.size(), 50);
    EXPECT_TRUE(missing.isEmpty()) << missing.size() << " without:\n" << missing.join('\n').toStdString();
}

// Issue #262: the window's one status line, under the tabs, never widens the
// window: a long line on either side (a path, a long translation) is cut,
// all of it in its tooltip.
TEST_F(Appearance, ALongStatusLineNeverWidensTheWindow) {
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
    if (const QString folder = qEnvironmentVariable("VML_UI_SNAPSHOTS"); !folder.isEmpty()) {
        window_->grab().save(QDir(folder).filePath(QStringLiteral("status-line-long.png")));
    }
    indicator->dismiss_note(done);
    status->clear_text();
}

// What a run or a read is doing is said under the Videos tab, not under the others (the badge at the top says it there).
TEST_F(Appearance, TheStatusLineIsOnTheVideosTabOnly) {
    auto* status = window_->findChild<ElidedLabel*>("statusLine");
    auto* tabs = window_->findChild<QTabWidget*>();
    for (const int index : {1, 0}) {
        tabs->setCurrentIndex(index);
        EXPECT_EQ(status->isVisibleTo(window_), index == 0) << tabs->tabText(index).toStdString();
    }
}

// No tab has a divider to drag (the Videos tab had two, Worst Frames one):
// each pane keeps its place and room, and none can be dragged shut.
TEST_F(Appearance, NoTabHasADividerToDrag) {
    EXPECT_TRUE(window_->findChildren<QSplitter*>().isEmpty());
}

// The Videos tab has no dividers: a splitter there let Options or the
// video table be dragged shut. The table takes the height to spare; Options
// and the run row keep their own as the window grows.
TEST_F(Appearance, TheVideosTabHasNoDividersAndTheTableTakesTheHeight) {
    auto* tabs = window_->findChild<QTabWidget*>();
    ASSERT_NE(tabs, nullptr);
    tabs->setCurrentIndex(0);
    // The tab holds a scrolling page, the run's controls below it; the Videos
    // page is the widget it scrolls.
    auto* scrolling = tabs->widget(0)->findChild<QScrollArea*>(QString(), Qt::FindDirectChildrenOnly);
    ASSERT_NE(scrolling, nullptr);
    QWidget* videos = scrolling->widget();
    EXPECT_TRUE(videos->findChildren<QSplitter*>().isEmpty());
    QGroupBox* options = nullptr;
    for (QGroupBox* box : videos->findChildren<QGroupBox*>()) {
        if (QString::fromLatin1(box->metaObject()->className()).endsWith(QLatin1String("OptionsPanel"))) {
            options = box;
        }
    }
    QAbstractItemView* table = nullptr;
    for (QAbstractItemView* view : videos->findChildren<QAbstractItemView*>()) {
        if (view->isVisible() && (table == nullptr || view->height() > table->height())) {
            table = view;
        }
    }
    ASSERT_NE(options, nullptr);
    ASSERT_NE(table, nullptr);
    window_->resize(1600, 900);
    QApplication::processEvents();
    const int options_before = options->height();
    const int table_before = table->height();
    const int page_before = videos->height();
    window_->resize(1600, 1200);
    QApplication::processEvents();
    EXPECT_EQ(options->height(), options_before);
    // Every pixel the page gains goes to the table (the page scrolls below
    // its least height, so it gains less than the window).
    EXPECT_GT(videos->height(), page_before);
    EXPECT_EQ(table->height() - table_before, videos->height() - page_before);
    window_->resize(1600, 1000);
    QApplication::processEvents();
}

// At the window's least size the Videos tab needed sideways scrolling: the
// Options panel, its Range row's four fields on one line, was the widest thing
// on it (1,122 px in a 1,021 px tab at 100 %), wider than the row of buttons
// under the videos. And Calculate metrics stays in sight, outside the page
// that scrolls.
TEST_F(Appearance, TheVideosTabFitsTheWindowsLeastSize) {
    auto* tabs = window_->findChild<QTabWidget*>();
    ASSERT_NE(tabs, nullptr);
    tabs->setCurrentIndex(0);
    auto* scrolling = tabs->widget(0)->findChild<QScrollArea*>(QString(), Qt::FindDirectChildrenOnly);
    ASSERT_NE(scrolling, nullptr);
    const QWidget* footer = scrolling->widget()->findChild<QWidget*>("testsFooter");
    const QWidget* options = nullptr;
    for (QGroupBox* box : scrolling->widget()->findChildren<QGroupBox*>()) {
        if (QString::fromLatin1(box->metaObject()->className()).endsWith(QLatin1String("OptionsPanel"))) {
            options = box;
        }
    }
    ASSERT_NE(footer, nullptr);
    ASSERT_NE(options, nullptr);
    // The footer's buttons wrap (KI-38: in en-XL, on one line, they were
    // wider than the window), so they are never what makes the tab wider
    // than the Options panel, which wraps its Range row the same way.
    EXPECT_LT(footer->minimumSizeHint().width(), footer->sizeHint().width());
    EXPECT_LE(footer->minimumSizeHint().width(), options->minimumSizeHint().width());
    const QPushButton* calculate = button_saying(window_, "Calculate metrics");
    ASSERT_NE(calculate, nullptr);
    EXPECT_FALSE(scrolling->isAncestorOf(calculate));
}

// Issue #203: a left click on a slider jumps to the click, as in Windows'
// own style. Fusion, which Modern's style is drawn over, paged toward it by
// the page step instead (10 frames a click on Video Compare's timeline).
TEST_F(Appearance, ALeftClickOnASliderJumpsThereInModern) {
    ASSERT_TRUE(theme::appearance_applied());  // run after ModernLight
    QSlider slider(Qt::Horizontal);
    slider.setRange(0, 1000);
    slider.resize(400, 24);
    slider.show();
    QApplication::processEvents();
    const QPointF at(300, 12);  // three quarters along
    QMouseEvent press(QEvent::MouseButtonPress, at, slider.mapToGlobal(at), Qt::LeftButton, Qt::LeftButton,
                      Qt::NoModifier);
    QApplication::sendEvent(&slider, &press);
    QMouseEvent release(QEvent::MouseButtonRelease, at, slider.mapToGlobal(at), Qt::LeftButton, Qt::NoButton,
                        Qt::NoModifier);
    QApplication::sendEvent(&slider, &release);
    EXPECT_NEAR(slider.value(), 750, 30);  // not 10, one page step
}

// The leftmost column of `image` inside `area` with a pixel far from
// `background`: where the text or a drawing starts. -1: none.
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

// Issue #250: Modern's drop-downs and spin boxes. The arrow is a chevron
// inside the rounded field, not a separate box; the list opens below the
// field, at least as wide as its longest entry; a spin box's steps sit
// inside its field, and its text is inset as a drop-down's.
TEST_F(Appearance, DropDownsInModern) {
    ASSERT_TRUE(theme::appearance_applied());  // run after ModernLight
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
    QStyle* style = combo->style();
    const QRect field = combo->rect();

    QStyleOptionComboBox option;
    option.initFrom(combo);
    option.subControls = QStyle::SC_All;
    EXPECT_EQ(style->styleHint(QStyle::SH_ComboBox_Popup, &option, combo), 0);
    // The arrow's area inside the border (1 px) and as tall as the text's, at
    // the right; the text's area ends where it starts.
    const QRect arrow = style->subControlRect(QStyle::CC_ComboBox, &option, QStyle::SC_ComboBoxArrow, combo);
    EXPECT_TRUE(field.adjusted(1, 1, -1, -1).contains(arrow)) << arrow.x() << "," << arrow.y();
    EXPECT_EQ(arrow.right(), field.right() - 1);
    const QRect text = style->subControlRect(QStyle::CC_ComboBox, &option, QStyle::SC_ComboBoxEditField, combo);
    EXPECT_LT(text.right(), arrow.left());
    // The chevron drawn in it, in the muted text colour: no bevelled box.
    const QImage drawn = drawn_unscaled(*combo);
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

    // The list below the field, the field still in view, as wide as the
    // longest entry; its window see-through for its rounded corners.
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
    const QPoint home = host.pos();
    host.move(screen.left(), screen.bottom() - 45);
    QApplication::processEvents();
    combo->showPopup();
    QApplication::processEvents();
    const int field_top = combo->mapToGlobal(QPoint(0, 0)).y();
    if (combo->mapToGlobal(QPoint(0, combo->height())).y() + list->height() > screen.bottom()) {
        EXPECT_LE(list->geometry().bottom(), field_top - 1);
        EXPECT_GE(list->geometry().bottom(), field_top - 4);
    } else {
        ADD_FAILURE() << "the field is not near enough the screen's bottom";
    }
    combo->hidePopup();
    host.move(home);

    // The spin box's steps inside its field, at the right; its text inset
    // as the drop-down's.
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

// A drop-down squeezed narrower than its text (Options' VMAF models at
// 150 %, the CVVDP display, Video Compare's HDR preview at the window's least
// width) showed it cut at the field's edge, with no sign anything was
// missing. It shows it cut with "…", as a drop-down with that shorter text
// draws it, and whole in its tooltip, above its own. Wide enough, as it was.
TEST_F(Appearance, ADropDownTooNarrowForItsTextShowsItCutAndWholeInItsTooltip) {
    ASSERT_TRUE(theme::appearance_applied());  // run after ModernLight
    QWidget host;
    const QString whole = QStringLiteral("Automatic (SDR or HDR, as the reference is)");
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

    const QPoint at = combo->rect().center();
    QHelpEvent help(QEvent::ToolTip, at, combo->mapToGlobal(at));
    QApplication::sendEvent(combo, &help);
    EXPECT_EQ(QToolTip::text(), whole + QStringLiteral("\n\n") + own);
    QToolTip::hideText();
    // A rich tooltip (a long one, wrapped as it was set): the whole text a
    // paragraph above it, not its markup shown as text.
    const QString rich = QStringLiteral("<p>The display the scores are for.</p>");
    combo->setToolTip(rich);
    QApplication::sendEvent(combo, &help);
    EXPECT_EQ(QToolTip::text(), Qt::convertFromPlainText(whole) + rich);
    QToolTip::hideText();
    combo->setToolTip(own);

    combo->setGeometry(10, 10, 600, 28);
    QApplication::processEvents();
    EXPECT_EQ(theme::combo_field_text(*combo), whole);
    QApplication::sendEvent(combo, &help);
    EXPECT_EQ(QToolTip::text(), own);
    QToolTip::hideText();
}

TEST_F(Appearance, ModernDark) {
    theme::apply_theme("dark");
    if (!theme::is_dark()) {
        GTEST_SKIP() << "This platform does not take the app's dark (Qt's offscreen one): run with VML_TEST_ON_SCREEN=1.";
    }
    check_modern(true);
}

// Mocha: Modern's dark, in chocolate browns; amber while no accent is
// chosen, the one chosen otherwise.
TEST_F(Appearance, ModernMocha) {
    theme::apply_theme("dark");
    if (!theme::is_dark()) {
        GTEST_SKIP() << "This platform does not take the app's dark (Qt's offscreen one): run with VML_TEST_ON_SCREEN=1.";
    }
    check_modern(true, true);
    EXPECT_EQ(theme::look(), "mocha");
    EXPECT_EQ(theme::modern_colour("card", true), QColor("#251c16"));
    EXPECT_NE(theme::modern_colour("card", true), theme::modern_colour("card", false));
    EXPECT_EQ(QApplication::palette().color(QPalette::Accent), accent);  // the one chosen
    theme::apply_appearance(std::nullopt);
    EXPECT_EQ(QApplication::palette().color(QPalette::Accent), *theme::look_accent("mocha"));
    // Back to Dark's own look: Modern's own dark colours, at once.
    theme::apply_theme("dark", "light", "dark");
    EXPECT_EQ(theme::look(), "dark");
    EXPECT_EQ(QApplication::palette().color(QPalette::Base), theme::modern_colour("card", true));
    EXPECT_NE(theme::modern_colour("card", true), QColor("#251c16"));
    EXPECT_NE(QApplication::palette().color(QPalette::Accent), *theme::look_accent("mocha"));  // the system's again
}

// The Videos table's metric headings are on two lines where that makes
// them narrower, and every metric column is as wide as its heading needs,
// hidden ones too: Qt sizes a hidden section as 0 wide, so a column shown
// later kept 78 px and its heading was cut at both ends.
TEST_F(Appearance, MetricHeadingsFitTheirColumns) {
    QTableWidget* table = nullptr;
    for (QTableWidget* candidate : window_->findChildren<QTableWidget*>()) {
        if (candidate->columnCount() == column_count) {
            table = candidate;
        }
    }
    ASSERT_NE(table, nullptr);
    window_->fit_to_style();
    const auto* header = dynamic_cast<const CheckableHeaderView*>(table->horizontalHeader());
    ASSERT_NE(header, nullptr);
    int tallest = 0;
    for (const MetricColumn& item : metric_columns()) {
        const QSize needed = header->content_size(item.column);
        // Shown, a hidden column has the width it was given while hidden
        // (Qt says 0 for it until then).
        const bool hidden = table->isColumnHidden(item.column);
        table->setColumnHidden(item.column, false);
        EXPECT_GE(table->columnWidth(item.column), needed.width())
            << table->horizontalHeaderItem(item.column)->text().toStdString();
        table->setColumnHidden(item.column, hidden);
        tallest = std::max(tallest, needed.height());
    }
    EXPECT_GE(header->minimumHeight(), tallest);  // as tall as the tallest heading, shown or not
    QString long_heading;  // "PSNR YUV (6:1:1)", on two lines
    for (const MetricColumn& item : metric_columns()) {
        if (std::string_view(item.key) == "psnr_yuv_mse") {
            long_heading = table->horizontalHeaderItem(item.column)->text();
        }
    }
    EXPECT_EQ(long_heading.count(QLatin1Char('\n')), 1) << long_heading.toStdString();
}

// The gap between the Videos table's heading row and the table follows a
// live text size change, as the containers' room does (#288's review): set
// once from theme::scaled when the window was built, it stayed 8 pixels.
// Its height is its layout's room (theme::modern_margins, which sets it
// again at each new text size), not a fixed height. A test cannot change
// the text size live: apply_text_size sets the application font back to
// Windows' Text size.
TEST_F(Appearance, TheTablesHeadingGapFollowsTheTextSize) {
    auto* gap = window_->findChild<QWidget*>("tableHeadingGap");
    ASSERT_NE(gap, nullptr);
    ASSERT_NE(gap->layout(), nullptr);
    EXPECT_EQ(gap->layout()->contentsMargins(), QMargins(0, theme::scaled(8), 0, 0));
    EXPECT_EQ(gap->maximumHeight(), QWIDGETSIZE_MAX);  // not fixed
    gap->layout()->activate();
    EXPECT_EQ(gap->sizeHint().height(), theme::scaled(8));
}

// The looks' colours and accents, without the window: a suite of its own, run
// after Appearance's has closed its window, as each change of look restyles
// every widget there is (a third of a second each with the window).

// Light's looks: Dim's and Desert's colours in place of Light's, Desert's
// burnt orange while no accent is chosen; Light's own again, at once, when
// its look is Light.
TEST(ModernLooks, TheLightLooks) {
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
    QLabel banner;
    theme::style(&banner, "color: {banner_text}; background: {banner_background}; border-color: {muted};");
    EXPECT_EQ(banner.styleSheet(), "color: #202020; background: #fff0c8; border-color: #676767;");
    theme::apply_appearance(accent);
    EXPECT_EQ(QApplication::palette().color(QPalette::Accent), accent);  // the one chosen
    theme::apply_appearance(std::nullopt);
    theme::apply_theme("light", "mocha", "desert");  // each side's own looks only
    EXPECT_EQ(theme::look(), "light");
    theme::apply_theme("light", "light", "dark");
    EXPECT_EQ(theme::look(), "light");
    EXPECT_EQ(QApplication::palette().color(QPalette::Base), theme::modern_colour("card", false));
    EXPECT_EQ(theme::modern_colour("card", false), QColor("#ffffff"));
    EXPECT_NE(QApplication::palette().color(QPalette::Accent), QColor("#903909"));  // the system's again
    EXPECT_NE(theme::accent_shown(), QColor("#903909"));
}

// The system's accent is left to Qt, which gives Windows' shade for the
// scheme in use (pale in dark, deep in light): the app sets no accent of its
// own while none is chosen, even after a look's. Kept from the start, it
// was the other scheme's after a switch, and the app and Qt set theirs in
// turn, restyling the window without end (issue #312).
TEST(ModernLooks, TheSystemsAccentIsLeftToQt) {
    theme::apply_theme("light", "desert", "dark");
    theme::apply_appearance(std::nullopt);
    if (theme::is_dark()) {
        GTEST_SKIP() << "This platform does not take the app's light.";
    }
    EXPECT_TRUE(QApplication::palette().isBrushSet(QPalette::Active, QPalette::Accent));  // Desert's own
    theme::apply_theme("light", "light", "dark");
    EXPECT_FALSE(QApplication::palette().isBrushSet(QPalette::Active, QPalette::Accent));
    EXPECT_FALSE(QApplication::palette().isBrushSet(QPalette::Active, QPalette::Highlight));
    EXPECT_EQ(theme::accent_shown(), QApplication::palette().color(QPalette::Accent));
}

// The Options panel at the widths a window has: no text is cut off, the three columns end level, and a range that
// wraps has its two times below each other.
TEST_F(Appearance, TheOptionsPanelFitsAtEveryWidth) {
    theme::apply_theme("light", "light", "dark");
    theme::apply_appearance(accent);
    auto* page = new QWidget;
    auto* layout = new QVBoxLayout(page);
    auto* panel = new OptionsPanel({GpuVendor::nvidia});
    layout->addWidget(new QWidget, 1);
    layout->addWidget(panel);
    ScrollingPage scrolled(page);
    panel->show_options(VmafOptions{}, {VmafOptions{}});
    // Its longest and its shortest description: a form is laid out anew for each.
    const std::vector<CvvdpPreset> presets = cvvdp_presets("");
    panel->show_cvvdp({presets.front().settings}, presets.front().name, "", true);
    scrolled.resize(1000, 900);
    scrolled.show();
    for (const int width : {1000, 1240, 1720}) {
        scrolled.resize(width, 900);
        QApplication::processEvents();
        panel->show_cvvdp({presets.back().settings}, presets.back().name, "", false);
        QApplication::processEvents();
        QApplication::processEvents();
        for (const QLabel* label : panel->findChildren<QLabel*>()) {
            if (label->isVisibleTo(panel) && label->wordWrap() && !label->text().isEmpty()) {
                EXPECT_GE(label->height(), label->heightForWidth(label->width()))
                    << "cut off at a width of " << width << ": " << label->text().toStdString();
            }
        }
        const auto bottom = [&](QWidget* box) { return box->mapTo(panel, box->rect().bottomLeft()).y(); };
        const int level = bottom(panel->crop_combo->parentWidget());
        EXPECT_EQ(bottom(panel->gpu_checkbox->parentWidget()), level) << "at a width of " << width;
        EXPECT_EQ(bottom(panel->cvvdp_preset_combo->parentWidget()), level) << "at a width of " << width;
        if (panel->range_start_edit->y() != panel->range_end_edit->y()) {
            EXPECT_EQ(panel->range_start_edit->x(), panel->range_end_edit->x()) << "at a width of " << width;
        }
        if (const QString folder = qEnvironmentVariable("VML_UI_SNAPSHOTS"); !folder.isEmpty()) {
            panel->grab().save(QDir(folder).filePath(QStringLiteral("options-%1.png").arg(width)));
        }
    }
}

}  // namespace
}  // namespace vml::app
