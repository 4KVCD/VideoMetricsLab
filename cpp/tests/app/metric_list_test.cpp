// Add/remove metrics' panel and Settings' Default metrics (MetricList): the
// two sections from the registry's one list, All and None, the count, the
// planes' switch apart from the metrics, and in the window, that the panel
// shows or hides columns without ticking what rows calculate.
#include <QApplication>
#include <QCheckBox>
#include <QHeaderView>
#include <QLabel>
#include <QLineEdit>
#include <QPointer>
#include <QMouseEvent>
#include <QPushButton>
#include <QScopeGuard>
#include <QSignalSpy>
#include <QTableView>
#include <QTableWidget>
#include <QTest>
#include <QToolButton>

#include <QScrollArea>
#include <QScrollBar>
#include <gtest/gtest.h>

#include <algorithm>
#include <memory>

#include "vml/metric_presentation.h"
#include <set>
#include <string>
#include <type_traits>
#include <utility>

#include "export_panel.h"
#include "i18n.h"
#include "main_window.h"
#include "table_widgets.h"
#include "test_window.h"
#include "metric_list.h"
#include "metric_order.h"
#include "vml/metrics.h"
#include "vml/settings.h"

namespace vml::app {
namespace {

using Keys = std::set<std::string>;

// All ticks a section's metrics and None unticks them, the other section's
// left alone; in the panel None keeps one metric shown, the section's first
// that was.
TEST(MetricList, AllAndNoneTickASectionKeepingOneInThePanel) {
    EXPECT_EQ(section_ticks({"vmaf"}, MetricSection::specialized, true, 1),
              (Keys{"vmaf", "psnr_yuv", "psnr_yuv_mse", "ssim_yuv", "ms_ssim", "ms_ssim_yuv", "psnr_hvs", "cambi",
                    "ciede2000", "vmaf_yuv", "3ssim", "hdr_psnr", "hdr_ssim", "hdr_ms_ssim"}));
    EXPECT_EQ(section_ticks({"vmaf", "psnr", "cambi"}, MetricSection::general_purpose, false, 1), Keys{"cambi"});
    EXPECT_EQ(section_ticks({"psnr", "ssim", "cvvdp"}, MetricSection::general_purpose, false, 1), Keys{"psnr"});
    EXPECT_EQ(section_ticks({"psnr", "ssim"}, MetricSection::general_purpose, false, 0), Keys{});
}

// The panel: the 17 metrics with their tooltips, Specialized open at first
// (#251: folded, its metrics were found only by those who knew to unfold
// it) and, folded, counted; the count of shown, the last shown kept, and
// the planes' switch apart from the metrics' ticks.
TEST(MetricList, PanelCountsTheMetricsShownAndKeepsThePlanesApart) {
    MetricList list(MetricList::Place::panel);
    const Keys general{"vmaf", "vmaf_neg", "vmaf_v1", "vmaf_hdr", "psnr", "ssim", "xpsnr",
                       "ssimulacra2", "butteraugli", "cvvdp"};
    list.set_ticked(general);
    EXPECT_EQ(list.ticked(), general);
    EXPECT_TRUE(list.specialized_open());
    const auto label_with = [&list](const QString& text) {
        for (const QLabel* label : list.findChildren<QLabel*>()) {
            if (label->text() == text) {
                return true;
            }
        }
        for (const QToolButton* heading : list.findChildren<QToolButton*>()) {  // Specialized's, which folds
            if (heading->text() == text) {
                return true;
            }
        }
        return false;
    };
    EXPECT_TRUE(label_with("10 of 23 shown"));
    EXPECT_TRUE(label_with("General purpose (10)"));
    EXPECT_TRUE(label_with("Specialized (13)"));
    list.set_specialized_open(false);  // folded still: how many of it are shown
    EXPECT_TRUE(label_with("Specialized (13) · 0 shown"));
    ASSERT_NE(list.box("cambi"), nullptr);
    EXPECT_EQ(list.box("psnr_yuv_y"), nullptr);  // a plane is no metric of the list
    EXPECT_TRUE(list.box("cambi")->toolTip().contains("24 = maximum observed"));

    QSignalSpy ticks(&list, &MetricList::ticks_changed);
    QSignalSpy planes(&list, &MetricList::planes_toggled);
    list.set_specialized_open(true);
    list.box("cambi")->click();
    EXPECT_EQ(ticks.count(), 1);
    EXPECT_TRUE(list.ticked().contains("cambi"));
    EXPECT_TRUE(label_with("11 of 23 shown"));
    ASSERT_NE(list.planes_box(), nullptr);
    list.planes_box()->click();
    EXPECT_EQ(planes.count(), 1);
    EXPECT_EQ(ticks.count(), 1);  // the switch is no metric: the ticks and the count stay
    EXPECT_TRUE(label_with("11 of 23 shown"));

    list.set_ticked(Keys{"ssim"});
    EXPECT_FALSE(list.box("ssim")->isEnabled());  // the last shown stays
    EXPECT_EQ(list.box("ssim")->toolTip(), "At least one metric must stay shown.");
    EXPECT_TRUE(list.box("psnr")->isEnabled());
    EXPECT_EQ(ticks.count(), 1);  // ticked by the code: not told

    // An accessibility press (VoiceOver, Narrator) toggles a box without a
    // click: told all the same, as a click is.
    list.box("psnr")->toggle();
    EXPECT_EQ(ticks.count(), 2);
    EXPECT_EQ(list.ticked(), (Keys{"psnr", "ssim"}));
    list.planes_box()->toggle();
    EXPECT_EQ(planes.count(), 2);
}

// The panel grows as Specialized opens and shrinks back as it folds, its
// content kept together under its heading: it kept its open height, the
// room spread as gaps between its lines (#237).
TEST(MetricList, PanelShrinksBackWhenSpecializedFolds) {
    auto* panel = new MetricsPanel(nullptr);
    const std::unique_ptr<MetricsPanel> owned(panel);
    // A layout's change reaches the window one level per pass of the event
    // loop, as it would with the app running.
    const auto settle = [] {
        for (int pass = 0; pass < 5; ++pass) {
            QApplication::processEvents();
        }
    };
    panel->list()->set_ticked(Keys{"vmaf"});
    panel->show_at(QPoint(0, 0));
    settle();
    const int open = panel->height();  // as it opens (#251)
    panel->list()->set_specialized_open(false);
    settle();
    const int folded = panel->height();
    EXPECT_LT(folded, open);
    panel->list()->set_specialized_open(true);
    settle();
    EXPECT_EQ(panel->height(), open);
    panel->list()->set_specialized_open(false);
    settle();
    EXPECT_EQ(panel->height(), folded);
    EXPECT_EQ(panel->list()->height(), panel->list()->sizeHint().height());
    panel->hide();
}

// Taller than its screen's room (Specialized open, #251, on a small screen or
// at a large scaling), the panel stays within it and its list scrolls, every
// metric still reachable; with room, nothing scrolls.
TEST(MetricList, PanelScrollsRatherThanRunPastTheScreen) {
    auto* panel = new MetricsPanel(nullptr);
    const std::unique_ptr<MetricsPanel> owned(panel);
    panel->list()->set_ticked(Keys{"vmaf"});
    // As wide as the list must be: its minimum width (72 characters) is more
    // than its size hint in the window's fonts, and a scroll area as narrow
    // as the hint cut the panel's right side off. Made so here.
    panel->list()->setMinimumWidth(panel->list()->sizeHint().width() + 200);
    panel->fit_height(0);  // no bound
    panel->show();
    QApplication::processEvents();
    const int open = panel->height();
    EXPECT_FALSE(panel->scroll()->verticalScrollBar()->isVisible());
    EXPECT_GE(panel->scroll()->viewport()->width(), panel->list()->minimumWidth());
    EXPECT_EQ(panel->list()->width(), panel->scroll()->viewport()->width());

    panel->fit_height(open / 2);
    QApplication::processEvents();
    EXPECT_LE(panel->height(), open / 2);
    QScrollBar* bar = panel->scroll()->verticalScrollBar();
    EXPECT_TRUE(bar->isVisible());
    EXPECT_GT(bar->maximum(), 0);
    bar->setValue(bar->maximum());  // the last metric in sight at the bottom
    QCheckBox* last = panel->list()->box("hdr_ms_ssim");
    ASSERT_NE(last, nullptr);
    const QPoint in_view = last->mapTo(panel->scroll()->viewport(), QPoint(0, last->height()));
    EXPECT_LE(in_view.y(), panel->scroll()->viewport()->height());

    panel->fit_height(open * 2);  // room again
    QApplication::processEvents();
    EXPECT_EQ(panel->height(), open);
    panel->hide();
}

// Each metric's few words whole in the panel, in a longer language too and
// with the list scrolled: in en-XL (dev_tools.h) the longest, PSNR YUV
// (6:1:1)'s, lost its end at the panel's edge, under a scroll bar shown
// with nothing to scroll. (The words' widths are checked best with the
// system's fonts: QT_QPA_FONTDIR=C:/Windows/Fonts.)
TEST(MetricList, EachMetricsWordsFitThePanel) {
    struct InEnglishAfter {
        ~InEnglishAfter() { set_language("en"); }
    } english;
    ASSERT_EQ(set_language(long_text_language), long_text_language);
    for (const int room : {0, 300}) {  // whole, and scrolled
        SCOPED_TRACE(room);
        auto* panel = new MetricsPanel(nullptr);
        const std::unique_ptr<MetricsPanel> owned(panel);
        panel->list()->set_ticked(Keys{"vmaf"});
        panel->fit_height(room);
        panel->show();
        for (int pass = 0; pass < 5; ++pass) {
            QApplication::processEvents();
        }
        const QWidget* viewport = panel->scroll()->viewport();
        // A scroll bar only while the list scrolls: one left from a size the
        // panel passed through took the room of the longest line's end.
        EXPECT_EQ(panel->scroll()->verticalScrollBar()->isVisible(), room > 0);
        EXPECT_EQ(panel->list()->width(), viewport->width());
        int checked = 0;
        for (const QCheckBox* box : panel->list()->findChildren<QCheckBox*>()) {
            if (!box->isVisible()) {
                continue;
            }
            const int right = box->mapTo(viewport, QPoint(box->width(), 0)).x();
            EXPECT_GE(box->width(), box->sizeHint().width()) << box->text().toStdString();
            EXPECT_LE(right, viewport->width()) << box->text().toStdString();
            ++checked;
        }
        EXPECT_GT(checked, 20);
        panel->hide();
    }
}

// Settings: Specialized open, any number ticked, no switch for the planes.
TEST(MetricList, SettingsListsAllSeventeenOpen) {
    MetricList list(MetricList::Place::settings);
    EXPECT_TRUE(list.specialized_open());
    EXPECT_EQ(list.planes_box(), nullptr);
    list.set_ticked(Keys{"psnr"});
    EXPECT_TRUE(list.box("psnr")->isEnabled());
    list.box("psnr")->click();
    EXPECT_TRUE(list.ticked().empty());
}

// A plane's tooltip says whose plane it is, then its metric's text, without
// its metric's bands.
TEST(MetricList, PlanesTipsAreTheirMetrics) {
    const QString tip = metric_tip("ssim_yuv_u");
    EXPECT_TRUE(tip.startsWith("SSIM U: the U plane alone, calculated with SSIM YUV (6:1:1).")) << tip.toStdString();
    EXPECT_TRUE(tip.contains("MSU codec comparisons"));
    EXPECT_FALSE(tip.contains("VideoMetricsLab bands"));
    EXPECT_TRUE(metric_tip("ssim_yuv").contains("VideoMetricsLab bands"));
}

// In the window: showing a metric with the panel shows its column and saves
// it shown, and leaves its tick, what rows calculate, as it was; the planes'
// switch shows their columns and is saved apart. Their headers say what they
// measure.
class MetricsPanelInWindow : public WindowTest {
protected:
    static MetricList* open_panel() {
        if (QPushButton* button = button_saying(window_, "Add/remove metrics")) {
            button->click();
        }
        auto* panel = qobject_cast<MetricsPanel*>(visible_panel());
        return panel == nullptr ? nullptr : panel->list();
    }

    void TearDown() override {
        // The window survives the test, even on a fatal assertion.
        for (auto* panel : window_->findChildren<PopupPanel*>()) {
            if (panel->isVisible()) panel->close();
        }
        QApplication::sendPostedEvents(nullptr, QEvent::DeferredDelete);
    }

    static PopupPanel* visible_panel() {
        PopupPanel* shown = nullptr;
        for (auto* panel : window_->findChildren<PopupPanel*>()) {
            if (!panel->isVisible()) continue;
            EXPECT_EQ(shown, nullptr) << "more than one popup";
            shown = panel;
        }
        return shown;
    }

    // Offscreen Qt does not replay presses. Send the closing press again
    // with its original timestamp, then a fresh one, as on Windows (#237).
    template <typename Panel>
    static void check_popup(QPushButton* button) {
        ASSERT_NE(button, nullptr);
        const QPoint anchor = button->mapToGlobal(button->rect().center());
        const auto mouse = [](QWidget* target, QEvent::Type type, QPoint global, quint64 time) {
            QMouseEvent event(type, target->mapFromGlobal(global), global, Qt::LeftButton,
                              type == QEvent::MouseButtonPress ? Qt::LeftButton : Qt::NoButton, Qt::NoModifier);
            event.setTimestamp(time);
            QApplication::sendEvent(target, &event);
        };
        QPointer<Panel> previous;
        enum class Open { space, invoke, press };
        for (auto action : {Open::space, Open::invoke, Open::press}) {
            SCOPED_TRACE(action == Open::space ? "Space then Esc"
                                               : action == Open::invoke ? "click and replay" : "fresh press");
            ASSERT_EQ(visible_panel(), nullptr);
            if (action == Open::space) {
                QTest::keyClick(button, Qt::Key_Space);
            } else if (action == Open::invoke) {
                button->click();
            } else {
                mouse(button, QEvent::MouseButtonPress, anchor, 101);
                EXPECT_NE(visible_panel(), nullptr) << "must open before release";
                EXPECT_TRUE(button->isDown());
                mouse(button, QEvent::MouseButtonRelease, anchor, 101);
            }
            QPointer<Panel> panel = qobject_cast<Panel*>(visible_panel());
            ASSERT_NE(panel.data(), nullptr);
            if (previous) {
                EXPECT_EQ(panel.data(), previous.data());
            }
            EXPECT_TRUE(button->isDown());

            if (action == Open::space) {
                QTest::keyClick(panel.data(), Qt::Key_Escape);
                QApplication::sendPostedEvents(nullptr, QEvent::DeferredDelete);
            } else {
                const bool on_button = action == Open::invoke;
                const int left = std::min(button->mapToGlobal(QPoint()).x(), panel->mapToGlobal(QPoint()).x());
                const QPoint at = on_button ? anchor : QPoint(left - 1, anchor.y());
                const quint64 time = on_button ? 100 : 102;
                const auto release = qScopeGuard([&] { mouse(button, QEvent::MouseButtonRelease, at, time); });
                mouse(panel.data(), QEvent::MouseButtonPress, at, time);
                ASSERT_NE(panel.data(), nullptr);
                EXPECT_EQ(panel->testAttribute(Qt::WA_NoMouseReplay), on_button);
                QApplication::sendPostedEvents(nullptr, QEvent::DeferredDelete);
                EXPECT_EQ(visible_panel(), nullptr);
                EXPECT_FALSE(button->isDown());
                if (on_button) {
                    ASSERT_TRUE(panel || (std::is_same_v<Panel, MetricsPanel>));
                    mouse(button, QEvent::MouseButtonPress, at, time);
                    EXPECT_EQ(visible_panel(), nullptr) << "replayed press reopened the popup";
                    EXPECT_FALSE(button->isDown());
                }
            }
            EXPECT_FALSE(button->isDown());
            EXPECT_EQ(visible_panel(), nullptr);
            // The window reuses Export, but creates a new Metrics panel each time.
            ASSERT_EQ(panel.isNull(), (std::is_same_v<Panel, MetricsPanel>));
            previous = panel;
        }
    }
};

TEST_F(MetricsPanelInWindow, APressOpensThePanelAtOnce) {
    check_popup<MetricsPanel>(button_saying(window_, "Add/remove metrics"));
}

TEST_F(MetricsPanelInWindow, ExportButtonOpensAndClosesItsPanel) {
    check_popup<ExportPanel>(window_->findChild<QPushButton*>("tabExportButton"));
}

TEST_F(MetricsPanelInWindow, ShowingAMetricLeavesWhatRowsCalculate) {
    auto* table = window_->findChild<FillColumnTable*>();
    auto* header = window_->findChild<CheckableHeaderView*>();
    ASSERT_NE(table, nullptr);
    ASSERT_NE(header, nullptr);
    const auto cleanup = qScopeGuard([] { clear_rows(); });
    add_psnr_row("test.mkv");  // Row opts out even though the column header is ticked.
    const auto cambi = table->model()->index(0, col_cambi);
    EXPECT_FALSE(cambi.data(Qt::DisplayRole).isValid());
    EXPECT_TRUE(table->isColumnHidden(col_cambi));
    EXPECT_TRUE(header->is_checked(col_cambi));  // ticked but hidden at first
    EXPECT_TRUE(header->is_checked(col_psnr_yuv));
    MetricList* list = open_panel();
    ASSERT_NE(list, nullptr);
    list->box("cambi")->click();
    list->box("psnr_yuv")->click();
    EXPECT_FALSE(table->isColumnHidden(col_cambi));
    EXPECT_TRUE(header->is_checked(col_cambi));
    ASSERT_TRUE(cambi.data(Qt::CheckStateRole).isValid());
    EXPECT_EQ(cambi.data(Qt::CheckStateRole).toInt(), Qt::Unchecked);
    EXPECT_TRUE(table->isColumnHidden(col_psnr_yuv_y));
    list->planes_box()->click();
    EXPECT_FALSE(table->isColumnHidden(col_psnr_yuv_y));
    const auto plane = table->model()->index(0, col_psnr_yuv_y);
    EXPECT_FALSE(plane.data(Qt::CheckStateRole).isValid());
    EXPECT_TRUE(plane.data(Qt::ToolTipRole).toString().contains("PSNR"));
    EXPECT_TRUE(table->isColumnHidden(col_ssim_yuv_y));  // its metric hidden
    const Settings saved = saved_settings();
    EXPECT_TRUE(saved.show_yuv_planes);
    EXPECT_TRUE(saved.computes_by_default("cambi"));
    EXPECT_EQ(std::count(saved.hidden_metrics.begin(), saved.hidden_metrics.end(), "cambi"), 0);
    EXPECT_EQ(std::count(saved.hidden_metrics.begin(), saved.hidden_metrics.end(), "ssim_yuv"), 1);
    const auto tip = table->model()->headerData(col_psnr_yuv_y, Qt::Horizontal, Qt::ToolTipRole);
    EXPECT_TRUE(tip.toString().contains("the Y plane alone"));
    list->window()->close();
}

// Each video's remove mark starts its row, as Metric Graphs' lines have it,
// frozen with the tick box and File name, and drawn there too (the frozen
// columns are a view of their own).
TEST_F(MetricsPanelInWindow, AVideosRemoveMarkStartsItsRow) {
    auto* table = window_->findChild<FillColumnTable*>();
    ASSERT_NE(table, nullptr);
    const QHeaderView* header = table->horizontalHeader();
    EXPECT_EQ(header->logicalIndex(0), col_remove);
    EXPECT_EQ(header->logicalIndex(1), col_check);
    EXPECT_EQ(header->logicalIndex(2), col_path);
    EXPECT_NE(dynamic_cast<RemoveMarkDelegate*>(table->itemDelegateForColumn(col_remove)), nullptr);
    EXPECT_TRUE(table->viewport()->testAttribute(Qt::WA_Hover));  // its hover drawn
    const auto* frozen = table->findChild<QTableView*>(QStringLiteral("frozenColumns"));
    ASSERT_NE(frozen, nullptr);
    EXPECT_EQ(frozen->itemDelegateForColumn(col_remove), table->itemDelegateForColumn(col_remove));
    for (const int column : {col_remove, col_check, col_path}) {
        EXPECT_FALSE(frozen->horizontalHeader()->isSectionHidden(column)) << column;  // frozen
    }
    EXPECT_TRUE(frozen->horizontalHeader()->isSectionHidden(col_info));
}

// A metric's column dragged to another place puts the metric there in every
// list (shown_metrics) and saves the order; dropped among the video's
// columns, it comes first. A plane's column or a video's column goes back
// to its place. Default order, in Add/remove metrics, puts the registry's
// back.
TEST_F(MetricsPanelInWindow, ADraggedMetricColumnSetsTheOrderShown) {
    auto* table = window_->findChild<FillColumnTable*>();
    ASSERT_NE(table, nullptr);
    QHeaderView* header = table->horizontalHeader();
    const auto first_keys = [](std::size_t count) {
        std::vector<std::string> keys;
        for (const MetricDefinition* metric : shown_metrics()) {
            if (!metric->is_plane() && keys.size() < count) {
                keys.emplace_back(metric->key);
            }
        }
        return keys;
    };
    const auto saved_order = [] { return saved_settings().metric_order; };
    header->moveSection(header->visualIndex(col_cambi), header->visualIndex(col_psnr));
    EXPECT_EQ(first_keys(6), (std::vector<std::string>{"vmaf", "vmaf_neg", "vmaf_v1", "vmaf_hdr", "cambi", "psnr"}));
    EXPECT_EQ(header->visualIndex(col_cambi) + 1, header->visualIndex(col_psnr));
    ASSERT_EQ(metric_columns().size(), shown_metrics().size());
    for (std::size_t i = 0; i < metric_columns().size(); ++i) {
        const auto* physical = metric_column_of(metric_columns()[i].column);
        ASSERT_NE(physical, nullptr);
        EXPECT_EQ(physical->key, shown_metrics()[i]->key);
    }
    const std::vector<std::string> saved = saved_order();
    ASSERT_GE(saved.size(), 6U);
    EXPECT_EQ(std::vector<std::string>(saved.begin(), saved.begin() + 6), first_keys(6));
    header->moveSection(header->visualIndex(col_ciede2000), header->visualIndex(col_info));
    EXPECT_EQ(first_keys(2), (std::vector<std::string>{"ciede2000", "vmaf"}));
    EXPECT_EQ(header->logicalIndex(3), col_info);  // the video's columns back in place
    const std::vector<std::string> before = saved_order();
    const int plane_at = header->visualIndex(col_psnr_yuv_y);
    header->moveSection(plane_at, header->visualIndex(col_vmaf));
    EXPECT_EQ(header->visualIndex(col_psnr_yuv_y), plane_at);
    EXPECT_EQ(header->visualIndex(col_psnr_yuv_y), header->visualIndex(col_psnr_yuv) + 1);  // after its metric
    header->moveSection(header->visualIndex(col_scaling), header->visualIndex(col_vmaf));
    EXPECT_EQ(header->logicalIndex(5), col_scaling);
    EXPECT_EQ(saved_order(), before);
    // With the mouse, the header's own drag: the columns put back from inside
    // its release. The metric after the first, dropped on the video's info
    // column, goes first; the info column stays where it was.
    const int dragged = header->logicalIndex(header->visualIndex(col_ciede2000) + 1);
    ASSERT_FALSE(header->isSectionHidden(dragged));
    ASSERT_FALSE(header->isSectionHidden(col_info));
    const auto centre = [header](int logical) {
        return QPointF(header->sectionViewportPosition(logical) + header->sectionSize(logical) / 2.0,
                       header->height() / 2.0);
    };
    const auto mouse = [header](QEvent::Type type, QPointF at, Qt::MouseButtons held) {
        QMouseEvent event(type, at, header->viewport()->mapToGlobal(at), Qt::LeftButton, held, Qt::NoModifier);
        QApplication::sendEvent(header->viewport(), &event);
    };
    mouse(QEvent::MouseButtonPress, centre(dragged), Qt::LeftButton);
    mouse(QEvent::MouseMove, centre(dragged) - QPointF(20, 0), Qt::LeftButton);
    mouse(QEvent::MouseMove, centre(col_info), Qt::LeftButton);
    mouse(QEvent::MouseButtonRelease, centre(col_info), Qt::NoButton);
    EXPECT_EQ(header->visualIndex(dragged) + 1, header->visualIndex(col_ciede2000));
    EXPECT_EQ(header->logicalIndex(3), col_info);
    EXPECT_EQ(saved_order().front(), first_keys(1).front());
    EXPECT_EQ(first_keys(2).back(), "ciede2000");
    MetricList* list = open_panel();
    ASSERT_NE(list, nullptr);
    auto* panel = qobject_cast<MetricsPanel*>(list->window());  // this one: an earlier test's may be left closed
    ASSERT_NE(panel, nullptr);
    ASSERT_TRUE(panel->default_order_button()->isEnabled());
    panel->default_order_button()->click();
    EXPECT_TRUE(saved_order().empty());
    EXPECT_EQ(shown_metrics(), ordered_metrics({}));
    EXPECT_FALSE(panel->default_order_button()->isEnabled());
    panel->close();
}

TEST(MetricList, PanelFilterNarrowsMetricsWithoutChangingTicks) {
    auto* panel = new MetricsPanel(nullptr);
    const std::unique_ptr<MetricsPanel> owned(panel);
    MetricList* list = panel->list();
    ASSERT_NE(list->filter_edit(), nullptr);
    list->set_ticked(Keys{"vmaf", "psnr"});
    list->set_specialized_open(false);
    panel->fit_height(0);
    panel->show();
    QApplication::processEvents();

    // Two-column layout: Specialized sits to the right of General purpose.
    EXPECT_GT(list->box("cambi")->mapTo(list, QPoint(0, 0)).x(), list->box("vmaf")->mapTo(list, QPoint(0, 0)).x());
    const int open_width = panel->width();

    // Filtering temporarily opens Specialized and hides non-matching rows without changing ticks.
    list->filter_edit()->setText("hdr psnr");
    QApplication::processEvents();
    EXPECT_TRUE(list->box("hdr_psnr")->isVisible());
    EXPECT_FALSE(list->box("vmaf")->isVisible());
    EXPECT_EQ(list->ticked(), (Keys{"vmaf", "psnr"}));
    EXPECT_EQ(panel->width(), open_width);  // Width stays stable while filtering.

    // Esc clears a non-empty filter instead of closing the popup; clearing restores fold state.
    QTest::keyClick(list->filter_edit(), Qt::Key_Escape);
    QApplication::processEvents();
    EXPECT_TRUE(panel->isVisible());
    EXPECT_TRUE(list->filter_edit()->text().isEmpty());
    EXPECT_FALSE(list->specialized_open());
    EXPECT_TRUE(list->box("vmaf")->isVisible());
    panel->hide();
}

}  // namespace
}  // namespace vml::app
