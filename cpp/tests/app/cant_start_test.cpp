// Issue #239. Early clicks wait for pending work. Invalid requests explain
// the fix over the affected control. The harness fails any modal dialog.
#include <QAccessible>
#include <QApplication>
#include <QComboBox>
#include <QLineEdit>
#include <QPushButton>
#include <QScopeGuard>
#include <QSignalSpy>
#include <QSpinBox>
#include <QTest>
#include <QVBoxLayout>

#include <gtest/gtest.h>

#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include "callout.h"
#include "empty_tools.h"
#include "frame_compare_panel.h"
#include "../device_groups.h"
#include "vml/content_alignment.h"
#include "main_window.h"
#include "result_tabs.h"
#include "options_panel.h"
#include "test_scopes.h"
#include "test_window.h"
#include "ffmpeg_presence.h"
#include "run_waits.h"
#include "settings_panel.h"
#include "vml/metrics.h"
#include "vml/platform/blocking_calls.h"
#include "vml/platform/system.h"
#include "vml/run_file.h"
#include "vml/settings.h"
#include "vml/video_reader.h"
#include "waiting_note.h"

namespace vml::app {

namespace {

using State = RowAlignment::State;
using Outcome = Alignment::Outcome;
const ComparedRange common_length{0, 390, RangeUnit::frames};
constexpr auto first_path = "C:/clips/crf20.mkv";
constexpr auto second_path = "C:/clips/crf22.mkv";

VideoInfo alignment_video(const char* path = "C:/clips/reference.mkv", double seconds = 40, double fps = 10) {
    VideoInfo info;
    info.path = path;
    info.width = 640;
    info.height = 360;
    info.fps = info.nominal_fps = info.average_fps = fps;
    info.duration = seconds;
    info.codec_name = "h264";
    info.format_name = "matroska,webm";
    return info;
}

// Lets a callout that has closed go (deleteLater), and what it queued run.
void settle() {
    QApplication::processEvents();
    QApplication::sendPostedEvents(nullptr, QEvent::DeferredDelete);
    QApplication::processEvents();
}

// Whether `mark`, an accent edge, lies around `widget` (in the window).
bool edges(QWidget* mark, QWidget* widget) {
    const QRect around(widget->mapTo(widget->window(), QPoint(0, 0)), widget->size());
    return mark->isVisible() && mark->geometry().contains(around) &&
           around.adjusted(-4, -4, 4, 4).contains(mark->geometry());
}

}  // namespace

TEST(Callout, SaysWhyOverTheAnchorAndClosesOnItsButtonEscOrAClickElsewhere) {
    QWidget window;
    auto* layout = new QVBoxLayout(&window);
    auto* field = new QLineEdit;
    layout->addWidget(field);
    layout->addStretch(1);
    auto* anchor = new QPushButton("Calculate metrics");
    layout->addWidget(anchor);
    window.resize(600, 400);
    window.show();
    ASSERT_TRUE(activate(&window));

    int fixed = 0;
    Callout* callout = Callout::open(anchor, "Choose a reference video first", "Each test video is scored against it.",
                                     Callout::Action{"Browse...", [&fixed] { ++fixed; }}, {{field}});
    ASSERT_TRUE(callout->isVisible());
    EXPECT_EQ(Callout::current(), callout);
    EXPECT_EQ(callout->title(), "Choose a reference video first");
    EXPECT_EQ(callout->text(), "Each test video is scored against it.");
    EXPECT_EQ(callout->accessibleName(), callout->title());  // said to a screen reader
    // Over the anchor, the arrow's tip just above it.
    const int anchor_top = anchor->mapToGlobal(QPoint(0, 0)).y();
    EXPECT_LT(callout->geometry().center().y(), anchor_top);
    EXPECT_GE(callout->geometry().bottom(), anchor_top);  // its shadow's room, below the arrow's tip
    EXPECT_LE(callout->geometry().bottom(), anchor_top + 12);
    EXPECT_EQ(QApplication::focusWidget(), callout->action_button());
    const std::vector<QWidget*> marks = callout->outlines();
    ASSERT_EQ(marks.size(), 2U);
    EXPECT_TRUE(edges(marks[0], anchor));
    EXPECT_TRUE(edges(marks[1], field));

    // Its button: closed, the marks gone, then the fix done.
    callout->action_button()->click();
    EXPECT_EQ(fixed, 0);  // not under the popup
    settle();
    EXPECT_EQ(fixed, 1);
    EXPECT_EQ(Callout::current(), nullptr);
    EXPECT_EQ(window.findChildren<QWidget*>(Qt::FindDirectChildrenOnly).size(), 2);  // the field and the anchor

    // Esc, with no button: nothing done.
    callout = Callout::open(anchor, "No smaller size to test", "Text.");
    EXPECT_EQ(callout->action_button(), nullptr);
    QTest::keyClick(callout, Qt::Key_Escape);
    settle();
    EXPECT_EQ(Callout::current(), nullptr);

    // A press outside it.
    callout = Callout::open(anchor, "Title", "Text.");
    QTest::mouseClick(callout, Qt::LeftButton, {}, QPoint(-30, -30));
    settle();
    EXPECT_EQ(Callout::current(), nullptr);
    EXPECT_EQ(fixed, 1);

    // A press on the anchor: closed, and the anchor clicked, once.
    QSignalSpy clicked(anchor, &QPushButton::clicked);
    callout = Callout::open(anchor, "Title", "Text.");
    QTest::mouseClick(callout, Qt::LeftButton, {},
                      callout->mapFromGlobal(anchor->mapToGlobal(anchor->rect().center())));
    settle();
    EXPECT_EQ(Callout::current(), nullptr);
    EXPECT_EQ(clicked.count(), 1);

    // Replacing a popup disposes the old one. Long names wrap intact.
    QPointer<Callout> first(Callout::open(anchor, "First", "Text."));
    const int width = first->width();
    const QString title = QString(120, QLatin1Char('x')) + " has no metrics chosen";
    Callout* second = Callout::open(anchor, title, "Text.");
    settle();
    EXPECT_EQ(first, nullptr);
    EXPECT_EQ(Callout::current(), second);
    EXPECT_EQ(second->width(), width);
    EXPECT_EQ(second->title(), title);
    second->close();
    settle();
}

class CantStartTest : public WindowTest {
protected:
    static void SetUpTestSuite() { make_window(Settings::load(), QSize(1400, 1000)); }
    void SetUp() override {
        dialogs_ = window_->dialogs_;
        use_cache_ = window_->settings_.use_cache;
        align_by_content_ = window_->settings_.align_by_content;
        theme_ = window_->settings_.theme;
        default_options_ = window_->default_options_;
        ASSERT_TRUE(activate(window_));
        window_->tabs_->setCurrentIndex(tab_videos);
    }
    void TearDown() override {
        if (Callout* open = Callout::current()) {
            open->close();
        }
        if (QWidget* popup = QApplication::activePopupWidget()) {
            popup->close();
        }
        settle();
        if (window_->run_ != nullptr) {
            window_->run_->cancel();
        }
        EXPECT_TRUE(QTest::qWaitFor([] { return window_->run_ == nullptr; }));  // its end told, its threads joined
        clear_rows();
        window_->dialogs_ = dialogs_;
        window_->settings_.use_cache = use_cache_;
        window_->settings_.align_by_content = align_by_content_;
        window_->settings_.theme = theme_;
        window_->default_options_ = default_options_;
        window_->fake_run_ = FakeRun::none;
    }

    static void clear_rows() {
        window_->read_batches_.batches_.clear();
        window_->remove_all_rows();
        window_->rows_.clear_reference();
        // What else the window keeps for the next test: a path typed, which its click would read, and a lookup of
        // saved scores still under way, which its run would wait for.
        window_->source_edit_->clear();
        (void)window_->interrupt_lookups();
    }

    static void set_reference(int width = 640, int height = 360) {
        VideoInfo info;
        info.path = "C:/clips/reference.mkv";
        info.width = width;
        info.height = height;
        info.fps = 30;
        info.codec_name = "h264";
        window_->rows_.set_reference(info);
    }
    static RowData& data(int row) { return *window_->rows_[static_cast<std::size_t>(row)]; }

    static void choose_metrics(int row, std::string_view enabled = {}) {
        RowData& video = data(row);
        for (const MetricDefinition& metric : metrics()) {
            if (metric.ffmpeg_binding) {
                video.options.set_metric_enabled(metric.key, metric.key == enabled);
            }
        }
        video.extra_metric_keys.clear();
    }

    static QPushButton* run_button() { return window_->run_button_; }
    static void add_resolution_test() { window_->on_add_resample_test(); }
    static QPushButton* resolution_test_button() { return window_->add_resample_button_; }
    static QPushButton* add_files_button() { return window_->add_files_button_; }
    static QPushButton* metrics_button() { return window_->metrics_button_; }
    static std::set<std::string> hidden_metrics() { return window_->hidden_metrics_; }
    static void set_hidden_metrics(const std::set<std::string>& hidden) { window_->hidden_metrics_ = hidden; }
    static void hint_not_shown_yet() {
        window_->settings_.metrics_hint_shown = false;
        window_->settings_changed();
    }
    static void drop_videos(const QStringList& paths) { window_->on_files_dropped_on_table(paths); }
    static QWidget* table() { return window_->videos_->table().viewport(); }
    static QComboBox* scale_combo() { return window_->options_panel_->scale_direction_combo; }
    static Dialogs& dialogs() { return window_->dialogs_; }
    static void show_tab(int tab) { window_->tabs_->setCurrentIndex(tab); }
    static QPushButton* cancel_button() { return window_->cancel_button_; }
    static WaitingNote* reads_note() { return window_->reads_note_; }
    static QPushButton* pause_button() { return window_->pause_button_; }

    // Unprobed row. CPU PSNR avoids GPU and FFmpeg queries.
    static int add_unread_row(const char* path, int batch = -1) {
        if (batch >= 0) window_->read_batches_.batches_.at(batch).unread.insert(QString::fromUtf8(path));
        const int row = window_->add_table_row(window_->default_row(path));
        window_->set_row_status(row, RowState::reading);
        choose_metrics(row, "psnr");
        auto& options = data(row).options;
        test::put(options.devices, "vmaf", MetricDevice::cpu);
        test::put(options.devices, "psnr", MetricDevice::cpu);
        options.gpu_decode = false;
        return row;
    }

    // Queue a read without touching disk. The test supplies each answer.
    static ReadAnswers pending_reads(std::initializer_list<const char*> paths, bool reread = false) {
        fake_the_run();
        set_reference();
        ReadAnswers callbacks;
        const int batch = window_->read_batches_.start({},
            {.probed = [](Probed&& probed) { window_->on_probed(std::move(probed)); },
             .lane_probed = [] { window_->on_lane_probed(); }},
            window_->read_progress(), [&](ReadAnswers answers) {
                callbacks = std::move(answers);
                return test_session().videos().read({}, ReadRules{});
            });
        for (const auto* path : paths) {
            add_unread_row(path, batch);
        }
        if (reread) {
            window_->check_rows_against_new_source(window_->rows_.reference()->path);
        }
        return callbacks;
    }
    // `path` read as the reference's size; or not read, with `error`.
    static Probed read(const char* path, const QString& error = QString()) {
        Probed probed{QString::fromUtf8(path), std::nullopt, error};
        if (error.isEmpty()) {
            VideoInfo info = *window_->rows_.reference();
            info.path = path;
            probed.info = info;
        }
        return probed;
    }
    static void finish_read(ReadAnswers& answers, Probed probed) {
        answers.probed(std::move(probed));
        answers.lane_probed();
        settle();
    }

    static void fake_the_run() {
        window_->fake_run_ = FakeRun::endless;
        window_->settings_.use_cache = false;
    }
    static bool run_started() { return window_->run_ != nullptr; }
    static bool reading_videos() { return window_->reading_videos(); }
    // Row `row` shows PSNR from before and SSIMULACRA2 of the run under way, which is withdrawn.
    static void withdraw_the_runs_score(int row) {
        auto shown = std::make_shared<CompletedRun>();
        for (const char* key : {"psnr", "ssimulacra2"}) {
            shown->result.metric_results.add(FrameMetricResult{key, {0, 1}, {0.0, 0.1}, {40.0f, 41.0f}, {}});
        }
        shown->partial = true;
        data(row).completed_run = shown;
        window_->on_run_event(run_events::ScoresWithdrawn{0, {"ssimulacra2"}});
    }
    static void fail_the_first_video() { window_->on_job_failed(0, "the redo failed", {}); }
    static void end_the_run_cancelled() {
        window_->on_cancel_clicked();
        EXPECT_TRUE(QTest::qWaitFor([] { return window_->run_ == nullptr; }));
    }
    static std::size_t run_videos() { return window_->run_book_.jobs().size(); }

    // A 40 s reference at 10 fps and a 39 s test. Install the check before
    // the row is read so the window never launches an alignment worker.
    static int shorter(State state = State::checking, const char* path = "C:/clips/short.mkv",
                       std::optional<Alignment> result = std::nullopt) {
        const VideoInfo reference = alignment_video();
        window_->rows_.set_reference(reference);
        window_->settings_.align_by_content = true;
        const int row = add_unread_row(path);
        auto& alignment = data(row).alignment.emplace();
        alignment.state = state;
        alignment.reference = reference.path;
        alignment.id = ++window_->next_alignment_id_;
        if (result) {
            alignment.found = pair_of(*result);
        }
        window_->set_row_info(row, alignment_video(path, 39));
        window_->set_row_status(row, RowState::not_calculated);
        return row;
    }
    static PairAlignment pair_of(const Alignment& alignment) {
        PairAlignment pair;
        pair.alignment = alignment;
        pair.message = alignment_message(alignment);
        if (const std::optional<Leads> leads = alignment_leads(alignment)) {
            pair.common = ComparedRange{0, alignment.common_frames, RangeUnit::frames};
            pair.leads = *leads;
        }
        return pair;
    }
    // A made-up alignment of the 40 s reference and a 39 s test video.
    static Alignment found(Alignment::Outcome outcome, bool safe = false) {
        Alignment alignment;
        alignment.outcome = outcome;
        alignment.fps = 10;
        alignment.reference_frames = 400;
        alignment.test_frames = 390;
        WindowMatch start;
        start.place = "start";
        start.verdict = outcome == Alignment::Outcome::uncertain && !safe ? WindowMatch::Verdict::ambiguous
                                                                           : WindowMatch::Verdict::trusted;
        start.offset = outcome == Alignment::Outcome::offset ? 136 : 0;
        alignment.windows.push_back(start);
        alignment.offset = start.offset;
        if (start.verdict == WindowMatch::Verdict::trusted) {
            alignment.checks.push_back({"start", start.offset, 0, 48, 40.0, 10.0, 10.0, true});
        }
        if (common_length_safe(alignment)) {
            alignment.common_frames = 390;
        }
        return alignment;
    }
    static int check_id(int row) { return data(row).alignment.value().id; }
    static void report_progress(int id, double share) { window_->on_alignment_progress(id, share); }
    static void finish_check(int id, const Alignment& result) {
        window_->on_alignment_ended(id, pair_of(result), {}, false);
    }
    static ComparedRange range_of(int row) { return data(row).options.compared_range(); }
    static QString media_info(int row) { return *window_->videos_->text(row, col_info); }
    static QString length_note() { return window_->length_note_; }
    static bool length_note_plain() { return window_->length_note_plain_; }
    static void refresh_length_note() { window_->refresh_length_note(); }
    // "Test both" for `row`, made another size than the reference: the row added.
    static int add_other_direction(int row) {
        VideoInfo& info = *data(row).video_info;
        info.width = 320;
        info.height = 180;
        window_->add_companions({row});
        return static_cast<int>(window_->rows_.size()) - 1;
    }
    // What the footer says a new reference took away.
    static QString removed_note() { return window_->removed_note_; }
    static QString removed_note_tip() { return window_->removed_note_tip_; }
    static int add_row(const char* path = first_path, bool psnr_only = true) {
        const int row = psnr_only ? add_unread_row(path) : window_->add_table_row(window_->default_row(path));
        VideoInfo info = *window_->rows_.reference();
        info.path = path;
        window_->set_row_info(row, info);
        if (psnr_only) {
            window_->set_row_status(row, RowState::not_calculated);
        }
        return row;
    }
    static int prepare_run() {
        fake_the_run();
        set_reference();
        return add_row();
    }
    // Another reference, as one read: the rows' checks of the last are dropped.
    static void another_reference() {
        VideoInfo other = *window_->rows_.reference();
        other.path = "C:/clips/other_reference.mkv";
        window_->settings_.align_by_content = false;  // no check of the window's own (no FFmpeg here)
        window_->rows_.set_reference(other);
        window_->check_rows_against_new_source(other.path);
    }
    static std::optional<FrameComparisonEntry> frame_entry(int row) {
        return frame_comparison_entry(data(row), window_->rows_.reference());
    }
    static void start_checks() { window_->start_alignment_checks(); }
    static void import_run(const VideoInfo& reference, const std::filesystem::path& path) {
        window_->rows_.set_reference(reference);
        window_->load_saved_run(path);
    }
    static int row_count() { return static_cast<int>(window_->rows_.size()); }
    // The run's end told while the window closes (~MainWindow's set_run_ui_active(false)), checks
    // looked at again as it does.
    static void run_end_told_while_closing() {
        window_->closing_ = true;
        window_->start_alignment_checks();
        window_->closing_ = false;
    }

    static void type_reference(const QString& path) {
        QLineEdit* edit = reference_edit();
        edit->setFocus(Qt::TabFocusReason);
        ASSERT_EQ(QApplication::focusWidget(), edit);
        edit->selectAll();
        QTest::keyClicks(edit, path);
    }
    static void select_row(int row) {  // -1: none
        if (row < 0) {
            window_->videos_->table().clearSelection();
        } else {
            window_->videos_->table().selectRow(row);
        }
        QApplication::processEvents();
    }
    static QLineEdit* reference_edit() { return window_->source_edit_; }
    // What new rows start with, and a Settings edit (on_edited's defaults_changed).
    static VmafOptions& default_options() { return window_->default_options_; }
    static Settings& settings() { return window_->settings_; }
    static void settings_edited() { window_->on_default_settings_changed(); }
    static QSpinBox* subsample_box() { return window_->options_panel_->subsample_spin; }
    static auto& videos() { return *window_->videos_; }
    static void test_both() { window_->add_companions({}); }
    static FfmpegPresence& ffmpeg() { return *window_->ffmpeg_; }
    static RunWaits& waits() { return *window_->waits_; }
    static QLineEdit* ffmpeg_folder_edit() { return window_->settings_panel_->ffmpeg_edit; }

    Dialogs dialogs_;  // the window's own, given back after each test
    bool use_cache_ = true;  // and Settings' saved scores
    bool align_by_content_ = true;  // and lining up by content
    std::string theme_;
    VmafOptions default_options_;  // what new rows start with
};

TEST_F(CantStartTest, MissingReferenceOffersBrowseAtTheClickAndTinyReferenceHasNoSmallerSize) {
    int browsed = 0;
    dialogs().open_file_at = [&browsed](const QString&, const QString&, const QString&) {
        ++browsed;
        return QString();  // Cancel
    };
    for (const auto& [anchor, click] : std::vector<std::pair<QWidget*, std::function<void()>>>{
             {run_button(), [] { run_button()->click(); }},
             {resolution_test_button(), [] { add_resolution_test(); }},
             {scale_combo(), [] {
                  test_both();
                  QApplication::processEvents();  // said once the drop-down's list has closed
              }}}) {
        click();
        Callout* callout = Callout::current();
        ASSERT_NE(callout, nullptr) << anchor->objectName().toStdString();
        EXPECT_EQ(callout->title(), "Choose a reference video first");
        EXPECT_EQ(callout->text(), "Each test video is scored against it.");
        ASSERT_NE(callout->action_button(), nullptr);
        EXPECT_EQ(callout->action_button()->text(), "Browse...");
        const std::vector<QWidget*> marks = callout->outlines();
        ASSERT_EQ(marks.size(), 2U);
        EXPECT_EQ(edges(marks[0], anchor), anchor->isVisible());
        EXPECT_TRUE(edges(marks[1], reference_edit()));
        callout->action_button()->click();
        settle();
    }
    EXPECT_EQ(browsed, 3);  // the reference's file dialog, each time

    show_tab(tab_graph);
    run_button()->click();  // shortcut from another tab
    ASSERT_NE(Callout::current(), nullptr);
    EXPECT_EQ(tabs_->currentIndex(), tab_videos);
    EXPECT_TRUE(run_button()->isVisible());
    Callout::current()->close();
    settle();

    set_reference(16, 16);
    add_resolution_test();
    Callout* callout = Callout::current();
    ASSERT_NE(callout, nullptr);
    EXPECT_EQ(callout->title(), "No smaller size to test");
    EXPECT_EQ(callout->text(), "This reference is already as small as the smallest resolution test (16 pixels wide).");
    EXPECT_EQ(callout->action_button(), nullptr);
    ASSERT_EQ(callout->outlines().size(), 1U);
    EXPECT_TRUE(edges(callout->outlines()[0], resolution_test_button()));
}

TEST_F(CantStartTest, CalculatePointsToMissingVideosUncheckedRowsThenMissingMetrics) {
    set_reference();
    run_button()->click();
    Callout* callout = Callout::current();
    ASSERT_NE(callout, nullptr);
    EXPECT_EQ(callout->title(), "Add a test video first");
    ASSERT_EQ(callout->outlines().size(), 2U);
    EXPECT_TRUE(edges(callout->outlines()[1], add_files_button()));
    callout->close();
    settle();

    add_row(first_path, false);
    add_row(second_path, false);
    videos().set_checked(0, false);
    videos().set_checked(1, false);
    run_button()->click();
    callout = Callout::current();
    ASSERT_NE(callout, nullptr);
    EXPECT_EQ(callout->title(), "No test video is checked");
    EXPECT_EQ(callout->text(), "Check the videos to calculate, in the first column.");
    const std::vector<QWidget*> marks = callout->outlines();
    ASSERT_EQ(marks.size(), 2U);
    // The first column's two cells, inside the table.
    const QRect boxes(table()->mapTo(window_, QPoint(0, 0)), table()->size());
    EXPECT_TRUE(boxes.contains(marks[1]->geometry()));
    EXPECT_LT(marks[1]->width(), boxes.width() / 4);
    EXPECT_GT(marks[1]->height(), marks[1]->width());
    callout->action_button()->click();
    settle();
    EXPECT_TRUE(videos().checked(0));
    EXPECT_TRUE(videos().checked(1));

    choose_metrics(1);
    run_button()->click();
    callout = Callout::current();
    ASSERT_NE(callout, nullptr);
    EXPECT_EQ(callout->title(), "crf22 has no metrics chosen");
    EXPECT_EQ(callout->text(), "Choose its metrics, or uncheck it to calculate the others.");
    const auto row_marks = callout->outlines();
    ASSERT_EQ(row_marks.size(), 2U);
    const QRect second_row = videos().cell_rect(1, col_check);
    const QPoint row_at = table()->mapTo(window_, QPoint(0, second_row.top()));
    EXPECT_EQ(row_marks[1]->geometry().top(), row_at.y());
    EXPECT_EQ(row_marks[1]->width(), table()->width());
    // The fix presses Add/remove metrics, which opens its panel on the press
    // (PopupPanel::open_on_press). (Offscreen, the window taking the focus
    // back from the closed callout then closes the panel too.)
    QSignalSpy pressed(metrics_button(), &QPushButton::pressed);
    callout->action_button()->click();
    EXPECT_EQ(pressed.count(), 0);  // not under the callout
    settle();
    EXPECT_EQ(pressed.count(), 1);
}

TEST_F(CantStartTest, TheFirstVideosAddedSayOnceThatMoreMetricsAreHidden) {
    const std::set<std::string> hidden = hidden_metrics();
    ASSERT_FALSE(hidden.empty());
    const auto restore = qScopeGuard([&] {
        set_hidden_metrics(hidden);
        settings().metrics_hint_shown = true;
    });
    hint_not_shown_yet();
    std::set<std::string> one_shown = hidden;
    one_shown.erase(metrics_hidden_at_first().front());
    set_hidden_metrics(one_shown);
    drop_videos({"a.mkv"});
    EXPECT_EQ(Callout::current(), nullptr);

    set_hidden_metrics(hidden);
    drop_videos({"b.mkv"});
    Callout* callout = Callout::current();
    ASSERT_NE(callout, nullptr);
    EXPECT_EQ(callout->title(), QString("%1 more metrics are available").arg(hidden.size()));
    for (const std::string& key : hidden) {
        const QString name = QString::fromUtf8(metric_definition(key).short_label).section(" YUV", 0, 0);
        EXPECT_TRUE(callout->text().contains(name)) << key;
    }
    EXPECT_EQ(callout->text().section("YUV versions of ", 1).count("PSNR"), 1);  // which has two YUV metrics
    const std::vector<QWidget*> marks = callout->outlines();
    ASSERT_EQ(marks.size(), 1U);
    EXPECT_TRUE(edges(marks[0], metrics_button()));
    const QRect inside(window_->mapToGlobal(QPoint(0, 0)), window_->size());
    EXPECT_LE(callout->geometry().right(), inside.right());
    ASSERT_NE(callout->action_button(), nullptr);
    EXPECT_EQ(callout->action_button()->text(), "Got it");
    callout->action_button()->click();
    settle();
    EXPECT_EQ(Callout::current(), nullptr);
    EXPECT_TRUE(saved_settings().metrics_hint_shown);

    drop_videos({"c.mkv"});
    EXPECT_EQ(Callout::current(), nullptr);
}

// A pending run uses the original reference, leaving an unfinished edit alone.
TEST_F(CantStartTest, CalculateCountsDownReadsAndKeepsThePathBeingTyped) {
    auto answers = pending_reads({first_path, second_path}, true);
    run_button()->click();
    EXPECT_EQ(Callout::current(), nullptr);  // nothing to say "no" to
    EXPECT_FALSE(run_started());
    EXPECT_TRUE(reads_note()->isVisible());
    EXPECT_EQ(reads_note()->text(), "Starts by itself once 2 videos are read");
    EXPECT_FALSE(run_button()->isEnabled());
    EXPECT_TRUE(cancel_button()->isEnabled());

    answers.probed(read(first_path));
    settle();
    EXPECT_EQ(reads_note()->text(), "Starts by itself once 1 video is read");
    EXPECT_FALSE(run_started());
    ASSERT_NO_FATAL_FAILURE(type_reference("Y:/vml"));
    finish_read(answers, read(second_path));
    EXPECT_EQ(reference_edit()->text(), "Y:/vml");
    EXPECT_TRUE(run_started());
    EXPECT_EQ(run_videos(), 2U);
    EXPECT_FALSE(reads_note()->isVisible());
}

TEST_F(CantStartTest, CancelDropsAQueuedRunAndRetrySkipsUnreadableVideos) {
    auto answers = pending_reads({first_path});
    run_button()->click();
    ASSERT_TRUE(reads_note()->isVisible());
    cancel_button()->click();
    EXPECT_FALSE(reads_note()->isVisible());
    EXPECT_TRUE(run_button()->isEnabled());
    EXPECT_FALSE(cancel_button()->isEnabled());
    finish_read(answers, read(first_path));
    EXPECT_FALSE(run_started());

    clear_rows();
    auto retry = pending_reads({first_path, "C:/clips/broken.mkv"});
    QStringList asked;
    dialogs().ask = [&asked](const QString& title, const QString& text) {
        asked << title + ": " + text;
        return true;  // Calculate the rest
    };
    run_button()->click();
    retry.probed(read(first_path));
    finish_read(retry, read("C:/clips/broken.mkv", "Invalid data found when processing input"));
    ASSERT_EQ(asked.size(), 1);
    EXPECT_TRUE(asked.front().contains("broken.mkv")) << asked.front().toStdString();
    EXPECT_TRUE(run_started());
    EXPECT_EQ(run_videos(), 1U);
}

TEST_F(CantStartTest, PauseThroughAccessibilityThenRestorePriorScoresOnFailureAndCancellation) {
    const int row = prepare_run();
    run_button()->click();
    settle();
    ASSERT_TRUE(run_started());
    QAccessibleInterface* pause = QAccessible::queryAccessibleInterface(pause_button());
    ASSERT_NE(pause, nullptr);
    ASSERT_NE(pause->actionInterface(), nullptr);
    for (bool paused : {true, false}) {
        pause->actionInterface()->doAction(QAccessibleActionInterface::toggleAction());
        settle();
        EXPECT_EQ(pause_button()->isChecked(), paused);
        EXPECT_EQ(pause_button()->text(), paused ? "Resume" : "Pause");
    }

    // With the run's scores withdrawn, the previous PSNR result is whole again.
    for (const auto& ends : {&fail_the_first_video, &end_the_run_cancelled}) {
        withdraw_the_runs_score(row);
        ASSERT_NE(data(row).completed_run, nullptr);
        EXPECT_EQ(data(row).completed_run->result.metric_results.keys(), std::vector<std::string>{"psnr"});
        EXPECT_TRUE(data(row).completed_run->partial);
        ends();
        EXPECT_FALSE(data(row).completed_run->partial);
    }
}

TEST_F(CantStartTest, AClickWhileAVideoIsLinedUpWaitsAndScoresItsCommonLength) {
    fake_the_run();
    const int row = shorter();
    refresh_length_note();
    EXPECT_TRUE(media_info(row).endsWith("checking alignment...")) << media_info(row).toStdString();
    EXPECT_TRUE(length_note().startsWith("short.mkv is 1.000 s shorter than the reference (") &&
                length_note().endsWith("): checking how they line up, by their content (0%)."))
        << length_note().toStdString();
    run_button()->click();
    EXPECT_EQ(Callout::current(), nullptr);
    EXPECT_FALSE(run_started());
    EXPECT_EQ(reads_note()->text(), "Starts by itself once 1 video is lined up with the reference");
    const int id = check_id(row);
    report_progress(id, 1.0);
    EXPECT_TRUE(length_note().endsWith("(99%)."));  // 100% is reserved for completion
    finish_check(id, found(Outcome::aligned));
    settle();
    EXPECT_TRUE(run_started());
    EXPECT_EQ(range_of(row), common_length);
    EXPECT_TRUE(media_info(row).endsWith("lined up: common length")) << media_info(row).toStdString();
    EXPECT_TRUE(length_note().startsWith("short.mkv: Lines up with the reference from the start"))
        << length_note().toStdString();
}

TEST_F(CantStartTest, CancelStopsAlignmentAndIgnoresALateResult) {
    fake_the_run();
    const int row = shorter();
    const int id = check_id(row);
    run_button()->click();
    ASSERT_TRUE(reads_note()->isVisible());
    cancel_button()->click();
    EXPECT_FALSE(reads_note()->isVisible());
    finish_check(id, found(Outcome::aligned));
    settle();
    EXPECT_FALSE(run_started());
    EXPECT_TRUE(range_of(row).whole());
    EXPECT_EQ(data(row).alignment.value().state, State::stopped);
    EXPECT_TRUE(media_info(row).endsWith("alignment check stopped")) << media_info(row).toStdString();
}

TEST_F(CantStartTest, ClosingSkipsDeferredChecksAndAManualRangeReleasesPendingRuns) {
    const int deferred = shorter(State::put_off);
    const int id = check_id(deferred);
    run_end_told_while_closing();
    EXPECT_EQ(check_id(deferred), id);
    EXPECT_EQ(data(deferred).alignment.value().state, State::put_off);

    data(deferred).options.set_compared_range({0, 20, RangeUnit::seconds});
    start_checks();
    EXPECT_FALSE(data(deferred).alignment);

    clear_rows();
    fake_the_run();
    const int row = shorter();
    run_button()->click();
    ASSERT_FALSE(run_started());
    data(row).options.set_compared_range(ComparedRange{0, 20, RangeUnit::seconds});
    refresh_length_note();
    settle();
    EXPECT_FALSE(data(row).alignment);
    EXPECT_TRUE(run_started());
}

TEST_F(CantStartTest, UncertainAlignmentOffersCommonLengthOnlyWhereSafeAndRespectsVariantOverrides) {
    enum class Variant { none, shared, manual };
    for (const auto kind : {Variant::none, Variant::shared, Variant::manual}) {
        SCOPED_TRACE(kind == Variant::none ? "none" : kind == Variant::manual ? "manual" : "shared");
        const int row = shorter(State::done, "C:/clips/unsure.mkv", found(Outcome::uncertain, true));
        if (kind != Variant::none) {
            ASSERT_EQ(add_other_direction(row), 1);
            EXPECT_TRUE(media_info(1).endsWith("not lined up"));
            if (kind == Variant::manual) {
                data(1).options.leads.test = 5;
                refresh_length_note();
            }
        }
        run_button()->click();
        Callout* callout = Callout::current();
        ASSERT_NE(callout, nullptr);
        if (kind == Variant::none) {
            EXPECT_EQ(callout->title(), "unsure may not line up with the reference");
        }
        ASSERT_NE(callout->action_button(), nullptr);
        EXPECT_EQ(callout->action_button()->text(), "Score the common length anyway");
        ASSERT_EQ(callout->outlines().size(), 2U);
        callout->action_button()->click();
        settle();
        EXPECT_EQ(range_of(row), common_length);
        if (kind == Variant::none) {
            EXPECT_EQ(length_note(),
                      "unsure.mkv: not sure it lines up with the reference; its common length is scored anyway.");
        } else if (kind == Variant::shared) {
            EXPECT_EQ(range_of(1), common_length);
        } else {
            EXPECT_TRUE(range_of(1).whole());
            EXPECT_EQ(data(1).options.leads.test, 5);
        }
        clear_rows();
    }
    shorter(State::done, "C:/clips/unsure.mkv", found(Outcome::uncertain));
    run_button()->click();
    Callout* callout = Callout::current();
    ASSERT_NE(callout, nullptr);
    EXPECT_EQ(callout->action_button(), nullptr);
    EXPECT_TRUE(callout->text().endsWith("Uncheck it to calculate the others.")) << callout->text().toStdString();
}

// Check both variant creation orders. A new reference clears an automatic lead silently.
TEST_F(CantStartTest, AVariantSharesItsVideosPendingCheckOrCompletedOffset) {
    const int pending = shorter();
    const int other = add_other_direction(pending);
    ASSERT_NE(other, pending);
    EXPECT_TRUE(media_info(other).endsWith("checking alignment..."));
    EXPECT_EQ(check_id(other), check_id(pending));
    finish_check(check_id(pending), found(Outcome::aligned));
    EXPECT_EQ(range_of(pending), common_length);
    EXPECT_EQ(range_of(other), common_length);
    clear_rows();

    const int row = shorter(State::checking, "C:/clips/offset.mkv");
    Alignment offset = found(Outcome::offset);
    offset.common_frames = 254;
    finish_check(check_id(row), offset);
    EXPECT_EQ(data(row).options.leads.source, 0);
    EXPECT_TRUE(length_note_plain());
    EXPECT_TRUE(length_note().contains("Starts 13.6 s later than the reference")) << length_note().toStdString();
    const int variant = add_other_direction(row);
    ASSERT_NE(variant, row);
    for (int each : {row, variant}) {
        EXPECT_EQ(range_of(each), (ComparedRange{0, 254, RangeUnit::frames}));
        EXPECT_EQ(data(each).options.leads.test, 136);
        EXPECT_TRUE(media_info(each).endsWith("lined up: offset")) << media_info(each).toStdString();
    }
    another_reference();
    for (const int each : {row, variant}) {
        EXPECT_TRUE(range_of(each).whole());
        EXPECT_EQ(data(each).options.leads.test, 0);
    }
    EXPECT_EQ(removed_note(), QString()) << "found again against the new reference, so not said";
}

TEST_F(CantStartTest, AlignedRowsDescribeTheRangeOrRelease) {
    struct Case {
        int head;
        bool by_agreement;
        const char* suffix;
    };
    for (const auto& [head, agreement, suffix] : {
             Case{0, false, "lined up: common length"},
             Case{20, false, "lined up: part left out"},
             Case{0, true, "lined up: another release"}}) {
        SCOPED_TRACE(suffix);
        const int row = shorter();
        Alignment alignment = found(Outcome::aligned);
        alignment.head_frames = head;
        if (agreement) {
            ASSERT_FALSE(alignment.checks.empty());
            alignment.checks.front().psnr = 19.4;
            alignment.checks.front().by_agreement = true;
        }
        finish_check(check_id(row), alignment);
        if (!head && !agreement) {
            EXPECT_TRUE(length_note_plain());
            EXPECT_EQ(range_of(row), common_length);
            data(row).options.set_compared_range({0, 39, RangeUnit::seconds});
            refresh_length_note();
        }
        EXPECT_TRUE(media_info(row).endsWith(suffix)) << media_info(row).toStdString();
        clear_rows();
    }
}

TEST_F(CantStartTest, ManualLeadsSurviveLateChecksAndExposeTheLastReferenceFrame) {
    const int pending = shorter(State::checking, "C:/clips/offset.mkv");
    const int id = check_id(pending);
    data(pending).options.leads.test = 5;
    start_checks();
    Alignment offset = found(Outcome::offset);
    offset.common_frames = 254;
    finish_check(id, offset);  // even if the original worker reports back
    EXPECT_EQ(data(pending).options.leads.test, 5);
    EXPECT_TRUE(range_of(pending).whole());
    clear_rows();

    const int row = shorter(State::done, "C:/clips/early.mkv", found(Outcome::aligned));
    data(row).options.leads.source = 10;
    data(row).options.set_compared_range({10, 400, RangeUnit::frames});
    const auto entry = frame_entry(row);
    ASSERT_TRUE(entry.has_value());
    EXPECT_EQ(entry->comparison.leads.source, 10);
    EXPECT_GE(entry->comparison.frame_count, 400)
        << "the reference's frames 390 to 399, scored, cannot be reached in Video Compare";
}

TEST_F(CantStartTest, ImportedLeadStaysUntilTheReferenceChanges) {
    const VideoInfo reference = alignment_video();
    ComparisonResult result;
    result.source = reference.path;
    result.source_info = reference;
    result.distorted = "C:/clips/late.mkv";
    result.distorted_info = reference;
    result.distorted_info.path = result.distorted;
    result.distorted_info.duration = 43.6;
    result.fps = 10;
    result.compared_frame_count = 400;
    result.leads.test = 36;
    result.scale_algorithm = "bicubic";
    result.model = "version=vmaf_v0.6.1";
    FrameMetricResult psnr;
    psnr.key = "psnr";
    for (int frame = 0; frame < 400; ++frame) {
        psnr.frame.push_back(frame);
        psnr.time.push_back(frame / 10.0);
        psnr.values.push_back(40.0F);
    }
    psnr.provenance.parameters["range_frames"] = "[0, 400]";
    result.metric_results.add(std::move(psnr));
    const test::Folder folder;
    const std::filesystem::path file = folder / "import.json";
    save_run(result, file, "late");
    import_run(reference, file);
    settle();
    ASSERT_EQ(row_count(), 1);
    const int row = 0;
    ASSERT_NE(data(row).completed_run, nullptr);
    EXPECT_EQ(data(row).completed_run->result.leads.test, 36) << "the run file's own lead, read back";
    EXPECT_EQ(data(row).options.leads.test, 36) << "the row's options say no lead for scores made with one";
    // Its lead and its range are of its own reference: another one takes both, and says so.
    another_reference();
    EXPECT_EQ(data(row).options.leads.test, 0);
    EXPECT_TRUE(range_of(row).whole());
    EXPECT_EQ(removed_note(), "1 video's range or lead cleared: it was for the previous reference.");
    EXPECT_TRUE(removed_note_tip().endsWith("late.mkv (Range: 0:00:00.000 - 0:00:40.000, Start offset: 0 / 36)"))
        << removed_note_tip().toStdString();
}

TEST_F(CantStartTest, F5RejectsMissingAndUnreadablePathsInsteadOfUsingThePreviousReference) {
    const int row = prepare_run();
    videos().set_checked(row, true);
    QLineEdit* reference = reference_edit();
    ASSERT_NO_FATAL_FAILURE(type_reference("Y:/no such folder/reference.mkv"));
    QTest::keyClick(reference, Qt::Key_F5);
    EXPECT_FALSE(run_started());
    EXPECT_EQ(reference->text(), "C:/clips/reference.mkv");  // the reference's again, as for Enter

    const test::Folder folder;
    const std::filesystem::path text = folder / "notes.txt";
    std::ofstream(text) << "not a video\n";
    // Read by empty tools, which fail at once: a test of milliseconds, with FFmpeg or without.
    const auto restore = qScopeGuard([dir = settings().ffmpeg_dir] { settings().ffmpeg_dir = dir; });
    settings().ffmpeg_dir = platform::path_text(empty_tools("unreadable reference"));
    ASSERT_NO_FATAL_FAILURE(type_reference(QString::fromStdString(platform::path_text(text))));
    QTest::keyClick(reference, Qt::Key_F5);
    ASSERT_FALSE(run_started());
    ASSERT_TRUE(QTest::qWaitFor([] { return !reading_videos(); }));
    settle();
    EXPECT_FALSE(run_started());
    EXPECT_FALSE(reads_note()->isVisible());
    EXPECT_TRUE(run_button()->isEnabled());
    EXPECT_EQ(reference->text(), "C:/clips/reference.mkv");
}

TEST_F(CantStartTest, ASettingsEditKeepsTheOptionsChosenForNewRows) {
    const bool vmaf_on_gpu = settings().default_devices.on_gpu("vmaf");
    set_reference();
    const int row = add_row(first_path);
    select_row(row);
    subsample_box()->setValue(5);
    EXPECT_EQ(data(row).options.n_subsample, 5);
    select_row(-1);
    settings().theme = settings().theme == "dark" ? "light" : "dark";  // a click in the title bar
    settings_edited();
    test::put(settings().default_devices, "vmaf", vmaf_on_gpu ? MetricDevice::cpu : MetricDevice::gpu);  // one that is a default for new rows
    settings_edited();
    const int added = add_row(second_path);
    EXPECT_EQ(data(added).options.n_subsample, 5);
    EXPECT_EQ(default_options().devices.on_gpu("vmaf"), !vmaf_on_gpu);
    test::put(settings().default_devices, "vmaf", vmaf_on_gpu ? MetricDevice::gpu : MetricDevice::cpu);
    settings_edited();
}

// FFmpeg checked off the window's thread, in a window whose FFmpeg folder
// holds empty tools, found unusable as it was made: what the window does
// meanwhile (what the check itself does: ffmpeg_presence_test.cpp).
class FfmpegCheckTest : public CantStartTest {
protected:
    static void SetUpTestSuite() {
        const std::filesystem::path folder = empty_tools("first");
        Settings settings = Settings::load();
        settings.ffmpeg_dir = platform::path_text(folder);
        make_window(settings, QSize(1400, 1000), {});  // its own check of FFmpeg, not tools_found's answer
        EXPECT_TRUE(uses_tools_in(ffmpeg().tools(), folder));
        show_tab(tab_settings);  // the Settings tab built, its FFmpeg folder with it
        settle();
    }
};

TEST_F(FfmpegCheckTest, ReturnInTheFolderChecksItOffTheWindowsThread) {
    const std::filesystem::path second = empty_tools("second");
    QLineEdit* folder = ffmpeg_folder_edit();  // built with the Settings tab (SetUpTestSuite), Return taken unshown
    std::vector<std::string> told;
    platform::watch_blocking_calls(std::this_thread::get_id(),
                                   [&told](std::string_view what) { told.emplace_back(what); });
    folder->setFocus();
    folder->setText(QString::fromStdString(platform::path_text(second)));
    QTest::keyClick(folder, Qt::Key_Return);
    platform::watch_blocking_calls({}, {});
    for (const std::string& what : told) {
        ADD_FAILURE() << "Blocking call on the window's thread: " << what;
    }
    EXPECT_TRUE(QTest::qWaitFor([] { return !ffmpeg().checking(); }));
    EXPECT_TRUE(uses_tools_in(ffmpeg().tools(), second));
}

TEST_F(FfmpegCheckTest, CancelDropsAQueuedRunAndANewRequestWaitsForTheNextCheck) {
    prepare_run();
    ffmpeg().recheck();
    run_button()->click();
    ASSERT_TRUE(waits().waiting_for_ffmpeg_check());
    cancel_button()->click();
    EXPECT_FALSE(waits().waiting_for_ffmpeg_check());
    EXPECT_TRUE(run_button()->isEnabled());
    ASSERT_TRUE(QTest::qWaitFor([] { return !ffmpeg().checking(); }));
    settle();
    EXPECT_FALSE(run_started());

    ffmpeg().recheck();
    run_button()->click();
    EXPECT_FALSE(run_started());
    EXPECT_TRUE(waits().waiting_for_ffmpeg_check());
    EXPECT_FALSE(run_button()->isEnabled());
    EXPECT_TRUE(cancel_button()->isEnabled());
    ASSERT_TRUE(QTest::qWaitFor([] { return run_started(); }));
    EXPECT_FALSE(waits().waiting_for_ffmpeg_check());
}

namespace {

constexpr auto reference_path = "C:/clips/reference.mkv";

RowData longer_video(double fps = 24) {
    RowData row;
    row.path = "C:/clips/longer.mkv";
    row.video_info = alignment_video("C:/clips/longer.mkv", 12, fps);
    return row;
}

void applied(RowData& row, const ComparedRange& common, const char* reference) {
    RowAlignment& check = row.alignment.emplace();
    check.state = State::done;
    check.reference = reference;
    check.applied = common;
    check.applied_leads = Leads{0, 48};
}

TEST(SettleAlignment, PendingChecksFollowRunStateAndManualLeads) {
    std::optional<VideoInfo> reference = alignment_video(reference_path, 10, 24);
    RowData pending = longer_video();
    pending.alignment.emplace();
    pending.alignment->reference = reference->path;
    pending.alignment->crops = pending.options.crop_choice();
    const AlignmentStep during = settle_alignment(pending, reference, {}, true);
    EXPECT_FALSE(during.start || during.apply || during.cleared);
    ASSERT_TRUE(pending.alignment);
    EXPECT_EQ(pending.alignment->state, State::put_off);
    EXPECT_TRUE(settle_alignment(pending, reference, {}, false).start);
    EXPECT_FALSE(pending.alignment);

    // A frame lead typed on the other side replaces the time. A lead from
    // alignment, left when the range was cleared, leaves the check alone.
    reference = alignment_video(reference_path, 600, 24);
    RowData row;
    row.path = "C:/clips/clip.mkv";
    row.video_info = alignment_video("C:/clips/clip.mkv", 60, 24);
    row.options.source_lead_near = 480;
    ASSERT_TRUE(settle_alignment(row, reference, {}, false).start);
    row.alignment.emplace();
    row.alignment->reference = reference->path;
    row.alignment->crops = row.options.crop_choice();
    row.alignment->center = row.options.lead_center(reference->fps);
    RowData both = row;

    VmafOptions panel = row.options;
    panel.leads.test = 5;
    EXPECT_TRUE(apply_field(PanelField::test_lead_frames, panel, row.options, reference->fps));
    const AlignmentStep typed = settle_alignment(row, reference, {}, false);
    EXPECT_FALSE(typed.start);
    EXPECT_FALSE(row.alignment.has_value());
    EXPECT_EQ(row.options.source_lead_near, 0);
    EXPECT_EQ(row.options.leads.test, 5);

    both.options.leads.test = 5;
    EXPECT_FALSE(settle_alignment(both, reference, {}, false).start);
    EXPECT_TRUE(both.alignment.has_value());
}

TEST(SettleAlignment, ChangingReferenceDiscardsOnlySettingsTiedToThePreviousFile) {
    const ComparedRange common{.start = 0, .end = 240, .unit = RangeUnit::frames};
    const ComparedRange typed{.start = 48, .end = 96, .unit = RangeUnit::frames};
    struct Case {
        const char* what;
        ComparedRange range;  // the row's, with a lead of 48 frames
        bool lined_up;        // its check set `common` and the lead
        bool given;           // the app set `common` (lining up, a saved run, a comparison file)
        double lead_as_time;
        bool range_stays;
        bool told;
        bool checked_again;
    };
    const Case cases[] = {
        {"lined up", common, true, true, 0, false, false, true},
        {"lined up, its range narrowed by hand", typed, true, true, 0, true, true, false},
        {"lined up, its range switched to Time", {0, 10, RangeUnit::seconds}, true, true, 0, false, false, true},
        {"lined up around a lead typed as a time", common, true, true, 2.0, false, false, true},
        {"of a saved run or a comparison file", common, false, true, 0, false, true, true},
        {"typed, with its range", typed, false, false, 0, true, true, false},
        {"typed alone", {}, false, false, 0, false, true, true},
    };
    // The new reference has another frame rate: the same time is other frames with it.
    std::optional<VideoInfo> reference = alignment_video("C:/clips/new.mkv", 10, 60);
    for (const Case& each : cases) {
        SCOPED_TRACE(each.what);
        RowData row = longer_video(60);
        row.options.set_compared_range(each.range);
        row.options.leads.test = 48;
        row.options.test_lead_near = each.lead_as_time;
        row.paired_with = {.path = "C:/clips/old.mkv", .fps = 24};
        if (each.given) {
            row.given_range = common;
        }
        if (each.lined_up) {
            applied(row, common, "C:/clips/old.mkv");
        }
        const AlignmentStep step = settle_alignment(row, reference, {}, false);
        EXPECT_TRUE(step.cleared);
        EXPECT_EQ(row.options.leads.test, 0);
        EXPECT_EQ(row.options.test_lead_near, each.lead_as_time);
        EXPECT_EQ(row.options.compared_range(), each.range_stays ? each.range : ComparedRange{});
        EXPECT_EQ(step.lost.has_value(), each.told);
        EXPECT_EQ(step.start, each.checked_again);
    }

    // A comparison file's reference was never read. Clear all units even without an old fps.
    reference = alignment_video("C:/clips/new.mkv", 10, 24);
    for (const RangeUnit unit : {RangeUnit::frames, RangeUnit::seconds, RangeUnit::milliseconds}) {
        SCOPED_TRACE(range_unit_text(unit));
        RowData row;
        row.path = "C:/clips/longer.mkv";
        row.options.set_compared_range({.start = 1, .end = 5, .unit = unit});
        row.given_range = row.options.compared_range();
        row.paired_with = {.path = "C:/clips/old.mkv", .fps = 0.0};
        EXPECT_TRUE(settle_alignment(row, reference, {}, false).lost.has_value());
        EXPECT_TRUE(row.options.compared_range().whole());
    }

    // Same file, different spelling. Keep the answer, range and lead.
    reference = alignment_video("C:/clips/more/../reference.mkv", 10, 24);
    RowData row = longer_video();
    row.options.set_compared_range(common);
    row.options.leads.test = 48;
    row.paired_with = {.path = "C:/clips/reference.mkv", .fps = 24};
    row.given_range = common;
    applied(row, common, reference_path);
    const AlignmentStep step = settle_alignment(row, reference, {}, false);
    EXPECT_FALSE(step.cleared || step.lost || step.start || step.apply);
    EXPECT_EQ(row.options.compared_range(), common);
    EXPECT_EQ(row.options.leads.test, 48);
    ASSERT_TRUE(row.alignment.has_value());
    EXPECT_EQ(row.alignment->reference, reference->path);
}

TEST(SettleAlignment, AVariantSharesOnlyAnAnswerToTheSameQuestion) {
    const std::optional<VideoInfo> reference = alignment_video(reference_path, 10, 24);
    const ComparedRange common{.start = 0, .end = 240, .unit = RangeUnit::frames};
    RowData video = longer_video();
    video.options.set_compared_range(common);
    video.options.leads.test = 48;
    applied(video, common, reference_path);
    video.alignment->crops = video.options.crop_choice();
    video.alignment->found.emplace();
    video.alignment->found->common = common;
    video.alignment->found->leads = Leads{0, 48};
    const auto variant_of = [&](const ComparedRange& range, long long lead) {
        RowData variant;
        variant.path = "C:/clips/longer [downscale-source-to-distorted].mkv";
        variant.media_path = video.path;
        variant.video_info = video.video_info;
        variant.options.set_compared_range(range);
        variant.options.leads.test = lead;
        return variant;
    };

    RowData equal = variant_of(common, 48);
    share_alignment(video, equal, *reference, true);
    ASSERT_TRUE(equal.alignment.has_value());
    EXPECT_EQ(equal.alignment->applied, common);
    const AlignmentStep kept = settle_alignment(equal, reference, {}, false);
    EXPECT_FALSE(kept.start || kept.apply || kept.cleared);

    RowData whole = variant_of({}, 0);
    share_alignment(video, whole, *reference, true);
    EXPECT_TRUE(settle_alignment(whole, reference, {}, false).apply) << "given the common length next";

    RowData own = variant_of({24, 48, RangeUnit::frames}, 48);
    share_alignment(video, own, *reference, true);
    EXPECT_FALSE(own.alignment.has_value());
    EXPECT_FALSE(settle_alignment(own, reference, {}, false).start);

    RowData other_crops = variant_of({}, 0);
    other_crops.options.crop_mode = CropMode::none;
    ASSERT_NE(video.options.crop_mode, CropMode::none);
    share_alignment(video, other_crops, *reference, true);
    EXPECT_FALSE(other_crops.alignment.has_value());
    EXPECT_TRUE(settle_alignment(other_crops, reference, {}, false).start) << "checked as it is cut";

    // A variant with a lead alone or a different whole-read policy is independent.
    RowData manual = variant_of({}, 5);
    EXPECT_FALSE(share_alignment(video, manual, *reference, true));
    EXPECT_FALSE(manual.alignment);
    RowData partial = variant_of({}, 0);
    EXPECT_FALSE(share_alignment(video, partial, *reference, false));
    EXPECT_FALSE(partial.alignment);
}

TEST(ListedOrder, TheListsOrderThenTheRest) {
    ComparisonList list;
    for (const char* path : {"c", "a", "c", "gone"}) {
        ComparisonEntry entry;
        entry.path = path;
        list.entries.push_back(entry);
    }
    const std::vector<std::string> rows{"a", "b", "c", "d"};
    const auto row_of = [&rows](const std::filesystem::path& path) -> std::optional<int> {
        const auto found = std::ranges::find(rows, path.string());
        return found == rows.end() ? std::nullopt : std::optional<int>(static_cast<int>(found - rows.begin()));
    };
    EXPECT_EQ(listed_order(list, row_of, 4), (std::vector<int>{2, 0, 1, 3}));
}

}  // namespace
}  // namespace vml::app
