// "Can't start yet" (issue #239): a click that can't do what it asks is
// answered where it was made, by a callout over the control clicked with the
// fix, the control that needs attention edged in the accent; one that only
// came too early, while the videos are read, is kept, and the run starts by
// itself once they are. No dialog: the harness (main.cpp) fails a test in
// which one opens.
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
#include <string>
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

// The callout alone: over its anchor with its two lines and its button
// focused; its button closes it and then does its fix; Esc and a press
// elsewhere close it; the anchor and the controls named are edged while it
// is open, and only then.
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

    // A new one closes the last.
    Callout* first = Callout::open(anchor, "First", "Text.");
    QPointer<Callout> held(first);
    // A file name of 120 characters with no space in the title: wrapped
    // inside it, not widening it.
    const int width = first->width();
    Callout* second = Callout::open(anchor, QString(120, QLatin1Char('x')) + " has no metrics chosen", "Text.");
    settle();
    EXPECT_EQ(held, nullptr);
    EXPECT_EQ(Callout::current(), second);
    EXPECT_EQ(second->width(), width);
    EXPECT_EQ(second->title(), QString(120, QLatin1Char('x')) + " has no metrics chosen");  // as said, unbroken
    second->close();
    settle();
}

// The window, with no file read: its reference and rows set as reading them
// would set them.
class CantStartTest : public WindowTest {
protected:
    static void SetUpTestSuite() { make_window(Settings::load(), QSize(1400, 1000)); }
    void SetUp() override {
        ASSERT_TRUE(activate(window_));
        window_->tabs_->setCurrentIndex(tab_videos);
        dialogs_ = window_->dialogs_;
        use_cache_ = window_->settings_.use_cache;
        align_by_content_ = window_->settings_.align_by_content;
        theme_ = window_->settings_.theme;
        default_options_ = window_->default_options_;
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
        window_->read_batches_.batches_.clear();
        window_->remove_all_rows();
        window_->rows_.clear_reference();
        // What else the window keeps for the next test: a path typed, which its click would read, and a lookup of
        // saved scores still under way, which its run would wait for.
        window_->source_edit_->clear();
        (void)window_->interrupt_lookups();
        window_->dialogs_ = dialogs_;
        window_->settings_.use_cache = use_cache_;
        window_->settings_.align_by_content = align_by_content_;
        window_->settings_.theme = theme_;
        window_->default_options_ = default_options_;
        window_->fake_run_ = FakeRun::none;
    }

    static void set_reference(int width, int height) {
        VideoInfo info;
        info.path = "C:/clips/reference.mkv";
        info.width = width;
        info.height = height;
        info.fps = 30;
        info.codec_name = "h264";
        window_->rows_.set_reference(info);
    }
    // A test video's row, as it is once read.
    static int add_row(const char* path) {
        const int row = window_->add_table_row(window_->default_row(path));
        VideoInfo info = *window_->rows_.reference();
        info.path = path;
        window_->set_row_info(row, info);
        return row;
    }
    static void check(int row, bool checked) {
        window_->videos_->set_checked(row, checked);
    }
    static bool checked(int row) {
        return window_->videos_->checked(row);
    }
    // Every metric of the row unticked.
    static void untick_all(int row) {
        RowData& data = *window_->rows_[static_cast<std::size_t>(row)];
        for (const MetricDefinition& metric : metrics()) {
            if (metric.ffmpeg_binding) {
                data.options.set_metric_enabled(metric.key, false);
            }
        }
        data.extra_metric_keys.clear();
    }
    // Where row `row`'s tick box is, in the table's viewport.
    static QRect cell(int row) {
        return window_->videos_->cell_rect(row, col_check);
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
    static QWidget* reference_box() { return window_->source_edit_; }
    static QWidget* table() { return window_->videos_->table().viewport(); }
    static QComboBox* scale_combo() { return window_->options_panel_->scale_direction_combo; }
    static void test_both() { window_->add_companions({}); }
    static Dialogs& dialogs() { return window_->dialogs_; }
    static void show_tab(int tab) { window_->tabs_->setCurrentIndex(tab); }
    static QPushButton* cancel_button() { return window_->cancel_button_; }
    static WaitingNote* reads_note() { return window_->reads_note_; }
    static QPushButton* pause_button() { return window_->pause_button_; }

    // A test video's row as it is added, before it is read (`answers` reads
    // it: start_fake_read), asking for PSNR
    // alone (no GPU check to wait for).
    static int add_unread_row(const char* path, int batch) {
        if (batch >= 0) window_->read_batches_.batches_.at(batch).unread.insert(QString::fromUtf8(path));
        const int row = window_->add_table_row(window_->default_row(path));
        window_->set_row_status(row, RowState::reading);
        RowData& data = *window_->rows_[static_cast<std::size_t>(row)];
        for (const MetricDefinition& metric : metrics()) {
            if (metric.ffmpeg_binding) {
                data.options.set_metric_enabled(metric.key, metric.key == "psnr");
            }
        }
        data.extra_metric_keys.clear();
        test::put(data.options.devices, "vmaf", MetricDevice::cpu);
        test::put(data.options.devices, "psnr", MetricDevice::cpu);
        data.options.gpu_decode = false;  // no asking FFmpeg which GPU decoders it has
        return row;
    }
    // A read of videos under way, as start_read lists one: its answers are
    // the test's to give, through what the window makes of them.
    static ReadAnswers start_fake_read(int& batch) {
        ReadAnswers callbacks;
        batch = window_->read_batches_.start({},
            {.probed = [](Probed&& probed) { window_->on_probed(std::move(probed)); },
             .lane_probed = [] { window_->on_lane_probed(); }},
            window_->read_progress(), [&](ReadAnswers answers) {
                callbacks = std::move(answers);
                return test_session().videos().read({}, ReadRules{});
            });
        return callbacks;
    }
    // The reference read again: every unscored row's state is reset, the
    // rows still being read included.
    static void reference_read_again() { window_->check_rows_against_new_source(window_->rows_.reference()->path); }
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
    // Whether a run has started, and with how many videos.
    // The next run faked (nothing scored), with no saved scores looked up
    // before it (each video read is looked up again: a wait of its own).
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
        window_->rows_[static_cast<std::size_t>(row)]->completed_run = shown;
        window_->on_run_event(run_events::ScoresWithdrawn{0, {"ssimulacra2"}});
    }
    static void fail_the_first_video() { window_->on_job_failed(0, "the redo failed", {}); }
    static void end_the_run_cancelled() {
        window_->on_cancel_clicked();
        EXPECT_TRUE(QTest::qWaitFor([] { return window_->run_ == nullptr; }));
    }
    static std::size_t run_videos() { return window_->run_book_.jobs().size(); }
    static int shown_tab() { return window_->tabs_->currentIndex(); }

    // Lining up by content (main_window_alignment.cpp): a reference of 40 s at 10 fps, and a
    // test video's row of `seconds`, read, asking for PSNR alone; its alignment as `state`,
    // with `found` (none: the check under way), as a check of this reference leaves it. No
    // check of the window's own is started: the row has one.
    static int add_shorter_row(const char* path, double seconds, RowAlignment::State state,
                               std::optional<Alignment> found = std::nullopt) {
        VideoInfo reference;
        reference.path = "C:/clips/reference.mkv";
        reference.width = 640;
        reference.height = 360;
        reference.fps = reference.nominal_fps = reference.average_fps = 10;
        reference.duration = 40;
        reference.codec_name = "h264";
        reference.format_name = "matroska,webm";
        window_->rows_.set_reference(reference);
        window_->settings_.align_by_content = true;
        const int row = add_unread_row(path, -1);
        RowData& data = *window_->rows_[static_cast<std::size_t>(row)];
        RowAlignment alignment;
        alignment.state = state;
        alignment.reference = reference.path;
        alignment.id = ++window_->next_alignment_id_;
        if (found) {
            alignment.found = pair_of(*found);
        }
        data.alignment = alignment;  // before it is read: no check is started for it
        VideoInfo info = reference;
        info.path = path;
        info.duration = seconds;
        window_->set_row_info(row, info);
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
    static void end_alignment(int row, const Alignment& alignment) {
        const std::shared_ptr<RowData>& data = window_->rows_[static_cast<std::size_t>(row)];
        window_->on_alignment_ended(data->alignment->id, pair_of(alignment), {}, false);
    }
    static ComparedRange range_of(int row) {
        return window_->rows_[static_cast<std::size_t>(row)]->options.compared_range();
    }
    static const VmafOptions& options_of(int row) { return window_->rows_[static_cast<std::size_t>(row)]->options; }
    static QString media_info(int row) { return *window_->videos_->text(row, col_info); }
    static QString length_note() { return window_->length_note_; }
    static bool length_note_plain() { return window_->length_note_plain_; }
    static void set_range(int row, const ComparedRange& range) {
        window_->rows_[static_cast<std::size_t>(row)]->options.set_compared_range(range);
    }
    static void refresh_length_note() { window_->refresh_length_note(); }
    // "Test both" for `row`, made another size than the reference: the row added.
    static int add_other_direction(int row) {
        VideoInfo& info = *window_->rows_[static_cast<std::size_t>(row)]->video_info;
        info.width = 320;
        info.height = 180;
        window_->add_companions({row});
        return static_cast<int>(window_->rows_.size()) - 1;
    }
    // What the footer says a new reference took away.
    static QString removed_note() { return window_->removed_note_; }
    static QString removed_note_tip() { return window_->removed_note_tip_; }
    // A test video of the reference's length, read, asking for PSNR alone.
    static int add_psnr_row(const char* path) {
        const int row = add_unread_row(path, -1);
        VideoInfo info = *window_->rows_.reference();
        info.path = path;
        window_->set_row_info(row, info);
        window_->set_row_status(row, RowState::not_calculated);
        return row;
    }
    static void remove_all_rows() { window_->remove_all_rows(); }
    // Another reference, as one read: the rows' checks of the last are dropped.
    static void another_reference() {
        VideoInfo other = *window_->rows_.reference();
        other.path = "C:/clips/other_reference.mkv";
        window_->settings_.align_by_content = false;  // no check of the window's own (no FFmpeg here)
        window_->rows_.set_reference(other);
        window_->check_rows_against_new_source(other.path);
    }
    // Review (step 2): what Video Compare is given for a row, and a run file imported.
    static std::optional<FrameComparisonEntry> review_frame_entry(int row) {
        return frame_comparison_entry(*window_->rows_[static_cast<std::size_t>(row)], window_->rows_.reference());
    }
    static VmafOptions& review_options(int row) { return window_->rows_[static_cast<std::size_t>(row)]->options; }
    static void review_start_alignment_checks() { window_->start_alignment_checks(); }
    static bool review_has_alignment(int row) {
        return window_->rows_[static_cast<std::size_t>(row)]->alignment.has_value();
    }
    static void review_set_reference(const VideoInfo& reference) { window_->rows_.set_reference(reference); }
    static void review_import(const std::filesystem::path& path) { window_->load_saved_run(path); }
    static int review_row_count() { return static_cast<int>(window_->rows_.size()); }
    static std::shared_ptr<CompletedRun> review_run(int row) {
        return window_->rows_[static_cast<std::size_t>(row)]->completed_run;
    }
    static RowAlignment::State alignment_state(int row) {
        return window_->rows_[static_cast<std::size_t>(row)]->alignment->state;
    }
    static RowAlignment& alignment_of(int row) { return *window_->rows_[static_cast<std::size_t>(row)]->alignment; }
    // The run's end told while the window closes (~MainWindow's set_run_ui_active(false)), checks
    // looked at again as it does.
    static void run_end_told_while_closing() {
        window_->closing_ = true;
        window_->start_alignment_checks();
        window_->closing_ = false;
    }

    // F5 and what is still being typed (on_run_clicked).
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
    // FFmpeg's checks (ffmpeg_presence.h), the run's wait for them
    // (run_waits.h), and Settings' FFmpeg folder.
    static FfmpegPresence& ffmpeg() { return *window_->ffmpeg_; }
    static RunWaits& waits() { return *window_->waits_; }
    static QLineEdit* ffmpeg_folder_edit() { return window_->settings_panel_->ffmpeg_edit; }

    Dialogs dialogs_;  // the window's own, given back after each test
    bool use_cache_ = true;  // and Settings' saved scores
    bool align_by_content_ = true;  // and lining up by content
    std::string theme_;
    VmafOptions default_options_;  // what new rows start with
};

// No reference: Calculate metrics, Add resolution test and Test both each
// say so over themselves, with Browse..., the Reference box edged.
TEST_F(CantStartTest, NoReferenceIsSaidWhereItWasClickedWithBrowse) {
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
        EXPECT_TRUE(edges(marks[1], reference_box()));
        callout->action_button()->click();
        settle();
    }
    EXPECT_EQ(browsed, 3);  // the reference's file dialog, each time
}

// No row checked: Check all ticks them, the tick boxes edged. No row at all:
// Add files, edged.
TEST_F(CantStartTest, NoVideoCheckedOffersCheckAll) {
    set_reference(640, 360);
    run_button()->click();
    Callout* callout = Callout::current();
    ASSERT_NE(callout, nullptr);
    EXPECT_EQ(callout->title(), "Add a test video first");
    ASSERT_EQ(callout->outlines().size(), 2U);
    EXPECT_TRUE(edges(callout->outlines()[1], add_files_button()));
    callout->close();
    settle();

    add_row("C:/clips/crf20.mkv");
    add_row("C:/clips/crf22.mkv");
    check(0, false);
    check(1, false);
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
    EXPECT_TRUE(checked(0));
    EXPECT_TRUE(checked(1));
}

// A checked video with no metric to calculate: named, with Add/remove
// metrics, its row edged.
TEST_F(CantStartTest, AVideoWithoutMetricsIsNamedWithAddRemoveMetrics) {
    set_reference(640, 360);
    add_row("C:/clips/crf20.mkv");
    add_row("C:/clips/crf22.mkv");
    untick_all(1);
    run_button()->click();
    Callout* callout = Callout::current();
    ASSERT_NE(callout, nullptr);
    EXPECT_EQ(callout->title(), "crf22 has no metrics chosen");
    EXPECT_EQ(callout->text(), "Choose its metrics, or uncheck it to calculate the others.");
    const std::vector<QWidget*> marks = callout->outlines();
    ASSERT_EQ(marks.size(), 2U);
    const QRect second_row = cell(1);
    const QPoint row_at = table()->mapTo(window_, QPoint(0, second_row.top()));
    EXPECT_EQ(marks[1]->geometry().top(), row_at.y());
    EXPECT_EQ(marks[1]->width(), table()->width());
    // The fix presses Add/remove metrics, which opens its panel on the press
    // (PopupPanel::open_on_press). (Offscreen, the window taking the focus
    // back from the closed callout then closes the panel too.)
    QSignalSpy pressed(metrics_button(), &QPushButton::pressed);
    callout->action_button()->click();
    EXPECT_EQ(pressed.count(), 0);  // not under the callout
    settle();
    EXPECT_EQ(pressed.count(), 1);
}

// The first test videos added by a user with the metrics hidden at first
// still hidden: one hint at Add/remove metrics, with their number and names,
// and never again. None where the user has shown one of them.
TEST_F(CantStartTest, TheFirstVideosAddedSayOnceThatMoreMetricsAreHidden) {
    const std::set<std::string> hidden = hidden_metrics();
    ASSERT_FALSE(hidden.empty());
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

// A reference no smaller size can be made of: said over Add resolution
// test, with nothing to offer.
TEST_F(CantStartTest, NoSmallerSizeIsSaidOverAddResolutionTest) {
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

// Calculate metrics' key from another tab: the answer is said on the Videos
// tab, where the button and the Reference box are.
TEST_F(CantStartTest, FromAnotherTabTheVideosTabIsShown) {
    show_tab(tab_graph);
    run_button()->click();  // as the shortcut does
    ASSERT_NE(Callout::current(), nullptr);
    EXPECT_EQ(shown_tab(), tab_videos);
    EXPECT_TRUE(run_button()->isVisible());
}

// Calculate metrics while a checked video is still read: the click is kept,
// said beside the buttons with the count, Calculate grayed and Cancel not; it
// counts down as videos are read, and the run starts by itself once the last
// is.
TEST_F(CantStartTest, AClickWhileVideosAreReadStartsTheRunOnceTheyAre) {
    fake_the_run();  // first: the reference read again would look up saved scores
    set_reference(640, 360);
    int batch = 0;
    ReadAnswers answers = start_fake_read(batch);
    add_unread_row("C:/clips/crf20.mkv", batch);
    add_unread_row("C:/clips/crf22.mkv", batch);
    reference_read_again();  // as a reference read after the videos were added does
    run_button()->click();
    EXPECT_EQ(Callout::current(), nullptr);  // nothing to say "no" to
    EXPECT_FALSE(run_started());
    EXPECT_TRUE(reads_note()->isVisible());
    EXPECT_EQ(reads_note()->text(), "Starts by itself once 2 videos are read");
    EXPECT_FALSE(run_button()->isEnabled());
    EXPECT_TRUE(cancel_button()->isEnabled());

    answers.probed(read("C:/clips/crf20.mkv"));
    settle();
    EXPECT_EQ(reads_note()->text(), "Starts by itself once 1 video is read");
    EXPECT_FALSE(run_started());

    answers.probed(read("C:/clips/crf22.mkv"));
    answers.lane_probed();
    settle();
    EXPECT_TRUE(run_started());
    EXPECT_EQ(run_videos(), 2U);
    EXPECT_FALSE(reads_note()->isVisible());
}

// Scores of the run under way are withdrawn and none come in their place, as it is cancelled or fails: the score the
// row had before is its whole result again, which the exports take.
TEST_F(CantStartTest, AScoreFromBeforeIsWholeAgainAfterTheRunsWereWithdrawn) {
    set_reference(640, 360);
    const int row = add_psnr_row("C:/clips/crf20.mkv");
    fake_the_run();
    run_button()->click();
    settle();
    ASSERT_TRUE(run_started());
    for (const auto& ends : {&fail_the_first_video, &end_the_run_cancelled}) {
        withdraw_the_runs_score(row);
        ASSERT_NE(review_run(row), nullptr);
        EXPECT_EQ(review_run(row)->result.metric_results.keys(), std::vector<std::string>{"psnr"});
        EXPECT_TRUE(review_run(row)->partial);
        ends();
        EXPECT_FALSE(review_run(row)->partial);
    }
}

// Cancel while it waits: the run asked for is dropped, and the videos read
// afterwards start nothing.
TEST_F(CantStartTest, CancelDropsTheRunThatWaitsForTheVideos) {
    set_reference(640, 360);
    int batch = 0;
    ReadAnswers answers = start_fake_read(batch);
    add_unread_row("C:/clips/crf20.mkv", batch);
    fake_the_run();
    run_button()->click();
    ASSERT_TRUE(reads_note()->isVisible());
    cancel_button()->click();
    EXPECT_FALSE(reads_note()->isVisible());
    EXPECT_TRUE(run_button()->isEnabled());
    EXPECT_FALSE(cancel_button()->isEnabled());

    answers.probed(read("C:/clips/crf20.mkv"));
    answers.lane_probed();
    settle();
    EXPECT_FALSE(run_started());
}

// A video that can't be read: once the reads are done, the run starts with
// the others, the unreadable one left out as plan_jobs leaves one out (asked
// about, as it is when the click comes after the reads).
TEST_F(CantStartTest, AVideoThatCannotBeReadIsLeftOutOfTheRunThatWaited) {
    set_reference(640, 360);
    int batch = 0;
    ReadAnswers answers = start_fake_read(batch);
    add_unread_row("C:/clips/crf20.mkv", batch);
    add_unread_row("C:/clips/broken.mkv", batch);
    QStringList asked;
    dialogs().ask = [&asked](const QString& title, const QString& text) {
        asked << title + ": " + text;
        return true;  // Calculate the rest
    };
    fake_the_run();
    run_button()->click();
    answers.probed(read("C:/clips/crf20.mkv"));
    answers.probed(read("C:/clips/broken.mkv", "Invalid data found when processing input"));
    answers.lane_probed();
    settle();
    ASSERT_EQ(asked.size(), 1);
    EXPECT_TRUE(asked.front().contains("broken.mkv")) << asked.front().toStdString();
    EXPECT_TRUE(run_started());
    EXPECT_EQ(run_videos(), 1U);
}

// A video whose length alone differs, lined up by content (KI-28): the row
// and the note say a check is under way; a click on Calculate metrics waits
// for it as for a read, and once it lines up from the start, its common
// length is the row's range and the run starts with it.
TEST_F(CantStartTest, AClickWhileAVideoIsLinedUpWaitsAndScoresItsCommonLength) {
    fake_the_run();
    const int row = add_shorter_row("C:/clips/short.mkv", 39, RowAlignment::State::checking);
    refresh_length_note();
    EXPECT_TRUE(media_info(row).endsWith("checking alignment...")) << media_info(row).toStdString();
    EXPECT_TRUE(length_note().startsWith("short.mkv is 1.000 s shorter than the reference (") &&
                length_note().endsWith("): checking how they line up, by their content (0%)."))
        << length_note().toStdString();
    run_button()->click();
    EXPECT_EQ(Callout::current(), nullptr);
    EXPECT_FALSE(run_started());
    EXPECT_EQ(reads_note()->text(), "Starts by itself once 1 video is lined up with the reference");
    end_alignment(row, found(Alignment::Outcome::aligned));
    settle();
    EXPECT_TRUE(run_started());
    EXPECT_EQ(range_of(row), (ComparedRange{0, 390, RangeUnit::frames}));
    EXPECT_TRUE(media_info(row).endsWith("lined up: common length")) << media_info(row).toStdString();
    EXPECT_TRUE(length_note().startsWith("short.mkv: Lines up with the reference from the start"))
        << length_note().toStdString();
}

// Cancel while the run waits for a check stops it too; the next click
// checks it again.
TEST_F(CantStartTest, CancelStopsTheAlignmentCheckTheRunWaitsFor) {
    fake_the_run();
    const int row = add_shorter_row("C:/clips/short.mkv", 39, RowAlignment::State::checking);
    run_button()->click();
    ASSERT_TRUE(reads_note()->isVisible());
    cancel_button()->click();
    EXPECT_FALSE(reads_note()->isVisible());
    EXPECT_EQ(alignment_state(row), RowAlignment::State::stopped);
    EXPECT_TRUE(media_info(row).endsWith("alignment check stopped")) << media_info(row).toStdString();
}

// A check the run waits for, no longer asked (a range set by hand while it
// waits): it is dropped, and the run starts, not waiting for an end it will
// never be told.
TEST_F(CantStartTest, ARunWaitingForACheckNoLongerAskedStarts) {
    fake_the_run();
    const int row = add_shorter_row("C:/clips/short.mkv", 39, RowAlignment::State::checking);
    run_button()->click();
    ASSERT_FALSE(run_started());
    set_range(row, ComparedRange{0, 20, RangeUnit::seconds});
    refresh_length_note();
    settle();
    EXPECT_FALSE(review_has_alignment(row));
    EXPECT_TRUE(run_started());
}

// A check put off for a run, no longer asked at the run's end, is dropped:
// else its row says "checking alignment..." for good.
TEST_F(CantStartTest, ACheckPutOffForARunNoLongerAskedIsDropped) {
    const int row = add_shorter_row("C:/clips/short.mkv", 39, RowAlignment::State::put_off);
    set_range(row, ComparedRange{0, 20, RangeUnit::seconds});
    review_start_alignment_checks();
    EXPECT_FALSE(review_has_alignment(row));
}

// A check put off for a run doesn't start again as the window closes: the
// run's end, told from ~MainWindow, would start it on alignment_pool_ with
// nothing to cancel it, and keep the app running, hidden, until FFmpeg ends
// (#363's review).
TEST_F(CantStartTest, ACheckPutOffForARunDoesNotStartAgainAsTheWindowCloses) {
    const int row = add_shorter_row("C:/clips/short.mkv", 39, RowAlignment::State::put_off);
    const int id = alignment_of(row).id;
    run_end_told_while_closing();
    EXPECT_EQ(alignment_of(row).id, id);
    EXPECT_EQ(alignment_state(row), RowAlignment::State::put_off);
}

// Not sure it lines up: Calculate metrics asks over itself, its row edged,
// with "Score the common length anyway" only where what matched matched from
// the start; else uncheck it.
TEST_F(CantStartTest, AnUncertainAlignmentIsAskedAboutOverCalculate) {
    const int row = add_shorter_row("C:/clips/unsure.mkv", 39, RowAlignment::State::done,
                                    found(Alignment::Outcome::uncertain, true));
    run_button()->click();
    Callout* callout = Callout::current();
    ASSERT_NE(callout, nullptr);
    EXPECT_EQ(callout->title(), "unsure may not line up with the reference");
    ASSERT_NE(callout->action_button(), nullptr);
    EXPECT_EQ(callout->action_button()->text(), "Score the common length anyway");
    ASSERT_EQ(callout->outlines().size(), 2U);
    callout->action_button()->click();
    settle();
    EXPECT_EQ(range_of(row), (ComparedRange{0, 390, RangeUnit::frames}));
    EXPECT_EQ(length_note(),
              "unsure.mkv: not sure it lines up with the reference; its common length is scored anyway.");

    // Answered for the video's variants too: they are the same pair.
    remove_all_rows();
    const int video = add_shorter_row("C:/clips/unsure.mkv", 39, RowAlignment::State::done,
                                      found(Alignment::Outcome::uncertain, true));
    const int variant = add_other_direction(video);
    EXPECT_TRUE(media_info(variant).endsWith("not lined up")) << media_info(variant).toStdString();
    run_button()->click();
    ASSERT_NE(Callout::current(), nullptr);
    ASSERT_NE(Callout::current()->action_button(), nullptr);
    Callout::current()->action_button()->click();
    settle();
    EXPECT_EQ(range_of(video), (ComparedRange{0, 390, RangeUnit::frames}));
    EXPECT_EQ(range_of(variant), (ComparedRange{0, 390, RangeUnit::frames}));

    // Not for one given a lead of its own: that says how it lines up.
    remove_all_rows();
    add_other_direction(add_shorter_row("C:/clips/unsure.mkv", 39, RowAlignment::State::done,
                                        found(Alignment::Outcome::uncertain, true)));
    review_options(1).leads.test = 5;
    refresh_length_note();  // as the edit does
    run_button()->click();
    ASSERT_NE(Callout::current(), nullptr);
    Callout::current()->action_button()->click();
    settle();
    EXPECT_EQ(range_of(0), (ComparedRange{0, 390, RangeUnit::frames}));
    EXPECT_TRUE(range_of(1).whole());
    EXPECT_EQ(options_of(1).leads.test, 5);

    remove_all_rows();
    add_shorter_row("C:/clips/unsure.mkv", 39, RowAlignment::State::done, found(Alignment::Outcome::uncertain));
    run_button()->click();
    callout = Callout::current();
    ASSERT_NE(callout, nullptr);
    EXPECT_EQ(callout->action_button(), nullptr);
    EXPECT_TRUE(callout->text().endsWith("Uncheck it to calculate the others.")) << callout->text().toStdString();
}

// An offset found at both ends and confirmed is scored with the lead it
// gives (step 2): the test's first 136 frames passed over, the 254 frames
// both have after it as the row's range; another reference takes both back.
TEST_F(CantStartTest, AnOffsetIsScoredWithItsLeadAndSaidSo) {
    const int row = add_shorter_row("C:/clips/offset.mkv", 39, RowAlignment::State::checking);
    Alignment offset = found(Alignment::Outcome::offset);
    offset.common_frames = 254;
    end_alignment(row, offset);
    EXPECT_EQ(range_of(row), (ComparedRange{0, 254, RangeUnit::frames}));
    const VmafOptions& options = options_of(row);
    EXPECT_EQ(options.leads.source, 0);
    EXPECT_EQ(options.leads.test, 136);
    EXPECT_TRUE(media_info(row).endsWith("lined up: offset")) << media_info(row).toStdString();
    EXPECT_TRUE(length_note_plain());
    EXPECT_TRUE(length_note().contains("Starts 13.6 s later than the reference")) << length_note().toStdString();
    // A variant of the video is the same pair: its answer, kept with the range and the lead.
    const int variant = add_other_direction(row);
    ASSERT_NE(variant, row);
    EXPECT_EQ(range_of(variant), (ComparedRange{0, 254, RangeUnit::frames}));
    EXPECT_EQ(options_of(variant).leads.test, 136);
    EXPECT_TRUE(media_info(variant).endsWith("lined up: offset")) << media_info(variant).toStdString();
    another_reference();
    for (const int each : {row, variant}) {
        EXPECT_TRUE(range_of(each).whole());
        EXPECT_EQ(options_of(each).leads.test, 0);
    }
    EXPECT_EQ(removed_note(), QString()) << "found again against the new reference, so not said";
}

// "Test both" while the video is still checked: the row it adds is the same
// pair, so it waits for the same check and is given its common length.
TEST_F(CantStartTest, AVariantIsLinedUpByItsVideosCheck) {
    const int row = add_shorter_row("C:/clips/short.mkv", 39, RowAlignment::State::checking);
    const int variant = add_other_direction(row);
    ASSERT_NE(variant, row);
    EXPECT_TRUE(media_info(variant).endsWith("checking alignment...")) << media_info(variant).toStdString();
    EXPECT_EQ(alignment_of(variant).id, alignment_of(row).id) << "one check";
    end_alignment(row, found(Alignment::Outcome::aligned));
    EXPECT_EQ(range_of(row), (ComparedRange{0, 390, RangeUnit::frames}));
    EXPECT_EQ(range_of(variant), (ComparedRange{0, 390, RangeUnit::frames}));
}

// Found by an independent review (2026-12-01): a pair that lined up is said
// plainly, not as a warning; its range switched to Time is still the range
// its check set, so the cell keeps saying so (that a new reference takes it
// back is SettleAlignment's table's).
TEST_F(CantStartTest, ALinedUpPairIsSaidPlainlyAndKeepsItsMarkInTime) {
    const int row = add_shorter_row("C:/clips/short.mkv", 39, RowAlignment::State::checking);
    end_alignment(row, found(Alignment::Outcome::aligned));
    EXPECT_TRUE(length_note_plain());
    set_range(row, ComparedRange{0, 39, RangeUnit::seconds});  // the same 390 frames, in seconds
    refresh_length_note();
    EXPECT_TRUE(media_info(row).endsWith("lined up: common length")) << media_info(row).toStdString();
}

// Step 3: a pair lined up with its opening left out (another logo) says so in
// its row, not "common length": its range is not the frames both have.
TEST_F(CantStartTest, ALinedUpPairWithItsOpeningLeftOutSaysSoInItsRow) {
    const int row = add_shorter_row("C:/clips/short.mkv", 39, RowAlignment::State::checking);
    Alignment alignment = found(Alignment::Outcome::aligned);
    alignment.head_frames = 20;
    end_alignment(row, alignment);
    EXPECT_TRUE(media_info(row).endsWith("lined up: part left out")) << media_info(row).toStdString();
}

// Step 3: confirmed by the windows agreeing, below an encode's PSNR, the pair
// compares two releases' masters, and its row says so.
TEST_F(CantStartTest, ALinedUpPairOfAnotherReleaseSaysSoInItsRow) {
    const int row = add_shorter_row("C:/clips/short.mkv", 39, RowAlignment::State::checking);
    Alignment alignment = found(Alignment::Outcome::aligned);
    ASSERT_FALSE(alignment.checks.empty());
    alignment.checks.front().psnr = 19.4;
    alignment.checks.front().by_agreement = true;
    end_alignment(row, alignment);
    EXPECT_TRUE(media_info(row).endsWith("lined up: another release")) << media_info(row).toStdString();
}


// ---------------------------------------------------------------------------
// Found by an independent review of step 2 (2026-12-01).

// UI choice 5 of the PR: "A lead set by hand stops the check for that row (the
// user's lead is kept)". Set while the row's check is still under way, the
// check's own range and lead replace it when it ends.
TEST_F(CantStartTest, Review2ALeadSetByHandWhileItsCheckRunsIsKept) {
    const int row = add_shorter_row("C:/clips/offset.mkv", 39, RowAlignment::State::checking);
    review_options(row).leads.test = 5;  // by hand (Options > Lead), the check not yet done
    review_start_alignment_checks();           // as the refresh after an edit makes
    Alignment offset = found(Alignment::Outcome::offset);
    offset.common_frames = 254;
    if (review_has_alignment(row)) {
        end_alignment(row, offset);
    }
    EXPECT_EQ(options_of(row).leads.test, 5) << "the lead typed was replaced by the check's";
    EXPECT_TRUE(range_of(row).whole()) << "and its range set";
}

// Frames are the reference's: with a reference lead of 10, the pair's frames
// are 10 to 399 of the 400-frame reference (390 pairs). Video Compare's last
// frame (frame_count - 1) must reach 399.
TEST_F(CantStartTest, Review2VideoCompareReachesTheLastFrameWithAReferenceLead) {
    const int row = add_shorter_row("C:/clips/early.mkv", 39, RowAlignment::State::done,
                                    found(Alignment::Outcome::aligned));
    review_options(row).leads.source = 10;
    review_options(row).set_compared_range(ComparedRange{10, 400, RangeUnit::frames});
    const std::optional<FrameComparisonEntry> entry = review_frame_entry(row);
    ASSERT_TRUE(entry.has_value());
    EXPECT_EQ(entry->comparison.leads.source, 10);
    EXPECT_GE(entry->comparison.frame_count, 400)
        << "the reference's frames 390 to 399, scored, cannot be reached in Video Compare";
}

// A run file of a pair scored with a lead, imported: the row's options must
// carry the lead its scores were made with (as they carry its range), or the
// Options panel says 0 and a later Calculate metrics on the row scores, and
// saves, without it.
TEST_F(CantStartTest, Review2AnImportedRunKeepsItsLead) {
    remove_all_rows();
    VideoInfo reference;
    reference.path = "C:/clips/reference.mkv";
    reference.width = 640;
    reference.height = 360;
    reference.fps = reference.nominal_fps = reference.average_fps = 10;
    reference.duration = 40;
    reference.codec_name = "h264";
    reference.format_name = "matroska,webm";
    review_set_reference(reference);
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
    const int before = review_row_count();
    review_import(file);
    settle();
    ASSERT_EQ(review_row_count(), before + 1);
    const int row = before;
    ASSERT_NE(review_run(row), nullptr);
    EXPECT_EQ(review_run(row)->result.leads.test, 36) << "the run file's own lead, read back";
    EXPECT_EQ(options_of(row).leads.test, 36) << "the row's options say no lead for scores made with one";
    // Its lead and its range are of its own reference: another one takes both, and says so.
    another_reference();
    EXPECT_EQ(options_of(row).leads.test, 0);
    EXPECT_TRUE(range_of(row).whole());
    EXPECT_EQ(removed_note(), "1 video's range or lead cleared: it was for the previous reference.");
    EXPECT_TRUE(removed_note_tip().endsWith("late.mkv (Range: 0:00:00.000 - 0:00:40.000, Start offset: 0 / 36)"))
        << removed_note_tip().toStdString();
    remove_all_rows();
}

// F5 with a reference path still being typed: read as Enter reads it. One
// that is no file is said, and the run is not started with the reference
// before it.
TEST_F(CantStartTest, F5ReadsAReferencePathStillBeingTyped) {
    fake_the_run();
    set_reference(640, 360);
    const int row = add_psnr_row("C:/clips/crf20.mkv");
    check(row, true);
    QLineEdit* reference = reference_edit();
    reference->setFocus(Qt::TabFocusReason);
    ASSERT_EQ(QApplication::focusWidget(), reference);
    reference->selectAll();
    QTest::keyClicks(reference, "Y:/no such folder/reference.mkv");
    QTest::keyClick(reference, Qt::Key_F5);
    EXPECT_FALSE(run_started());
    EXPECT_EQ(reference->text(), "C:/clips/reference.mkv");  // the reference's again, as for Enter
}

// F5 with a reference path typed that is a file but no video: the run waited for its read, and when the read
// failed it started with the reference before it. It is dropped; the failed read says why.
TEST_F(CantStartTest, F5WithAReferenceThatCannotBeReadStartsNothing) {
    fake_the_run();
    set_reference(640, 360);
    const int row = add_psnr_row("C:/clips/crf20.mkv");
    check(row, true);
    const test::Folder folder;
    const std::filesystem::path text = folder / "notes.txt";
    std::ofstream(text) << "not a video\n";
    // Read by empty tools, which fail at once: a test of milliseconds, with FFmpeg or without.
    const auto restore = qScopeGuard([dir = settings().ffmpeg_dir] { settings().ffmpeg_dir = dir; });
    settings().ffmpeg_dir = platform::path_text(empty_tools("unreadable reference"));
    QLineEdit* reference = reference_edit();
    reference->setFocus(Qt::TabFocusReason);
    ASSERT_EQ(QApplication::focusWidget(), reference);
    reference->selectAll();
    QTest::keyClicks(reference, QString::fromStdString(platform::path_text(text)));
    QTest::keyClick(reference, Qt::Key_F5);
    ASSERT_FALSE(run_started());
    ASSERT_TRUE(QTest::qWaitFor([] { return !reading_videos(); }));
    settle();
    EXPECT_FALSE(run_started());
    EXPECT_FALSE(reads_note()->isVisible());
    EXPECT_TRUE(run_button()->isEnabled());
    EXPECT_EQ(reference->text(), "C:/clips/reference.mkv");
}

// A path begun in the reference box while the run waits for reads: the run
// starts by itself with the reference it was asked with, and the typing is
// left alone. The start read the half-typed path as F5 does, said "No such
// video", put the old path back over it and dropped the run.
TEST_F(CantStartTest, ARunStartingByItselfLeavesAReferencePathBeingTyped) {
    fake_the_run();  // first: the reference read again would look up saved scores
    set_reference(640, 360);
    int batch = 0;
    ReadAnswers answers = start_fake_read(batch);
    add_unread_row("C:/clips/crf20.mkv", batch);
    reference_read_again();  // as a reference read after the videos were added does
    run_button()->click();
    ASSERT_FALSE(run_started());
    ASSERT_TRUE(reads_note()->isVisible());

    QLineEdit* reference = reference_edit();
    reference->setFocus(Qt::TabFocusReason);
    reference->selectAll();
    QTest::keyClicks(reference, "Y:/vml");
    answers.probed(read("C:/clips/crf20.mkv"));
    answers.lane_probed();
    settle();
    EXPECT_TRUE(run_started());
    EXPECT_EQ(reference->text(), "Y:/vml");
}

// The subsample chosen in Options for a row is what new rows start with; a
// Settings edit that has nothing to do with it (or the title bar's theme)
// left it, and a new row started with 1 again. A default Settings does
// give, changed there, is still taken.
TEST_F(CantStartTest, ASettingsEditKeepsTheOptionsChosenForNewRows) {
    const bool vmaf_on_gpu = settings().default_devices.on_gpu("vmaf");
    set_reference(640, 360);
    const int row = add_psnr_row("C:/clips/crf20.mkv");
    select_row(row);
    subsample_box()->setValue(5);
    EXPECT_EQ(options_of(row).n_subsample, 5);
    select_row(-1);
    settings().theme = settings().theme == "dark" ? "light" : "dark";  // a click in the title bar
    settings_edited();
    test::put(settings().default_devices, "vmaf", vmaf_on_gpu ? MetricDevice::cpu : MetricDevice::gpu);  // one that is a default for new rows
    settings_edited();
    const int added = add_psnr_row("C:/clips/crf22.mkv");
    EXPECT_EQ(options_of(added).n_subsample, 5);
    EXPECT_EQ(default_options().devices.on_gpu("vmaf"), !vmaf_on_gpu);
    test::put(settings().default_devices, "vmaf", vmaf_on_gpu ? MetricDevice::gpu : MetricDevice::cpu);
    settings_edited();
}

// Pause pressed as a screen reader presses it, through the button's
// accessible toggle action (VoiceOver's AXPress on a check box, Narrator's
// UI Automation Toggle), pauses the run, and again resumes it: the toggle
// emits no clicked.
TEST_F(CantStartTest, PauseThroughAccessibilityPausesAndResumes) {
    fake_the_run();
    set_reference(640, 360);
    add_psnr_row("C:/clips/crf20.mkv");
    run_button()->click();
    settle();
    ASSERT_TRUE(run_started());
    QAccessibleInterface* pause = QAccessible::queryAccessibleInterface(pause_button());
    ASSERT_NE(pause, nullptr);
    ASSERT_NE(pause->actionInterface(), nullptr);
    pause->actionInterface()->doAction(QAccessibleActionInterface::toggleAction());
    settle();
    EXPECT_TRUE(pause_button()->isChecked());
    EXPECT_EQ(pause_button()->text(), "Resume");
    pause->actionInterface()->doAction(QAccessibleActionInterface::toggleAction());
    settle();
    EXPECT_FALSE(pause_button()->isChecked());
    EXPECT_EQ(pause_button()->text(), "Pause");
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

// Return in Settings' FFmpeg folder: the tools there are checked off the
// window's thread (no blocking call on it), then used.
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

// Calculate metrics while FFmpeg is checked: the run waits, Run grayed and
// Cancel on, and starts by itself once the check is done, even one that
// found the tools unusable (as here).
TEST_F(FfmpegCheckTest, ARunAskedForDuringACheckStartsOnceItIsDone) {
    fake_the_run();
    set_reference(640, 360);
    add_psnr_row("C:/clips/crf20.mkv");
    ffmpeg().recheck();
    run_button()->click();
    EXPECT_FALSE(run_started());
    EXPECT_TRUE(waits().waiting_for_ffmpeg_check());
    EXPECT_FALSE(run_button()->isEnabled());
    EXPECT_TRUE(cancel_button()->isEnabled());
    ASSERT_TRUE(QTest::qWaitFor([] { return run_started(); }));
    EXPECT_FALSE(waits().waiting_for_ffmpeg_check());
}

// Cancel while the run waits for the check: dropped, and not started once
// the check is done.
TEST_F(FfmpegCheckTest, CancelDropsTheRunWaitingForACheck) {
    fake_the_run();
    set_reference(640, 360);
    add_psnr_row("C:/clips/crf20.mkv");
    ffmpeg().recheck();
    run_button()->click();
    ASSERT_TRUE(waits().waiting_for_ffmpeg_check());
    cancel_button()->click();
    EXPECT_FALSE(waits().waiting_for_ffmpeg_check());
    EXPECT_TRUE(run_button()->isEnabled());
    ASSERT_TRUE(QTest::qWaitFor([] { return !ffmpeg().checking(); }));
    settle();
    EXPECT_FALSE(run_started());
}

// lining up by content's rule for one row (settle_alignment), without a
// window: a pair whose lengths alone differ, and its reference.
namespace {

VideoInfo alignment_video(const char* path, double seconds) {
    VideoInfo info;
    info.path = path;
    info.width = 640;
    info.height = 360;
    info.fps = info.nominal_fps = info.average_fps = 24;
    info.duration = seconds;
    info.codec_name = "h264";
    info.format_name = "matroska,webm";
    return info;
}

}  // namespace

// A check under way when a run starts waits for the run's end, and starts
// again once it has ended.
TEST(SettleAlignment, ACheckUnderWayWaitsForARun) {
    const std::optional<VideoInfo> reference = alignment_video("C:/clips/reference.mkv", 10);
    RowData row;
    row.path = "C:/clips/longer.mkv";
    row.video_info = alignment_video("C:/clips/longer.mkv", 12);
    row.alignment.emplace();
    row.alignment->reference = reference->path;
    row.alignment->crops = row.options.crop_choice();
    const AlignmentStep during = settle_alignment(row, reference, {}, true);
    EXPECT_FALSE(during.start || during.apply || during.cleared);
    ASSERT_TRUE(row.alignment.has_value());
    EXPECT_EQ(row.alignment->state, RowAlignment::State::put_off);
    const AlignmentStep after = settle_alignment(row, reference, {}, false);
    EXPECT_TRUE(after.start) << "the check put off for the run starts again once it ends";
    EXPECT_FALSE(row.alignment.has_value());
}

// Another reference chosen: the leads in frames say how the test video pairs
// with the one before, so they go whoever set them, with the range where the
// app set it; a range the user typed stays, and so does a lead typed as a time.
TEST(SettleAlignment, AnotherReferenceTakesWhatWasSetAgainstTheOneBefore) {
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
    std::optional<VideoInfo> reference = alignment_video("C:/clips/new.mkv", 10);
    reference->fps = reference->nominal_fps = reference->average_fps = 60;
    for (const Case& each : cases) {
        SCOPED_TRACE(each.what);
        RowData row;
        row.path = "C:/clips/longer.mkv";
        row.video_info = alignment_video("C:/clips/longer.mkv", 12);
        row.video_info->fps = row.video_info->nominal_fps = row.video_info->average_fps = 60;
        row.options.set_compared_range(each.range);
        row.options.leads.test = 48;
        row.options.test_lead_near = each.lead_as_time;
        row.paired_with = {.path = "C:/clips/old.mkv", .fps = 24};
        if (each.given) {
            row.given_range = common;
        }
        if (each.lined_up) {
            row.alignment.emplace();
            row.alignment->state = RowAlignment::State::done;
            row.alignment->reference = "C:/clips/old.mkv";
            row.alignment->applied = common;
            row.alignment->applied_leads = Leads{0, 48};
        }
        const AlignmentStep step = settle_alignment(row, reference, {}, false);
        EXPECT_TRUE(step.cleared);
        EXPECT_EQ(row.options.leads.test, 0);
        EXPECT_EQ(row.options.test_lead_near, each.lead_as_time);
        EXPECT_EQ(row.options.compared_range(), each.range_stays ? each.range : ComparedRange{});
        EXPECT_EQ(step.lost.has_value(), each.told);
        EXPECT_EQ(step.start, each.checked_again);
    }
}

// A comparison file's range, whose reference another takes the place of before
// it is read (no frame rate yet): it goes, in time as in frames.
TEST(SettleAlignment, AFilesRangeGoesWithAReferenceNeverRead) {
    const std::optional<VideoInfo> reference = alignment_video("C:/clips/new.mkv", 10);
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
}

// A lead typed as a time and one in frames. Frames typed on the other side say
// how the two line up, so they take the time's place: what the panel shows is
// what is scored. Where both are there (the range lining up set, cleared by
// hand), the time still asks: its check is neither dropped nor started anew.
TEST(SettleAlignment, FramesTypedBesideATimeTakeItsPlace) {
    const std::optional<VideoInfo> reference = alignment_video("C:/clips/reference.mkv", 600);
    RowData row;
    row.path = "C:/clips/clip.mkv";
    row.video_info = alignment_video("C:/clips/clip.mkv", 60);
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

// The same reference chosen again, its path written otherwise: what was set
// against it stays, and so does its check's answer.
TEST(SettleAlignment, TheSameReferenceAgainTakesNothing) {
    const std::optional<VideoInfo> reference = alignment_video("C:/clips/more/../reference.mkv", 10);
    const ComparedRange common{.start = 0, .end = 240, .unit = RangeUnit::frames};
    RowData row;
    row.path = "C:/clips/longer.mkv";
    row.video_info = alignment_video("C:/clips/longer.mkv", 12);
    row.options.set_compared_range(common);
    row.options.leads.test = 48;
    row.paired_with = {.path = "C:/clips/reference.mkv", .fps = 24};
    row.given_range = common;
    row.alignment.emplace();
    row.alignment->state = RowAlignment::State::done;
    row.alignment->reference = "C:/clips/reference.mkv";
    row.alignment->applied = common;
    row.alignment->applied_leads = Leads{0, 48};
    const AlignmentStep step = settle_alignment(row, reference, {}, false);
    EXPECT_FALSE(step.cleared || step.lost || step.start || step.apply);
    EXPECT_EQ(row.options.compared_range(), common);
    EXPECT_EQ(row.options.leads.test, 48);
    ASSERT_TRUE(row.alignment.has_value());
    EXPECT_EQ(row.alignment->reference, reference->path);
}

// A variant of a video lined up takes its answer where it asks the same
// question; a range or a lead of its own is never overwritten.
TEST(SettleAlignment, AVariantTakesItsVideosAnswerToItsOwnQuestion) {
    const std::optional<VideoInfo> reference = alignment_video("C:/clips/reference.mkv", 10);
    const ComparedRange common{.start = 0, .end = 240, .unit = RangeUnit::frames};
    RowData video;
    video.path = "C:/clips/longer.mkv";
    video.video_info = alignment_video("C:/clips/longer.mkv", 12);
    video.options.set_compared_range(common);
    video.options.leads.test = 48;
    video.alignment.emplace();
    video.alignment->state = RowAlignment::State::done;
    video.alignment->reference = reference->path;
    video.alignment->crops = video.options.crop_choice();
    video.alignment->found.emplace();
    video.alignment->found->common = common;
    video.alignment->found->leads = Leads{0, 48};
    video.alignment->applied = common;
    video.alignment->applied_leads = Leads{0, 48};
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
}

// A comparison file's order: its rows as it lists them, a row listed twice
// once, then the rows it does not list.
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

}  // namespace vml::app
