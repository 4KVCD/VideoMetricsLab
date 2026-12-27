// The window's actions that wait for an answer, in a menu, a dialog or a file
// picker, whose own event loop goes on with the window's work: videos are read,
// a reference is, rows change places, and a run that waited starts. The tests
// answer in the user's place and do that work just before they do.
#include <QApplication>
#include <QComboBox>
#include <QDialog>
#include <QLineEdit>
#include <QMenu>
#include <QPushButton>
#include <QSpinBox>
#include <QTest>
#include <QTimer>

#include <gtest/gtest.h>

#include <algorithm>
#include <filesystem>
#include <functional>
#include <memory>
#include <numeric>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "cvvdp_display_dialog.h"
#include "export_indicator.h"
#include "formatting.h"
#include "frame_compare_panel.h"
#include "label_widgets.h"
#include "main_window.h"
#include "options_panel.h"
#include "result_tabs.h"
#include "series_colors.h"
#include "table_widgets.h"
#include "test_data.h"
#include "test_scopes.h"
#include "test_window.h"
#include "../device_groups.h"
#include "vml/comparison_list_file.h"
#include "vml/cvvdp.h"
#include "vml/film_grain_detect.h"
#include "vml/metrics.h"
#include "vml/model_select.h"
#include "vml/run_file.h"
#include "vml/settings.h"

namespace vml::app {

// A window with no file read: its reference and rows set as reading them
// would set them, its runs faked (nothing scored).
class WindowAskingTest : public WindowTest {
protected:
    static void SetUpTestSuite() {
        Settings settings = Settings::load();
        settings.remember_window_size = false;
        settings.remember_videos = false;
        settings.use_cache = false;  // no saved scores looked up
        settings.align_by_content = false;
        settings.film_grain_default = "ask";
        make_window(settings);
    }
    void SetUp() override {
        dialogs_ = window_->dialogs_;
        cvvdp_dialog_ = window_->run_cvvdp_dialog_;
        default_preset_ = window_->settings_.cvvdp_default_preset;
        window_->rows_.set_reference(video("C:/clips/reference.mkv"));
    }
    void TearDown() override {
        EXPECT_TRUE(run_ends_once_cancelled());
        window_->fake_run_ = FakeRun::none;
        window_->settings_.film_grain_default = "ask";
        window_->read_batches_.batches_.clear();
        window_->remove_all_rows();
        window_->set_reference(std::nullopt, MainWindow::ReferenceFrom::start_over);
        window_->dialogs_ = dialogs_;
        window_->run_cvvdp_dialog_ = cvvdp_dialog_;
        window_->settings_.cvvdp_presets_json.clear();
        window_->settings_.cvvdp_default_preset = default_preset_;
    }

    static VideoInfo video(const std::filesystem::path& path) {
        VideoInfo info;
        info.path = path;
        info.width = 640;
        info.height = 360;
        info.fps = info.nominal_fps = info.average_fps = 30;
        info.duration = 10;
        info.codec_name = "h264";
        info.format_name = "matroska,webm";
        return info;
    }
    static VideoInfo video_with_film_grain(const std::filesystem::path& path) {
        VideoInfo info = video(path);
        info.codec_name = "vvc";
        info.film_grain = film_grain_h274;
        return info;
    }
    // A test video's row asking for PSNR alone (no GPU check to wait for), read.
    static std::shared_ptr<RowData> add_row(const std::filesystem::path& path) {
        const int row = window_->add_table_row(window_->default_row(path));
        const std::shared_ptr<RowData>& data = window_->rows_[static_cast<std::size_t>(row)];
        for (const MetricDefinition& metric : metrics()) {
            if (metric.ffmpeg_binding) {
                data->options.set_metric_enabled(metric.key, metric.key == "psnr");
            }
        }
        data->extra_metric_keys.clear();
        test::put(data->options.devices, "vmaf", MetricDevice::cpu);
        test::put(data->options.devices, "psnr", MetricDevice::cpu);
        data->options.gpu_decode = false;
        window_->set_row_info(row, video(path));
        return data;
    }
    static ComparisonResult result_of(const std::filesystem::path& source, const std::filesystem::path& test) {
        ComparisonResult result = test::comparison(source, test, {test::scores("psnr", {40.0F, 41.0F})});
        result.source_info = video(source);
        result.distorted_info = video(test);
        return result;
    }
    static void score(const std::shared_ptr<RowData>& row) {
        row->completed_run = std::make_shared<CompletedRun>();
        row->completed_run->result = result_of(window_->rows_.reference()->path, row->path);
        row->completed_run->label = QString::fromStdString(row->path.stem().string());
        window_->set_row_metrics(*window_->rows_.index_of(row.get()));
    }
    static int place(const std::shared_ptr<RowData>& row) { return window_->rows_.index_of(row.get()).value_or(-1); }
    static std::vector<std::string> listed() {
        std::vector<std::string> names;
        for (const std::shared_ptr<RowData>& row : window_->rows_) {
            names.push_back(row->path.stem().string());
        }
        return names;
    }
    static std::shared_ptr<RowData> row_of(const std::filesystem::path& path) {
        const std::optional<int> row = window_->rows_.index_of(path);
        return row ? window_->rows_[static_cast<std::size_t>(*row)] : nullptr;
    }
    static bool listed_with_scores(const std::string& name) {
        const std::vector<std::string> names = listed();
        const auto found = std::find(names.begin(), names.end(), name);
        return found != names.end() &&
               window_->rows_[static_cast<std::size_t>(found - names.begin())]->completed_run != nullptr;
    }
    static auto recalculate_both() {
        window_->result_tabs_->sync_graph();
        window_->recompute_rows({0, 1}, false);
        return window_->graph_panel_->runs();
    }
    static void select(int row) {
        window_->videos_->table().selectRow(row);
        settle();
    }
    static void settle() {
        for (int pass = 0; pass < 3; ++pass) {
            QApplication::processEvents();
        }
    }
    // What the window does meanwhile: puts the rows in another order, as a
    // comparison being opened does once its videos are read; reads another
    // reference; starts a run.
    static void reorder(const std::vector<int>& order) { EXPECT_TRUE(window_->videos_->reorder(order)); }
    static void another_reference(const std::filesystem::path& path) {
        reference_read(start_reading_reference(path), path);
    }
    // A reference's read, its answers the test's: begun (which one it is), and ended.
    static void end_other_reads() {
        // Leave the test's pending reference (no worker) alive to deliver its real callbacks.
        std::erase_if(window_->read_batches_.batches_, [](const auto& item) { return item.second.reads != nullptr; });
    }
    static QString status() { return window_->status_label_->full_text(); }
    static ReadAnswers start_reading_reference(const std::filesystem::path& path) {
        ReadAnswers callbacks;
        window_->read_batches_.start(
            {QString::fromStdString(path.string())},
            {.probed = [path](const Probed& probed) { window_->on_source_probed(path, probed); },
             .lane_probed = [] { window_->on_source_lane_probed(); }},
            window_->read_progress(),
            [&](ReadAnswers answers) {
                callbacks = std::move(answers);
                return nullptr;
            },
            [] { window_->on_lane_probed(); });
        window_->show_reading("Reading reference video...");
        return callbacks;
    }
    static void reference_read(const ReadAnswers& reading, const std::filesystem::path& path) {
        reading.probed(Probed{QString::fromStdString(path.string()), video(path), {}});
        reading.lane_probed();
        reading.finished();
        settle();
    }
    static void start_run() {
        window_->fake_run_ = FakeRun::endless;
        window_->run_button_->click();
        settle();
        ASSERT_TRUE(window_->run_ != nullptr && window_->run_active_);
    }
    // A run started and ended, as the window counts them.
    static void run_came_and_went() { ++window_->run_number_; }
    // A run that only counts the saved scores' frames, of every row.
    static void start_counting() {
        std::vector<int> rows(window_->rows_.size());
        std::iota(rows.begin(), rows.end(), 0);
        window_->fake_run_ = FakeRun::endless;
        window_->start_count_run(rows);
        ASSERT_TRUE(window_->run_active_);
    }
    // A comparison being opened, its videos read but `video`, which could not be.
    static void open_without(const std::filesystem::path& video) {
        MainWindow::OpeningList opening;
        opening.list.reference = reference();
        opening.not_added = {video};
        window_->opening_list_ = opening;
    }
    static void choose_film_grain_default(const std::string& choice) {
        window_->settings_.film_grain_default = choice;
        window_->on_default_settings_changed();
    }
    static bool run_ends_once_cancelled() {
        if (window_->run_ != nullptr) {
            window_->run_->cancel();
        }
        return QTest::qWaitFor([] { return window_->run_ == nullptr; });
    }
    static bool run_started() { return window_->run_ != nullptr; }
    static std::vector<std::string> run_videos() {
        std::vector<std::string> names;
        for (const WindowRun::Job& job : window_->run_book_.jobs()) {
            names.push_back(job.row->path.stem().string());
        }
        return names;
    }

    // The table's menu on `row`, its Recalculate chosen after `meanwhile`.
    static void recalculate(const std::shared_ptr<RowData>& row, const std::function<void()>& meanwhile) {
        select(place(row));
        QTimer::singleShot(0, window_, [&meanwhile] {
            auto* menu = qobject_cast<QMenu*>(QApplication::activePopupWidget());
            ASSERT_NE(menu, nullptr);
            ASSERT_TRUE(menu->actions().front()->text().startsWith("Recalculate"));
            meanwhile();
            menu->setActiveAction(menu->actions().front());
            QTest::keyClick(menu, Qt::Key_Return);
        });
        window_->show_table_menu(window_->videos_->cell_rect(place(row), col_path).center());
    }
    // What the indicator says, and forgotten (then: nothing_said).
    static inline const QString nothing_said = QStringLiteral("-");
    static QString said() {
        const QString text = window_->export_indicator_->text();
        window_->export_indicator_->show_note(nothing_said, ExportIndicator::Note::info);
        return text;
    }
    // What is said once the settings are saved.
    static QString said_when_saved() {
        saved_settings();
        QApplication::processEvents();
        return said();
    }
    static bool said_not_done() { return said() == not_during_a_run_text(); }

    static void add_resolution_test() {
        window_->add_resample_test({320, "320p", "bicubic"});
        settle();
    }
    static std::filesystem::path decoded_by(int row) { return window_->rows_[row]->video_info->path; }
    static void remove(int row) { window_->remove_distorted_rows({row}); }
    static void score_on_another_display(int row) {
        window_->add_companions({row}, &builtin_cvvdp_presets().back());
    }
    static QString reference_length() { return length_string(*window_->rows_.reference()); }
    static QString media_info_tip(int row) { return window_->videos_->table().item(row, col_info)->toolTip(); }
    static QColor colour_of(const std::filesystem::path& video) { return window_->video_colors_->for_path(video); }
    // Video Compare's list as it is, and as the table's rows make it.
    static std::vector<QString> compared() {
        std::vector<QString> labels;
        const QComboBox* list = window_->frame_compare_panel_->video_combo;
        for (int index = 0; index < list->count(); ++index) {
            labels.push_back(list->itemData(index, Qt::ToolTipRole).toString());
        }
        return labels;
    }
    static std::vector<QString> to_compare() {
        std::vector<QString> labels;
        for (const std::shared_ptr<RowData>& row : window_->rows_) {
            if (const auto entry = frame_comparison_entry(*row, window_->rows_.reference())) {
                labels.push_back(entry->label);
            }
        }
        return labels;
    }
    static void edit_display() { window_->on_cvvdp_edit_display(); }
    static void choose_custom_model() {
        const std::vector<ModelChoice>& choices = vmaf_model_choices();
        const auto custom = std::find_if(choices.begin(), choices.end(), [](const ModelChoice& item) {
            return item.choice == custom_model_choice;
        });
        window_->options_panel_->model_combo->setCurrentIndex(static_cast<int>(custom - choices.begin()));
    }
    static std::string shown_model() {
        return vmaf_model_choices()[static_cast<std::size_t>(window_->options_panel_->model_combo->currentIndex())]
            .choice;
    }
    static void calculate() {
        window_->fake_run_ = FakeRun::endless;
        window_->run_button_->click();
        settle();
    }
    static void read_again(const std::shared_ptr<RowData>& row, const VideoInfo& info) {
        window_->set_row_info(place(row), info);
    }
    static void check(const std::shared_ptr<RowData>& row, bool checked) {
        window_->videos_->set_checked(place(row), checked);
    }
    static void add_files() { window_->on_add_distorted(); }
    static void browse() { window_->on_browse_source(); }
    static void import_run_file() { window_->on_load_saved_run(); }
    static QString removed_note() { return window_->removed_note_; }
    static QString removed_note_tip() { return window_->removed_note_tip_; }
    static void refresh_length_note() { window_->refresh_length_note(); }
    static void open_comparison() { window_->on_open_comparison(); }
    static void import_run(const std::filesystem::path& file) { window_->load_saved_run(file); }
    static void open(const std::filesystem::path& file) { window_->open_comparison(file); }
    static ComparisonEntry entry_of(const RowData& row) { return MainWindow::entry_of(row); }
    static std::filesystem::path reference() {
        return window_->rows_.reference() ? window_->rows_.reference()->path : std::filesystem::path();
    }
    static bool reading_a_reference() { return window_->reading_reference(); }
    static const Settings& settings() { return window_->settings_; }
    static Dialogs& dialogs() { return window_->dialogs_; }
    static std::function<int(CvvdpDisplayDialog&)>& cvvdp_dialog() { return window_->run_cvvdp_dialog_; }

    Dialogs dialogs_;  // the window's own, given back after each test
    std::function<int(CvvdpDisplayDialog&)> cvvdp_dialog_;
    std::string default_preset_;
};


// Video Compare lists the table's videos, in its order, whoever adds, moves or
// removes them: a comparison file's variants, added once its videos are read,
// stayed missing while the tab was open.
TEST(ReadBatches, RefusedBatchRollsBackAndFinishedCallbacksAreRetired) {
    ReadBatches batches;
    ReadAnswers stale;
    auto launch = [&](ReadAnswers callbacks) -> std::shared_ptr<VideoReads> {
        stale = std::move(callbacks);
        throw std::runtime_error("no worker");
    };
    int progressed = 0;
    EXPECT_THROW(batches.start({"video"}, {}, [&] { ++progressed; }, launch), std::runtime_error);
    EXPECT_TRUE(batches.empty());
    EXPECT_FALSE(batches.pending("video"));
    stale.lane_probed();
    stale.finished();
    EXPECT_EQ(progressed, 0);
}

TEST(ReadBatches, SynchronousReferenceCompletionAndRejectedLaunchCannotPublish) {
    ReadBatches reads;
    int callbacks = 0;
    const auto unexpected = [&](const auto&) { ++callbacks; };
    const ReadAnswers handlers{.probed = unexpected, .rate_estimated = unexpected};
    ReadAnswers late;
    reads.start({"video"}, handlers, [] {}, [&](ReadAnswers a) {
        late = a;
        a.finished();
        return nullptr;
    }, [] {});
    late.probed({"video", {}, {}});
    late.rate_estimated({});
    EXPECT_TRUE(reads.empty());
    EXPECT_THROW(reads.start({"video"}, handlers, [] {}, [&](ReadAnswers a) -> std::shared_ptr<VideoReads> {
        late = std::move(a);
        throw std::runtime_error("no worker");
    }, [] {}), std::runtime_error);
    late.probed({"video", {}, {}});
    late.rate_estimated({});
    EXPECT_TRUE(reads.empty());
    EXPECT_TRUE(reads.pending_reference().isEmpty());
    EXPECT_EQ(callbacks, 0);

    // The old exception must not reach MainWindow's failure handler after a new selection.
    reads.start({"old"}, handlers, [] {}, [&](ReadAnswers) -> std::shared_ptr<VideoReads> {
        reads.start({"new"}, handlers, [] {}, [&](ReadAnswers next) {
            late = std::move(next);
            return nullptr;
        }, [] {});
        throw std::runtime_error("old worker rejected");
    }, [] {});
    EXPECT_EQ(reads.pending_reference(), "new");
    late.finished();
    EXPECT_TRUE(reads.empty());
}

TEST(ReadBatches, SamePathReselectedDuringLaunchRetainsOnlyTheCurrentReader) {
    ReadBatches reads;
    ReadAnswers old, current;
    int pictures = 0, rates = 0, retired = 0, finished = 0;
    const ReadAnswers handlers{.probed = [&](const Probed&) { ++pictures; },
                               .lane_probed = [&] { ++finished; },
                               .rate_estimated = [&](const RateEstimated&) { ++rates; }};
    const auto stale = [&] { ++retired; };
    reads.start({"a"}, handlers, [] {}, [&](ReadAnswers a) {
        old = std::move(a);
        reads.start({"a"}, handlers, [] {}, [&](ReadAnswers b) {
            current = std::move(b);
            return nullptr;
        }, stale);
        return nullptr;
    }, stale);
    old.probed({"a", {}, {}});
    old.lane_probed();
    old.lane_probed();
    old.rate_estimated({});
    old.finished();
    EXPECT_EQ(reads.pending_reference(), "a");
    current.probed({"a", {}, {}});
    current.probed({"a", {}, {}});
    EXPECT_TRUE(reads.pending_reference().isEmpty());
    EXPECT_TRUE(reads.awaiting_reference());
    current.lane_probed();
    EXPECT_FALSE(reads.awaiting_reference());
    EXPECT_FALSE(reads.empty());
    current.rate_estimated({});
    current.lane_probed();
    current.finished();
    current.rate_estimated({});
    EXPECT_TRUE(reads.empty());
    EXPECT_EQ(pictures, 1);
    EXPECT_EQ(rates, 1);
    EXPECT_EQ(retired, 1);
    EXPECT_EQ(finished, 1);
}

TEST_F(WindowAskingTest, AReadingAfterSavedScoresKeepsTheScoredSize) {
    auto row = add_row("C:/clips/test.mkv");
    score(row);
    auto& result = row->completed_run->result;
    result.distorted_info.scaled_to = std::pair{640, 360};
    VideoInfo fresh = *row->video_info;
    fresh.start_offset = 0.375;
    read_again(row, fresh);
    EXPECT_EQ(row->video_info->start_offset, 0.375);
    EXPECT_EQ(result.distorted_info.start_offset, 0.375);
    EXPECT_EQ(result.distorted_info.frame_size(), (std::pair{640, 360}));
    EXPECT_TRUE(result.has_metric("psnr"));
}

TEST_F(WindowAskingTest, VideoCompareFollowsTheListHoweverItChanges) {
    add_row("C:/clips/a.mkv");
    score_on_another_display(0);
    settle();
    ASSERT_EQ(compared().size(), 2U);
    EXPECT_EQ(compared(), to_compare());
    reorder({1, 0});
    remove(0);
    settle();
    ASSERT_EQ(compared().size(), 1U);
    EXPECT_EQ(compared(), to_compare());
}

// A resolution test's Media info says its sizes, and its tooltip how long the
// reference is, also once the list has changed.
TEST_F(WindowAskingTest, AResolutionTestsTooltipKeepsTheReferencesLength) {
    add_resolution_test();
    const QString length = reference_length();
    ASSERT_FALSE(length.isEmpty());
    EXPECT_EQ(media_info_tip(0), length);
    add_row("C:/clips/a.mkv");
    remove(1);
    EXPECT_EQ(media_info_tip(0), length);
}

// A run imported in place of its video's row: the video keeps its colour, also
// where one listed before it was removed and its colour is free.
TEST_F(WindowAskingTest, AVideoKeepsItsColourAsARunIsImportedInItsPlace) {
    add_row("C:/clips/a.mkv");
    add_row("C:/clips/b.mkv");
    settle();
    const QColor colour = colour_of("C:/clips/b.mkv");
    ASSERT_NE(colour, colour_of("C:/clips/a.mkv"));
    remove(0);
    settle();
    const test::Folder folder;
    dialogs().ask = [](const QString&, const QString&) { return true; };
    save_run(result_of("C:/clips/reference.mkv", "C:/clips/b.mkv"), folder / "run.metrics.json", "");
    import_run(folder / "run.metrics.json");
    end_other_reads();
    settle();
    EXPECT_TRUE(listed_with_scores("b"));
    EXPECT_EQ(colour_of("C:/clips/b.mkv"), colour);
}

// Recalculate forgets the scores of the videos the menu was opened on,
// wherever their rows are by then.
TEST_F(WindowAskingTest, RecalculateTakesTheVideosOfItsMenu) {
    const std::shared_ptr<RowData> a = add_row("C:/clips/a.mkv");
    const std::shared_ptr<RowData> b = add_row("C:/clips/b.mkv");
    score(a);
    score(b);
    recalculate(b, [] { reorder({1, 0}); });
    EXPECT_NE(a->completed_run, nullptr);
    EXPECT_EQ(b->completed_run, nullptr);
    EXPECT_TRUE(said().contains("Cleared 1 result"));
}

TEST_F(WindowAskingTest, RecalculateKeepsUntickedScoresWithoutChangingThePriorGraphSnapshot) {
    const auto row = add_row("C:/clips/a.mkv");  // only PSNR is ticked
    score(row);
    const auto snapshot = row->completed_run;
    snapshot->result.metric_results.add(test::scores("ssim", {0.95F, 0.9F}));
    const auto other = add_row("C:/clips/b.mkv");
    score(other);
    const auto plotted = recalculate_both();
    EXPECT_EQ(other->completed_run, nullptr);
    ASSERT_NE(row->completed_run, nullptr);
    ASSERT_EQ(plotted.size(), 1U);
    EXPECT_EQ(plotted.front().identity, snapshot->graph_identity);
    EXPECT_EQ(plotted.front().result.get(), &row->completed_run->result);
    EXPECT_EQ(row->completed_run->graph_identity, snapshot->graph_identity);
    EXPECT_FALSE(row->completed_run->result.has_metric("psnr"));
    EXPECT_TRUE(snapshot->result.has_metric("psnr"));
    ASSERT_TRUE(row->completed_run->result.has_metric("ssim"));
    EXPECT_EQ(row->completed_run->result.metric_results.frame("ssim")->values,
              snapshot->result.metric_results.frame("ssim")->values);
}

// Nothing is forgotten where the scores it was asked of are no more: those
// there now are another reference's, or a run's since.
TEST_F(WindowAskingTest, RecalculateForgetsNoScoresItWasNotAskedOf) {
    const std::shared_ptr<RowData> a = add_row("C:/clips/a.mkv");
    (void)said();
    recalculate(a, [] { another_reference("C:/clips/other_reference.mkv"); });
    EXPECT_EQ(said(), nothing_said);

    score(a);
    recalculate(a, [] { run_came_and_went(); });
    EXPECT_NE(a->completed_run, nullptr);
    EXPECT_EQ(said(), nothing_said);
}

// An edit asked about a row that goes meanwhile (a resolution test, whose
// reference another replaces) changes nothing: the table selects the row
// beside it by itself, which is not the one it was asked about.
TEST_F(WindowAskingTest, AnEditOfARowThatWentChangesNoOther) {
    const std::shared_ptr<RowData> a = add_row("C:/clips/a.mkv");
    const std::shared_ptr<RowData> b = add_row("C:/clips/b.mkv");
    const VmafOptions options = b->options;
    const auto went_meanwhile = [] {
        another_reference(reference() == "C:/clips/one.mkv" ? "C:/clips/two.mkv" : "C:/clips/one.mkv");
        EXPECT_EQ(listed(), (std::vector<std::string>{"a", "b"}));
    };
    const auto select_resolution_test = [] {
        add_resolution_test();
        select(2);
    };
    select_resolution_test();
    cvvdp_dialog() = [&](CvvdpDisplayDialog& dialog) {
        went_meanwhile();
        dialog.action = "apply";
        dialog.width_spin->setValue(1234);
        return static_cast<int>(QDialog::Accepted);
    };
    edit_display();
    EXPECT_NE(a->cvvdp.display.width, 1234);
    EXPECT_NE(b->cvvdp.display.width, 1234);

    select_resolution_test();
    dialogs().open_file = [&](const QString&, const QString&) {
        went_meanwhile();
        return QStringLiteral("C:/models/custom.json");
    };
    choose_custom_model();
    EXPECT_EQ(b->options, options);
    EXPECT_EQ(shown_model(), b->options.model_choice);
}

// Whatever was asked before a run started, answered once it has, leaves the
// run its videos and its reference, and says so.
TEST_F(WindowAskingTest, NothingAskedBeforeARunChangesItsVideos) {
    const test::Folder folder;
    const std::shared_ptr<RowData> a = add_row("C:/clips/a.mkv");
    save_run(result_of("C:/clips/run_reference.mkv", "C:/clips/imported.mkv"), folder / "run.metrics.json", "imported");
    ComparisonList list;
    list.reference = "C:/clips/list_reference.mkv";
    list.entries = {entry_of(*a)};
    write_comparison_list(folder / "videos.comparison.json", list);
    const auto file = [&folder](const char* name) { return QString::fromStdString((folder / name).string()); };
    const VmafOptions options = a->options;

    dialogs().open_files_at = [](const QString&, const QString&) {
        start_run();  // before the first one's answer
        return QStringList{"C:/clips/new.mkv"};
    };
    dialogs().open_file_at = [](const QString&, const QString&, const QString&) {
        return QStringLiteral("C:/clips/other_reference.mkv");
    };
    QString picked;
    dialogs().open_file = [&picked](const QString&, const QString&) { return picked; };
    dialogs().ask = [](const QString&, const QString&) { return true; };
    const std::vector<std::pair<const char*, std::function<void()>>> ways{
        {"Add files", [] { add_files(); }},
        {"Browse", [] { browse(); }},
        {"Import run file", [&] { picked = file("run.metrics.json"), import_run_file(); }},
        {"Import run file's question", [&] { import_run(folder / "run.metrics.json"); }},
        {"Open comparison", [&] { picked = file("videos.comparison.json"), open_comparison(); }},
        {"Open comparison's question", [&] { open(folder / "videos.comparison.json"); }},
        {"the model's file", [&] { picked = "C:/models/custom.json", choose_custom_model(); }},
    };
    for (const auto& [name, way] : ways) {
        SCOPED_TRACE(name);
        way();
        settle();
        EXPECT_TRUE(said_not_done());
        EXPECT_EQ(listed(), std::vector<std::string>{"a"});
        EXPECT_EQ(reference(), "C:/clips/reference.mkv");
        EXPECT_FALSE(reading_a_reference());
        EXPECT_EQ(a->options, options);
    }
    EXPECT_EQ(shown_model(), options.model_choice);
    EXPECT_TRUE(run_started());
}

// One's own preset replaced as a run starts is saved, the run's video left on
// the display it had, and how to use the new one for it is said.
TEST_F(WindowAskingTest, AnOwnPresetReplacedInARunSaysHowToUseIt) {
    const std::shared_ptr<RowData> a = add_row("C:/clips/a.mkv");
    select(0);
    bool in_run = false;
    cvvdp_dialog() = [&in_run](CvvdpDisplayDialog& dialog) {
        if (in_run) {
            start_run();
        }
        dialog.action = in_run ? "save" : "save_new";
        dialog.name_edit->setText("Mine");
        dialog.width_spin->setValue(in_run ? 1234 : 1000);
        return static_cast<int>(QDialog::Accepted);
    };
    edit_display();
    ASSERT_EQ(a->cvvdp.display.width, 1000);
    in_run = true;
    edit_display();
    ASSERT_TRUE(run_started());
    EXPECT_TRUE(said_when_saved().contains("To use it for these videos, choose it after the run."));
    EXPECT_EQ(cvvdp_preset_named("Mine", settings().cvvdp_presets_json)->settings.display.width, 1234);
    EXPECT_EQ(a->cvvdp.display.width, 1000);
}

// A CVVDP display typed as a run starts is not lost: saved as a preset, the
// run's video left on its own.
TEST_F(WindowAskingTest, ADisplayTypedBeforeARunIsStillSaved) {
    const std::shared_ptr<RowData> a = add_row("C:/clips/a.mkv");
    const CvvdpSettings display = a->cvvdp;
    select(0);
    cvvdp_dialog() = [](CvvdpDisplayDialog& dialog) {
        start_run();
        dialog.action = "save_new";
        dialog.name_edit->setText("Mine");
        dialog.width_spin->setValue(1234);
        return static_cast<int>(QDialog::Accepted);
    };
    edit_display();
    ASSERT_TRUE(run_started());
    EXPECT_TRUE(said_when_saved().contains("Saved the CVVDP preset"));
    EXPECT_TRUE(cvvdp_preset_named("Mine", settings().cvvdp_presets_json).has_value());
    EXPECT_TRUE(a->cvvdp.same_as(display));
}

// A run file imported while a reference is being read: that one, just chosen,
// is the one the question names, also where the run's own is still shown; and
// once the run's is taken, the read's end takes neither it nor the scores away.
TEST_F(WindowAskingTest, AnImportedRunKeepsItsReferenceWhileAnotherIsRead) {
    const test::Folder folder;
    QString question;
    dialogs().ask = [&question](const QString&, const QString& text) {
        question = text;
        return true;
    };
    const auto import_while_read = [&](const std::string& run_reference, const std::string& being_read) {
        SCOPED_TRACE(run_reference + " while " + being_read + " is read");
        const std::string name = std::filesystem::path(run_reference).stem().string();
        save_run(result_of(run_reference, "C:/clips/" + name + "_imported.mkv"), folder / (name + ".metrics.json"), "");
        question.clear();
        const auto reading = start_reading_reference(being_read);
        import_run(folder / (name + ".metrics.json"));
        end_other_reads();
        reference_read(reading, being_read);
        EXPECT_FALSE(status().startsWith("Reading"));
        EXPECT_EQ(reference(), run_reference);
        EXPECT_FALSE(reading_a_reference());
        EXPECT_TRUE(listed_with_scores(name + "_imported"));
    };
    import_while_read("C:/clips/one.mkv", "C:/clips/slow.mkv");
    EXPECT_TRUE(question.contains("slow.mkv"));
    import_while_read("C:/clips/one.mkv", "C:/clips/slow.mkv");  // one.mkv shown
    EXPECT_TRUE(question.contains("slow.mkv"));
    import_while_read("C:/clips/two.mkv", "C:/clips/two.mkv");  // its own: nothing to ask
    EXPECT_TRUE(question.isEmpty());
}

// A run of another reference imported: the lead of a video already listed goes
// with the old one, which is still said once the run's own row is added.
TEST_F(WindowAskingTest, AnImportedRunsReferenceSaysWhatItTook) {
    const test::Folder folder;
    const std::shared_ptr<RowData> listed = add_row("C:/clips/listed.mkv");
    listed->options.set_compared_range({.start = 0, .end = 48, .unit = RangeUnit::frames});
    listed->given_range = listed->options.compared_range();  // as a comparison file's
    listed->options.leads.test = 24;
    refresh_length_note();  // as an edit does
    dialogs().ask = [](const QString&, const QString&) { return true; };
    save_run(result_of("C:/clips/other.mkv", "C:/clips/imported.mkv"), folder / "run.metrics.json", "");
    import_run(folder / "run.metrics.json");
    end_other_reads();
    EXPECT_TRUE(listed_with_scores("imported"));
    EXPECT_EQ(listed->options.leads.test, 0);
    EXPECT_EQ(removed_note(), "1 video's range or lead cleared: it was for the previous reference.");
    EXPECT_TRUE(removed_note_tip().endsWith("listed.mkv (Range: 0 - 47, Start offset: 0 / 24)"))
        << removed_note_tip().toStdString();
}

// A run file of v2.6 or older can name, in its details, the place its videos
// were scored at before they were moved: the window has the run's own paths
// all the same, and another run of the reference is none of "another".
TEST_F(WindowAskingTest, AnImportedRunsReferenceIsWhereTheRunSaysItIs) {
    const test::Folder folder;
    int asked = 0;
    dialogs().ask = [&asked](const QString&, const QString&) {
        ++asked;
        return true;
    };
    ComparisonResult result = result_of("C:/clips/moved.mkv", "C:/clips/one.mkv");
    result.source_info.path = "C:/old place/moved.mkv";
    result.distorted_info.path = "C:/old place/one.mkv";
    save_run(result, folder / "one.metrics.json", "");
    import_run(folder / "one.metrics.json");
    end_other_reads();
    EXPECT_EQ(asked, 1);  // the reference shown before was another
    EXPECT_EQ(reference(), "C:/clips/moved.mkv");
    EXPECT_EQ(decoded_by(0), "C:/clips/one.mkv");
    result.distorted = result.distorted_info.path = "C:/clips/two.mkv";
    save_run(result, folder / "two.metrics.json", "");
    import_run(folder / "two.metrics.json");
    end_other_reads();
    EXPECT_EQ(asked, 1);
    EXPECT_TRUE(listed_with_scores("one"));
    EXPECT_TRUE(listed_with_scores("two"));
}

// The run file of a "Test both" row gives that row back, its direction held
// and its file the video's, also where the file is older than runs that keep
// their direction and says the default; a video whose own name ends like a
// display row's is a video.
TEST_F(WindowAskingTest, AnImportedRunIsTheKindOfRowItWasMadeFor) {
    const test::Folder folder;
    const auto imported = [&folder](const std::filesystem::path& name, const std::filesystem::path& file) {
        ComparisonResult result = result_of(reference(), name);
        result.distorted_info = video(file);
        save_run(result, folder / "run.metrics.json", "");
        import_run(folder / "run.metrics.json");
        end_other_reads();
        return row_of(name);
    };
    ASSERT_EQ(ComparisonResult{}.scale_direction, ScaleDirection::source_to_distorted);
    const std::shared_ptr<RowData> other_way =
        imported("C:/clips/small [upscale-distorted-to-source].mkv", "C:/clips/small.mkv");
    ASSERT_NE(other_way, nullptr);
    EXPECT_TRUE(other_way->scale_direction_pinned);
    EXPECT_EQ(other_way->options.scale_direction, ScaleDirection::distorted_to_source);
    EXPECT_EQ(other_way->identity_path(), "C:/clips/small.mkv");

    const std::filesystem::path own = "C:/clips/film [CVVDP on TV].mkv";
    const std::shared_ptr<RowData> plain = imported(own, own);
    ASSERT_NE(plain, nullptr);
    EXPECT_EQ(plain->media_path, std::nullopt);
    EXPECT_EQ(plain->cvvdp_display_of, std::nullopt);
}

// What waits for a run's end is done at any run's: one that only counts
// frames takes Settings' defaults changed during it too. A comparison opened
// before it says what it left out, which waits for an answer, once the run is
// let go and its end is said.
TEST_F(WindowAskingTest, WhatWaitsForARunIsDoneAtItsEnd) {
    const std::shared_ptr<RowData> a = add_row("C:/clips/a.mkv");
    read_again(a, video_with_film_grain("C:/clips/a.mkv"));
    start_counting();
    choose_film_grain_default("without");
    EXPECT_EQ(a->video_info->with_film_grain, std::nullopt);
    open_without("C:/clips/unreadable.mkv");
    QString left_out;
    dialogs().inform = [&left_out](const QString&, const QString& text) {
        left_out = text;
        EXPECT_FALSE(run_started());
    };
    EXPECT_TRUE(run_ends_once_cancelled());
    EXPECT_EQ(a->video_info->with_film_grain, std::optional(false));
    settle();
    EXPECT_TRUE(left_out.contains("unreadable.mkv"));
}

// The questions Calculate metrics asks itself: a video unchecked and read
// meanwhile can put the rows in another order, and the checked ones are still
// those calculated, and those answered for.
TEST_F(WindowAskingTest, CalculateTakesTheVideosCheckedAsItWasClicked) {
    const std::shared_ptr<RowData> a = add_row("C:/clips/a.mkv");
    const std::shared_ptr<RowData> b = add_row("C:/clips/b.mkv");
    const std::shared_ptr<RowData> c = add_row("C:/clips/c.mkv");
    check(c, false);
    read_again(b, video_with_film_grain("C:/clips/b.mkv"));
    dialogs().ask_film_grain = [](const QStringList&) {
        reorder({0, 2, 1});
        return std::optional(FilmGrainAnswer{false, false});
    };
    calculate();
    EXPECT_EQ(listed(), (std::vector<std::string>{"a", "c", "b"}));
    EXPECT_EQ(b->video_info->with_film_grain, std::optional(false));
    ASSERT_TRUE(run_started());
    EXPECT_EQ(run_videos(), (std::vector<std::string>{"a", "b"}));
}

}  // namespace vml::app
