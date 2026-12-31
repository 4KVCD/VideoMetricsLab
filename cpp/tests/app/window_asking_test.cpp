#include <QApplication>
#include <QComboBox>
#include <QDialog>
#include <QLineEdit>
#include <QMenu>
#include <QPushButton>
#include <QScopeGuard>
#include <QScopedValueRollback>
#include <QSpinBox>
#include <QTest>
#include <QTimer>
#include <QTimerEvent>

#include <gtest/gtest.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <functional>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "bitrate_panel.h"
#include "comparison_file_controller.h"
#include "cvvdp_display_dialog.h"
#include "file_writes.h"
#include "frame_types.h"
#include "export_indicator.h"
#include "frame_compare_panel.h"
#include "label_widgets.h"
#include "main_window.h"
#include "options_controller.h"
#include "options_panel.h"
#include "result_tabs.h"
#include "run_status.h"
#include "saved_scores.h"
#include "series_colors.h"
#include "table_widgets.h"
#include "test_data.h"
#include "test_scopes.h"
#include "test_window.h"
#include "vml/platform/system.h"
#include "window_exports.h"
#include "vml/bitrate_store.h"
#include "vml/comparison_list_file.h"
#include "vml/file_fingerprint.h"
#include "vml/cvvdp.h"
#include "vml/film_grain_detect.h"
#include "vml/model_select.h"
#include "vml/run_file.h"
#include "vml/settings.h"

namespace vml::app {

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
        cvvdp_dialog_ = window_->options_controller_->cvvdp_dialog();
        default_preset_ = window_->settings_.cvvdp_default_preset;
        window_->rows_.set_reference(window_clip("C:/clips/reference.mkv"));
    }
    void TearDown() override {
        finish_run();
        window_->run_controller_->fake_run() = FakeRun::none;
        window_->settings_.film_grain_default = "ask";
        window_->read_batches_.cancel_all();
        window_->read_batches_.batches_.clear();
        window_->remove_all_rows();
        window_->set_reference(std::nullopt, MainWindow::ReferenceFrom::start_over);
        window_->dialogs_ = dialogs_;
        window_->options_controller_->cvvdp_dialog() = cvvdp_dialog_;
        window_->settings_.cvvdp_presets_json.clear();
        window_->settings_.cvvdp_default_preset = default_preset_;
    }

    static VideoInfo video_with_film_grain(const std::filesystem::path& path) {
        VideoInfo info = window_clip(path);
        info.codec_name = "vvc";
        info.film_grain = film_grain_h274;
        return info;
    }
    static auto add_row(const std::filesystem::path& path) {
        auto row = add_psnr_row(path);
        read_again(row, window_clip(path));
        return row;
    }
    static ComparisonResult result_of(const std::filesystem::path& source, const std::filesystem::path& test) {
        ComparisonResult result = test::comparison(source, test, {test::scores("psnr", {40.0F, 41.0F})});
        result.source_info = window_clip(source);
        result.distorted_info = window_clip(test);
        return result;
    }
    static void read_displays(const test::SavedScores& saved, RowData& row, CvvdpSettings before_reply) {
        window_->rows_.set_reference(window_clip(saved.folder / "s.mp4"));
        const SavedScoresLookup lookup{saved.cache, reference(), false, {window_->saved_scores_query(row)}};
        const auto deliver = [](OtherDisplaysFound&& found) { window_->on_other_displays_found(std::move(found)); };
        look_up_saved_scores(lookup, {.other_displays_found = deliver}, window_->tasks_.post(), CancelToken{});
        row.cvvdp = before_reply;
        QCoreApplication::sendPostedEvents(qApp, QEvent::MetaCall);
    }
    static void load_scored_size(test::SavedScores& saved, const std::shared_ptr<RowData>& row) {
        const auto source = saved.folder / "s.mp4";
        window_->rows_.set_reference(window_clip(source));
        saved.request = window_->analysis_request_of(*row);
        saved.result = result_of(source, row->path);
        saved.result.distorted_info.scaled_to = std::pair{320, 180};
        saved.save("test.mkv");

        // A hit also feeds Bitrate Viewer. Give it both packet lists and picture
        // types so neither the test nor its reference needs an external reader.
        const QScopedValueRollback cache(window_->settings_.cache_dir, platform::path_text(saved.cache));
        const QScopedValueRollback remux(window_->settings_.recognise_test_remuxes, false);
        for (const auto& path : {source, row->path}) {
            const auto hash = sampled_file_hash(path);
            ASSERT_TRUE(hash);
            const auto packets = bitrate_data(path, {0., 0.5}, {0.5, 0.5}, {1000, 500}, {true, false});
            save_bitrate(saved.cache, *hash, {window_clip(path, 1, 2), packets,
                                            std::vector<std::uint8_t>{frame_type_i, frame_type_p}});
        }
        const SavedScoresLookup lookup{saved.cache, source, false, {window_->saved_scores_query(*row)}};
        std::optional<SavedScoresFound> reply;
        look_up_saved_scores(lookup, {.saved_found = [&](SavedScoresFound&& found) { reply = std::move(found); }},
                             window_->tasks_.post(), CancelToken{});
        QCoreApplication::sendPostedEvents(qApp, QEvent::MetaCall);
        ASSERT_TRUE(reply);
        // Replay the very same answer on either side of a reference change.
        window_->rows_.set_reference(window_clip(saved.folder / "other.mp4"));
        window_->on_saved_found(SavedScoresFound(*reply));
        ASSERT_FALSE(row->completed_run);
        window_->rows_.set_reference(window_clip(source));
        window_->on_saved_found(std::move(*reply));
        ASSERT_TRUE(window_->file_writes_->wait_until_idle(std::chrono::seconds(10)));
        ASSERT_TRUE(QTest::qWaitFor([] { return !window_->bitrate_panel_->busy(); }));
        for (const auto& path : {source, row->path}) EXPECT_TRUE(window_->bitrate_panel_->data_of(path));
        ASSERT_TRUE(row->completed_run);
        EXPECT_TRUE(row->completed_run->from_saved_scores);
        EXPECT_EQ(row->completed_run->result.metric_results.summary("psnr").score, std::optional(40.5));
        EXPECT_EQ(row->completed_run->result.distorted_info.frame_size(), (std::pair{320, 180}));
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
        const auto row = row_of("C:/clips/" + name + ".mkv");
        return row && row->completed_run;
    }
    static auto recalculate_both() {
        window_->result_tabs_->sync_graph();
        window_->recompute_rows({0, 1}, false);
        return window_->graph_panel_->runs();
    }
    static void select(int row) { window_->videos_->table().selectRow(row); }
    static void finish_exports() {
        auto* writes = window_->file_writes_;
        ASSERT_TRUE(writes->wait_until_idle(std::chrono::seconds(10)));
        QCoreApplication::sendPostedEvents(writes, QEvent::MetaCall);
    }
    // Removal waits one event turn so replacing a row keeps its colour.
    static void finish_removal() {
        auto& timer = window_->rows_removed_timer_;
        ASSERT_TRUE(timer.isActive());
        QTimerEvent event(timer.timerId());
        QCoreApplication::sendEvent(&timer, &event);
        EXPECT_FALSE(timer.isActive());
    }
    static void sync_comparison() {
        QCoreApplication::sendPostedEvents(window_->result_tabs_.get(), QEvent::MetaCall);
    }
    static void check_summary() { QCoreApplication::sendPostedEvents(window_->status_.get(), QEvent::MetaCall); }
    static void reorder(const std::vector<int>& order) { EXPECT_TRUE(window_->videos_->reorder(order)); }
    static void another_reference(const std::filesystem::path& path) {
        reference_read(start_reading_reference(path), path);
    }
    // Keep the simulated reference's callbacks live. Imported rows may launch their own reads.
    static void import_result(const ComparisonResult& result) {
        const test::Folder folder;
        save_run(result, folder / "run.metrics.json", "");
        import_run(folder / "run.metrics.json");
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
        window_->show_reading(QStringLiteral("Reading reference video\u2026"));
        return callbacks;
    }
    static void reference_read(const ReadAnswers& reading, const std::filesystem::path& path) {
        reading.probed(Probed{QString::fromStdString(path.string()), window_clip(path), {}});
        reading.lane_probed();
        reading.finished();
        QCoreApplication::sendPostedEvents(window_, QEvent::MetaCall);
    }
    static void start_run() {
        window_->run_controller_->fake_run() = FakeRun::endless;
        window_->run_button_->click();
        QCoreApplication::sendPostedEvents(window_, QEvent::MetaCall);
        ASSERT_TRUE(window_->run_controller_->running() && window_->run_controller_->active());
    }
    static void run_came_and_went() { ++window_->run_controller_->run_number_mut(); }
    static void start_counting(const std::shared_ptr<RowData>& row) {
        window_->run_controller_->fake_run() = FakeRun::endless;
        window_->run_controller_->book().set_saved_rows({{row, row->completed_run}});
        window_->run_controller_->start_count_run({place(row)});
        ASSERT_TRUE(window_->run_controller_->active());
    }
    static void counting_started() { window_->run_controller_->on_run_event(run_events::CountingSaved{1}); }
    static void counted() {
        // Deliver on the GUI thread before draining the simulated worker's queued end.
        window_->run_controller_->on_run_event(run_events::SavedCounted{0, FramesShort{2, 3, 2, 3}, 850000});
    }
    static void cancel_counting(bool late_count = false) {
        window_->cancel_button_->click();
        ASSERT_TRUE(window_->run_controller_->book().cancel_requested());
        EXPECT_EQ(status(), QStringLiteral("Canceling\u2026"));
        if (late_count) {
            // The worker posted this before the click but the GUI received it afterwards.
            counting_started();
            EXPECT_EQ(status(), QStringLiteral("Canceling\u2026"));
        }
        // Fake runs skip saved counts. Supply the worker's acknowledgement before draining its queued end.
        window_->run_controller_->on_run_event(run_events::RunCancelled{});
    }
    static void open_without(const std::filesystem::path& video) {
        ComparisonFileController::OpeningList opening;
        opening.list.reference = reference();
        opening.not_added = {video};
        window_->comparison_files_->opening_list_ = opening;
    }
    static void choose_film_grain_default(const std::string& choice) {
        window_->settings_.film_grain_default = choice;
        window_->on_default_settings_changed();
    }
    static std::vector<std::string> run_videos() {
        std::vector<std::string> names;
        for (const WindowRun::Job& job : window_->run_controller_->book().jobs()) {
            names.push_back(job.row->path.stem().string());
        }
        return names;
    }

    static void recalculate(const std::shared_ptr<RowData>& row, const std::function<void()>& meanwhile) {
        select(place(row));
        int triggered = 0;
        QObject lifetime;
        QTimer::singleShot(0, &lifetime, [&] {
            auto* menu = qobject_cast<QMenu*>(QApplication::activePopupWidget());
            ASSERT_NE(menu, nullptr);
            const auto close = qScopeGuard([menu] { menu->close(); });
            auto* action = menu->actions().value(0);
            ASSERT_NE(action, nullptr);
            ASSERT_EQ(action->text(), "Recalculate selected metrics (ignore saved scores)");
            ASSERT_TRUE(action->isEnabled());
            QObject::connect(action, &QAction::triggered, &lifetime, [&] { ++triggered; });
            meanwhile();
            menu->setActiveAction(action);
            QTest::keyClick(menu, Qt::Key_Return);
        });
        window_->show_table_menu(window_->videos_->cell_rect(place(row), col_path).center());
        EXPECT_EQ(triggered, 1) << row->path;
    }
    static inline const QString nothing_said = QStringLiteral("-");
    static QString said() {
        const QString text = window_->export_indicator_->text();
        window_->export_indicator_->show_note(nothing_said, ExportIndicator::Note::info);
        return text;
    }
    static void save_display_during_run(const RowData& row, QString name, QString action, const QString& notice) {
        const CvvdpSettings before = row.cvvdp;
        const auto preset_name = row.cvvdp_preset;
        const bool automatic = row.cvvdp_automatic;
        cvvdp_dialog() = [name, action](CvvdpDisplayDialog& dialog) {
            dialog.name_edit->setText(name);
            dialog.width_spin->setValue(1234);
            start_run();  // Calculate while the edit is still open.
            dialog.finish(action);
            EXPECT_EQ(dialog.result(), QDialog::Accepted);
            return dialog.result();
        };
        edit_display();
        ASSERT_TRUE(run_started());
        const Settings saved = saved_settings();
        QApplication::sendPostedEvents(window_, QEvent::MetaCall);
        const QString message = said();
        EXPECT_TRUE(message.contains(notice.toHtmlEscaped())) << message.toStdString();
        EXPECT_EQ(row.cvvdp, before);
        EXPECT_EQ(row.cvvdp_preset, preset_name);
        EXPECT_EQ(row.cvvdp_automatic, automatic);
        const auto check_width = [&](const Settings& source, const char* where) {
            SCOPED_TRACE(where);
            const auto preset = cvvdp_preset_named(name.toStdString(), source.cvvdp_presets_json);
            ASSERT_TRUE(preset);
            EXPECT_EQ(preset->settings.display.width, 1234);
        };
        check_width(settings(), "window");
        check_width(saved, "settings.json");
    }

    static void add_resolution_test() {
        window_->add_resample_test({320, "320p", "bicubic"});
    }
    static void remove(int row) { window_->remove_distorted_rows({row}); }
    static void score_on_another_display(int row) {
        window_->options_controller_->add_companions({row}, &builtin_cvvdp_presets().back());
    }
    static QColor colour_of(const std::filesystem::path& video) { return window_->video_colors_->for_path(video); }
    static QStringList compared() {
        QStringList labels;
        const auto* list = window_->frame_compare_panel_->video_combo;
        for (int i = 0; i < list->count(); ++i) labels.append(list->itemData(i, Qt::ToolTipRole).toString());
        return labels;
    }
    static void edit_display() { window_->options_controller_->on_cvvdp_edit_display(); }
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
    static void open_comparison() { window_->comparison_files_->open(); }
    static void save_comparison() { window_->comparison_files_->save(); }
    static WindowExports& exports() { return *window_->window_exports_; }
    static void import_run(const std::filesystem::path& file) { window_->load_saved_run(file); }
    static void open(const std::filesystem::path& file) { window_->comparison_files_->open(file); }
    static ComparisonEntry entry_of(const RowData& row) { return OptionsController::entry_of(row); }
    static std::filesystem::path reference() {
        return window_->rows_.reference() ? window_->rows_.reference()->path : std::filesystem::path();
    }
    static bool reading_a_reference() { return window_->reading_reference(); }
    static void confirm_current_reference() {
        window_->source_edit_->setText(window_->shown_source_path());
        window_->source_edit_->setModified(true);
        ASSERT_TRUE(window_->on_source_path_entered(true));
    }
    static void finish_remux_check() { window_->end_stream_check_status(); }
    static void show_remux_check() { window_->show_stream_check_status("Checking remux"); }
    static void reread_reference(long long modified) {
        const VideoInfo info = *window_->rows_.reference();
        window_->set_reference(info, MainWindow::ReferenceFrom::its_read, platform::FileStamp{100, modified});
    }
    static Settings& settings() { return window_->settings_; }
    static Dialogs& dialogs() { return window_->dialogs_; }
    static std::function<int(CvvdpDisplayDialog&)>& cvvdp_dialog() { return window_->options_controller_->cvvdp_dialog(); }

    Dialogs dialogs_;  // the window's own, given back after each test
    std::function<int(CvvdpDisplayDialog&)> cvvdp_dialog_;
    std::string default_preset_;
};

TEST(ReadBatches, RejectedAndFinishedLaunchesRetireTheirCallbacks) {
    ReadBatches reads;
    ReadAnswers late;
    int calls = 0;
    const auto unexpected = [&](const auto&) { ++calls; };
    const ReadAnswers handlers{.probed = unexpected, .rate_estimated = unexpected};
    const auto progress = [&] { ++calls; };
    const auto reject = [&](ReadAnswers callbacks) -> std::shared_ptr<VideoReads> {
        late = std::move(callbacks);
        throw std::runtime_error("no worker");
    };
    const auto retired = [&] {
        EXPECT_TRUE(reads.empty());
        EXPECT_FALSE(reads.pending("video"));
        EXPECT_TRUE(reads.pending_reference().isEmpty());
        late.probed({"video", {}, {}});
        late.rate_estimated({});
        late.lane_probed();
        late.finished();
        EXPECT_EQ(calls, 0);
    };
    EXPECT_THROW(reads.start({"video"}, handlers, progress, reject), std::runtime_error);
    retired();
    EXPECT_THROW(reads.start({"video"}, handlers, progress, reject, progress), std::runtime_error);
    retired();
    reads.start({"video"}, handlers, progress, [&](ReadAnswers a) {
        late = a;
        a.finished();
        return nullptr;
    }, progress);
    retired();

    // A failed launch superseded by a new selection must not reach the window's failure handler.
    reads.start({"old"}, handlers, progress, [&](ReadAnswers) -> std::shared_ptr<VideoReads> {
        reads.start({"new"}, handlers, progress, [&](ReadAnswers next) {
            late = std::move(next);
            return nullptr;
        }, progress);
        throw std::runtime_error("old worker rejected");
    }, progress);
    EXPECT_EQ(reads.pending_reference(), "new");
    late.finished();
    EXPECT_TRUE(reads.empty());
}

TEST(ReadBatches, SettlingBeforeTheLastProbeDiscardsLateDetailsButAllowsRates) {
    ReadBatches reads;
    ReadAnswers callbacks;
    QStringList received;
    int rates = 0;
    reads.start({"first", "second"},
                {.probed = [&](Probed&& video) { received.append(video.path); },
                 .rate_estimated = [&](const RateEstimated&) { ++rates; }},
                [] {}, [&](ReadAnswers actions) {
                    callbacks = std::move(actions);
                    return nullptr;
                });
    callbacks.probed({"first", {}, {}});
    ASSERT_TRUE(reads.pending("second"));
    callbacks.lane_probed();
    EXPECT_FALSE(reads.reading());
    EXPECT_EQ(reads.unread_count(), 0);
    callbacks.probed({"second", {}, {}});
    callbacks.rate_estimated({});
    callbacks.finished();
    EXPECT_TRUE(reads.empty());
    EXPECT_EQ(received, QStringList{"first"});
    EXPECT_EQ(rates, 1);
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

TEST_F(WindowAskingTest, SavingAComparisonNamesTheOmittedVideoAndKeepsTheOthersOptions) {
    const test::Folder folder;
    const auto file = folder / "videos.comparison.json";
    const auto keep = folder / "keep.mkv";
    uncheck_metrics(*add_psnr_row(folder / "skip.mkv"));
    add_psnr_row(keep)->options.n_subsample = 7;
    QString omitted;
    dialogs().inform = [&](const QString&, const QString& note) { omitted = note; };
    dialogs().save_file = [&](const QString&, const QString&, const QString&) {
        return QString::fromStdString(platform::path_text(file));
    };
    save_comparison();
    EXPECT_EQ(omitted, "No metrics checked:\nskip.mkv");
    const auto list = read_comparison_list(file, {});
    EXPECT_EQ(list.reference.filename(), "reference.mkv");
    ASSERT_EQ(list.entries.size(), 1U);
    EXPECT_EQ(list.entries.front().path, keep);
    EXPECT_EQ(list.entries.front().metrics, std::vector<std::string>{"psnr"});
    EXPECT_EQ(list.entries.front().options.n_subsample, 7);
}

TEST_F(WindowAskingTest, SelectingAPartialRunCannotExportAnotherVideosResults) {
    const test::Folder folder;
    dialogs().export_folder = [path = QString::fromStdString(platform::path_text(folder.path()))] { return path; };
    const auto export_selection = [] {
        QScopedValueRollback<std::vector<std::string>> items(settings().export_items, {"frames"});
        QScopedValueRollback<std::vector<std::string>> formats(settings().export_formats, {"json"});
        QScopedValueRollback<bool> zip(settings().export_zip, false);
        exports().export_videos(true);
        finish_exports();
    };

    score(add_psnr_row("a.mkv"));
    const auto b = add_psnr_row("b.mkv");
    score(b);
    b->completed_run->partial = true;
    select(1);
    const auto scope = exports().videos();
    EXPECT_FALSE(scope.selection_refused.isEmpty());
    EXPECT_EQ(scope.all, "All scored videos (1)");
    EXPECT_TRUE(exports().export_menu_rows().empty());
    export_selection();
    EXPECT_TRUE(std::filesystem::is_empty(folder.path()));

    score(b);  // Both are now complete. Exporting all would also write b.
    select(0);
    EXPECT_TRUE(exports().videos().selection_refused.isEmpty());
    EXPECT_EQ(exports().export_menu_rows(), std::vector<int>{0});
    export_selection();
    std::vector<std::filesystem::path> files;
    for (const auto& file : std::filesystem::directory_iterator(folder.path())) files.push_back(file.path());
    ASSERT_EQ(files, std::vector<std::filesystem::path>{folder / "a - frames.json"});
    const auto saved = nlohmann::json::parse(std::ifstream(files.front()));
    EXPECT_EQ(saved.at("test"), "a.mkv");
    EXPECT_EQ(saved.at("columns").at(4), "psnr");
    const auto& rows = saved.at("rows");
    ASSERT_EQ(rows.size(), 2U);
    EXPECT_EQ(rows.at(0).at(4), 40);
    EXPECT_EQ(rows.at(1).at(4), 41);
}

TEST_F(WindowAskingTest, SupplementalDisplayRepliesFollowTheDisplayAtLookupTime) {
    const test::SavedScores saved({"cvvdp"});
    saved.save("test.mkv");  // 8.75 JOD on the default display
    const auto row = add_row(saved.folder / "test.mkv");  // only PSNR is ticked
    CvvdpSettings other;
    other.display.width = 1920;
    row->cvvdp = other;
    other.resize_to_display = true;
    read_displays(saved, *row, other);
    EXPECT_TRUE(row->cvvdp_elsewhere.empty());  // Reply for the previous scaling choice.
    other.display.width = 1920.5;
    read_displays(saved, *row, other);
    EXPECT_EQ(row->cvvdp_elsewhere, (OtherCvvdpScores{{CvvdpSettings{}, 8.75}}));  // Same saved precision.
    row->cvvdp = {};
    read_displays(saved, *row, {});
    EXPECT_TRUE(row->cvvdp_elsewhere.empty());  // The saved score now belongs to this display.
}

TEST_F(WindowAskingTest, AReadingAfterSavedScoresKeepsTheScoredSize) {
    test::SavedScores saved({"psnr"});
    const auto row = add_row(saved.folder / "test.mkv");
    ASSERT_NO_FATAL_FAILURE(load_scored_size(saved, row));
    VideoInfo fresh = *row->video_info;
    fresh.start_offset = 0.375;
    read_again(row, fresh);
    ASSERT_TRUE(row->video_info);
    ASSERT_NE(row->completed_run, nullptr);
    const auto& result = row->completed_run->result;
    EXPECT_EQ(row->video_info->frame_size(), (std::pair{640, 360}));
    EXPECT_EQ(result.distorted_info.width, 640);
    EXPECT_EQ(result.distorted_info.height, 360);
    EXPECT_EQ(row->video_info->start_offset, 0.375);
    EXPECT_EQ(result.distorted_info.start_offset, 0.375);
    EXPECT_EQ(result.distorted_info.frame_size(), (std::pair{320, 180}));
    EXPECT_TRUE(result.has_metric("psnr"));
}

TEST_F(WindowAskingTest, VideoCompareTracksVariantsReorderAndRemoval) {
    add_row("C:/clips/a.mkv");
    score_on_another_display(0);
    sync_comparison();
    const auto labels = compared();
    ASSERT_EQ(labels.size(), 2);
    EXPECT_EQ(labels[0], "a");
    ASSERT_NE(labels[0], labels[1]);
    reorder({1, 0});
    sync_comparison();
    EXPECT_EQ(compared(), (QStringList{labels[1], labels[0]}));
    remove(0);
    finish_removal();
    EXPECT_EQ(compared(), QStringList{labels[0]});
}

TEST_F(WindowAskingTest, RecalculateTracksTheMenuRowAndRejectsStaleRequests) {
    const auto a = add_row("C:/clips/a.mkv");
    const auto b = add_row("C:/clips/b.mkv");
    score(a);
    score(b);
    recalculate(b, [] { reorder({1, 0}); });
    EXPECT_NE(a->completed_run, nullptr);
    EXPECT_EQ(b->completed_run, nullptr);
    EXPECT_TRUE(said().contains("Cleared 1 result"));
    recalculate(a, [] { run_came_and_went(); });
    EXPECT_NE(a->completed_run, nullptr);
    EXPECT_EQ(said(), nothing_said);
    recalculate(a, [] { another_reference("C:/clips/other_reference.mkv"); });
    EXPECT_EQ(reference(), "C:/clips/other_reference.mkv");
    EXPECT_EQ(said(), nothing_said);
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

TEST_F(WindowAskingTest, CancelingTheModelPickerRestoresTheSelectedVideosModelAndScores) {
    const auto a = add_row("C:/clips/a.mkv");
    const auto b = add_row("C:/clips/b.mkv");
    select(0);
    b->options.model_choice = uhd_model;
    score(b);
    const auto run = b->completed_run;
    const auto options = b->options;
    ASSERT_NE(a->options.model_choice, options.model_choice);
    select(1);
    ASSERT_EQ(shown_model(), uhd_model);

    int opened = 0;
    dialogs().open_file = [&](const QString&, const QString&) {
        ++opened;
        return QString{};
    };
    choose_custom_model();
    EXPECT_EQ(opened, 1);
    EXPECT_EQ(shown_model(), uhd_model);
    EXPECT_EQ(b->options, options);
    EXPECT_EQ(b->completed_run, run);
}

TEST_F(WindowAskingTest, AnEditOfARowThatWentChangesNoOther) {
    const auto a = add_row("C:/clips/a.mkv");
    const auto b = add_row("C:/clips/b.mkv");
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

TEST_F(WindowAskingTest, NothingAskedBeforeARunChangesItsVideos) {
    const test::Folder folder;
    const auto a = add_row("C:/clips/a.mkv");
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
        QCoreApplication::sendPostedEvents(window_, QEvent::MetaCall);
        EXPECT_EQ(said(), not_during_a_run_text());
        EXPECT_EQ(listed(), std::vector<std::string>{"a"});
        EXPECT_EQ(reference(), "C:/clips/reference.mkv");
        EXPECT_FALSE(reading_a_reference());
        EXPECT_EQ(a->options, options);
    }
    EXPECT_EQ(shown_model(), options.model_choice);
    EXPECT_TRUE(run_started());
}

TEST_F(WindowAskingTest, AnOwnPresetReplacedInARunSaysHowToUseIt) {
    const auto a = add_row("C:/clips/a.mkv");
    select(0);
    cvvdp_dialog() = [](CvvdpDisplayDialog& dialog) {
        dialog.name_edit->setText("Mine");
        dialog.width_spin->setValue(1000);
        dialog.finish("save_new");
        return dialog.result();
    };
    edit_display();
    ASSERT_EQ(a->cvvdp.display.width, 1000);
    save_display_during_run(*a, "Mine", "save", "To use it for these videos, choose it after the run.");
}

TEST_F(WindowAskingTest, ADisplayTypedBeforeARunIsStillSaved) {
    const auto a = add_row("C:/clips/a.mkv");
    select(0);
    save_display_during_run(*a, "Den", "save_new", "Saved the CVVDP preset \"Den\".");
}

TEST_F(WindowAskingTest, AVideoKeepsItsColourAsARunIsImportedInItsPlace) {
    add_row("C:/clips/a.mkv");
    add_row("C:/clips/b.mkv");
    sync_comparison();
    const QColor colour = colour_of("C:/clips/b.mkv");
    ASSERT_NE(colour, colour_of("C:/clips/a.mkv"));
    remove(0);
    finish_removal();
    dialogs().ask = [](const QString&, const QString&) { return true; };
    import_result(result_of(reference(), "C:/clips/b.mkv"));
    sync_comparison();
    EXPECT_TRUE(listed_with_scores("b"));
    EXPECT_EQ(colour_of("C:/clips/b.mkv"), colour);
}

TEST_F(WindowAskingTest, ConfirmingTheCurrentReferenceRetiresAnEarlierSelection) {
    const auto original = reference();
    const auto reading = start_reading_reference("C:/clips/other.mkv");
    ASSERT_TRUE(reading_a_reference());
    confirm_current_reference();
    reference_read(reading, "C:/clips/other.mkv");
    EXPECT_EQ(reference(), original);
}

TEST_F(WindowAskingTest, ReselectingKeepsRowsUntilTheReferenceFileChanges) {
    reread_reference(1);
    const auto row = add_row("C:/clips/test.mkv");
    score(row);
    const auto smaller = add_row("C:/clips/small.mkv");
    smaller->options.resample_test = ResampleTarget{320, "180p"};
    reread_reference(1);
    ASSERT_NE(place(smaller), -1);
    ASSERT_TRUE(row->completed_run);
    reread_reference(2);
    EXPECT_EQ(place(smaller), -1);
    EXPECT_FALSE(row->completed_run);
}

TEST_F(WindowAskingTest, AnImportedRunKeepsItsReferenceWhileAnotherIsRead) {
    QString question;
    dialogs().ask = [&question](const QString&, const QString& text) {
        question = text;
        return true;
    };
    const auto import_while_read = [&](const std::string& run_reference, const std::string& being_read) {
        SCOPED_TRACE(run_reference + " while " + being_read + " is read");
        const std::string name = std::filesystem::path(run_reference).stem().string();
        question.clear();
        const auto reading = start_reading_reference(being_read);
        import_result(result_of(run_reference, "C:/clips/" + name + "_imported.mkv"));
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

TEST_F(WindowAskingTest, MovedRunsUseCurrentPathsAndClearOnlyThePreviousReferencesOffsets) {
    const auto existing = add_row("C:/clips/listed.mkv");
    existing->options.set_compared_range({.start = 0, .end = 48, .unit = RangeUnit::frames});
    existing->given_range = existing->options.compared_range();
    existing->options.leads.test = 24;
    refresh_length_note();
    int asked = 0;
    dialogs().ask = [&](const QString&, const QString&) { ++asked; return true; };
    auto result = result_of("C:/clips/moved.mkv", "C:/clips/one.mkv");
    result.source_info.path = "C:/old place/moved.mkv";
    result.distorted_info.path = "C:/old place/one.mkv";
    import_result(result);
    EXPECT_EQ(asked, 1);
    EXPECT_EQ(reference(), "C:/clips/moved.mkv");
    const auto imported = row_of("C:/clips/one.mkv");
    ASSERT_NE(imported, nullptr);
    ASSERT_TRUE(imported->video_info);
    EXPECT_EQ(imported->video_info->path, imported->path);
    EXPECT_EQ(existing->options.leads.test, 0);
    EXPECT_TRUE(removed_note().contains("previous reference"));
    EXPECT_TRUE(removed_note_tip().endsWith("listed.mkv (Range: 0 - 47, Start offset: 0 / 24)"));
    result.distorted = result.distorted_info.path = "C:/clips/two.mkv";
    import_result(result);
    EXPECT_EQ(asked, 1);
    EXPECT_TRUE(listed_with_scores("one"));
    EXPECT_TRUE(listed_with_scores("two"));
}

TEST_F(WindowAskingTest, AnImportedRunIsTheKindOfRowItWasMadeFor) {
    const auto imported = [](const std::filesystem::path& name, const std::filesystem::path& file) {
        ComparisonResult result = result_of(reference(), name);
        result.distorted_info = window_clip(file);
        import_result(result);
        return row_of(name);
    };
    const auto other_way =
        imported("C:/clips/small [upscale-distorted-to-source].mkv", "C:/clips/small.mkv");
    ASSERT_NE(other_way, nullptr);
    EXPECT_TRUE(other_way->scale_direction_pinned);
    EXPECT_EQ(other_way->options.scale_direction, ScaleDirection::distorted_to_source);
    EXPECT_EQ(other_way->identity_path(), "C:/clips/small.mkv");

    const std::filesystem::path own = "C:/clips/film [CVVDP on TV].mkv";
    const auto plain = imported(own, own);
    ASSERT_NE(plain, nullptr);
    EXPECT_EQ(plain->media_path, std::nullopt);
    EXPECT_EQ(plain->cvvdp_display_of, std::nullopt);
}

TEST_F(WindowAskingTest, SavedCountsBelongToTheOriginalListedRow) {
    const auto scored = add_row("C:/clips/scored.mkv");
    score(scored);
    const auto saved = scored->completed_run;
    saved->result.frames_short = FramesShort{2, 3};

    start_counting(scored);
    cancel_counting();
    join_run();
    EXPECT_EQ(scored->completed_run, saved);
    EXPECT_TRUE(saved->result.frames_short->to_count());

    start_counting(scored);
    counting_started();
    EXPECT_TRUE(status().startsWith("Counting frames for 1 already-scored video"));
    counted();
    join_run();
    const auto updated = scored->completed_run;
    ASSERT_NE(updated, saved);
    ASSERT_TRUE(updated->result.frames_short);
    EXPECT_EQ(updated->result.frames_short->source_frames, 2);
    EXPECT_EQ(updated->result.frames_short->test_frames, 3);
    EXPECT_EQ(updated->result.scored_bit_rate, 850000);
    EXPECT_TRUE(saved->result.frames_short->to_count());

    scored->completed_run = saved;
    start_counting(scored);
    remove(place(scored));
    ASSERT_EQ(place(scored), -1);
    counted();
    join_run();
    EXPECT_EQ(scored->completed_run, saved);
    EXPECT_TRUE(saved->result.frames_short->to_count());
}

TEST_F(WindowAskingTest, WhatWaitsForARunIsDoneAtItsEnd) {
    const auto a = add_row("C:/clips/a.mkv");
    read_again(a, video_with_film_grain("C:/clips/a.mkv"));
    const auto scored = add_row("C:/clips/scored.mkv");
    score(scored);
    const auto before = status();
    said();  // Clear the previous notice.
    start_counting(scored);
    cancel_counting(true);
    join_run();
    EXPECT_EQ(status(), before);
    EXPECT_EQ(said(), nothing_said);

    // A count started while a video was read does not bring "Reading..." back once the reading has ended.
    const auto reading = start_reading_reference("C:/clips/reference.mkv");
    start_counting(scored);
    reading.lane_probed();
    reading.finished();
    cancel_counting();
    join_run();
    EXPECT_EQ(status(), "");
    said();

    show_remux_check();
    ASSERT_EQ(status(), "Checking remux");
    start_counting(scored);
    cancel_counting();
    join_run();
    EXPECT_EQ(status(), "");
    said();

    start_counting(scored);
    choose_film_grain_default("without");
    EXPECT_EQ(a->video_info->with_film_grain, std::nullopt);
    open_without("C:/clips/unreadable.mkv");
    QString left_out;
    dialogs().inform = [&left_out](const QString&, const QString& text) {
        left_out = text;
        EXPECT_FALSE(run_started());
    };
    join_run();
    EXPECT_EQ(said(), "All scores were already calculated.");
    EXPECT_EQ(a->video_info->with_film_grain, std::optional(false));
    // Deliver the deferred omission notice without repainting the entire window.
    QCoreApplication::sendPostedEvents(window_, QEvent::MetaCall);
    EXPECT_TRUE(left_out.contains("unreadable.mkv"));
}

TEST_F(WindowAskingTest, TheRunSummarySurvivesARemuxCheckUntilTheSelectionChanges) {
    const auto row = add_row("C:/clips/a.mkv");
    start_run();
    finish_run();
    check_summary();
    const auto summary = status();
    ASSERT_FALSE(summary.isEmpty());
    show_remux_check();
    EXPECT_EQ(status(), "Checking remux");
    finish_remux_check();
    EXPECT_EQ(status(), summary);
    check(row, false);
    check_summary();
    EXPECT_TRUE(status().isEmpty());
}

TEST_F(WindowAskingTest, CalculateTakesTheVideosCheckedAsItWasClicked) {
    add_row("C:/clips/a.mkv");
    const auto b = add_row("C:/clips/b.mkv");
    const auto c = add_row("C:/clips/c.mkv");
    check(c, false);
    read_again(b, video_with_film_grain("C:/clips/b.mkv"));
    dialogs().ask_film_grain = [](const QStringList&) {
        reorder({0, 2, 1});
        return std::optional(FilmGrainAnswer{false, false});
    };
    start_run();
    EXPECT_EQ(listed(), (std::vector<std::string>{"a", "c", "b"}));
    EXPECT_EQ(b->video_info->with_film_grain, std::optional(false));
    ASSERT_TRUE(run_started());
    EXPECT_EQ(run_videos(), (std::vector<std::string>{"a", "b"}));
}

}  // namespace vml::app
