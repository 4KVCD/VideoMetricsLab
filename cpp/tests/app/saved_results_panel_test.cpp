// Saved Results, with a disposable cache and the window's write queue.
#include <QFutureWatcher>
#include <QLayout>
#include <QLineEdit>
#include <QMenu>
#include <QPromise>
#include <QRadioButton>
#include <QScrollArea>
#include <QScrollBar>
#include <QSignalSpy>
#include <QTableWidget>
#include <QThread>
#include <QToolButton>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <memory>
#include <mutex>
#include <stdexcept>
#ifdef _WIN32
#include <share.h>
#endif

#include "dev_tools.h"
#include "fake_hosts.h"
#include "label_widgets.h"
#include "saved_audit_dialog.h"
#include "saved_results_panel.h"
#include "saved_scores.h"
#include "test_data.h"
#include "test_names.h"
#include "test_window.h"
#include "vml/csv_rows.h"
#include "vml/platform/system.h"
#include "vml/segment_presets.h"
#include "window_helpers.h"

namespace vml::app {
namespace fs = std::filesystem;
using Results = std::vector<LoadedSavedResult>;
using Export = SavedResultsPanel::Export;

static QStringList headings(const QTableWidget& table) {
    QStringList names;
    for (int c = 0; c < table.columnCount(); ++c) names << table.horizontalHeaderItem(c)->text();
    return names;
}

static QStringList labels(const QMenu& menu) {
    QStringList names;
    for (auto* action : menu.actions()) {
        if (!action->isSeparator()) names << action->text();
    }
    return names;
}

class SavedResultsPanelTest : public testing::Test {
protected:
    test::Folder folder;
    const fs::path cache = folder / "cache";
    Settings settings = Settings::load_from(folder / "missing.json");
    Dialogs dialogs = standard_dialogs(nullptr);
    FileWrites writes{test_session().writes()};
    FakeSavedResultsHost host;
    SavedResultsPanel panel{settings, dialogs, writes, host};
    QTableWidget& table = *panel.table();
    QSignalSpy deleted{&panel, &SavedResultsPanel::deleted};

    void SetUp() override {
        settings.cache_dir = cache.string();
        dialogs.message = [](const Message&) { return MessageAnswer{0, false}; };
    }
    void show(int width = 1200, int height = 800) {
        panel.resize(width, height);
        panel.show();
        panel.layout()->activate();
    }
    void select(std::vector<SavedComparison> list) {
        panel.show_list(std::move(list));
        table.selectRow(0);
    }
    // Hold the genuine worker's answer until the UI requests it, regardless
    // of whether file existence checks ran before or after the table was sorted.
    auto hold_references(QPromise<std::vector<bool>>& pending) {
        auto* check = panel.checking_;
        auto answer = check->future();
        pending.start();
        check->setFuture(pending.future());
        return answer;
    }
    // Inspect the rows built for the details panel, including the version marked as used.
    std::optional<fs::path> active_vmaf(const QString& expected_note = {}) {
        const auto selected = panel.visible_rows();
        EXPECT_EQ(selected.size(), 1u);
        if (selected.size() != 1) return {};
        const auto& saved = panel.comparison(selected.front());
        if (!panel.details_read_ || panel.details_read_->folder != saved.folder) return {};
        std::optional<fs::path> file;
        for (const auto& row : panel.detail_rows(saved)) {
            if (row.key == "vmaf" && row.used) {
                EXPECT_FALSE(file.has_value());
                EXPECT_EQ(row.note, expected_note);
                file = row.file;
            }
        }
        return file;
    }
    void wait_for_reads() {
        for (auto* read : panel.findChildren<QFutureWatcherBase*>()) read->waitForFinished();
        QCoreApplication::sendPostedEvents();
    }
    void drain() {
        ASSERT_TRUE(writes.wait_until_idle(std::chrono::seconds(30)));
        QCoreApplication::sendPostedEvents(&writes);
        EXPECT_EQ(deleted.size(), 1);
    }
    QPushButton* button(const QString& text) const { return button_saying(&panel, text); }
    auto picks() const { return panel.findChildren<QRadioButton*>("pick_vmaf"); }
    QString title() const { return panel.details_name_->full_text(); }
    void fail_delete() {
        panel.deleting_ = std::make_shared<ClearedResults>();
        panel.update_buttons();
        writes.submit("delete saved results", [] { throw std::runtime_error("no memory"); });
    }
    void expect_delete(bool enabled, bool locked = false) {
        auto* remove = button("Delete...");
        ASSERT_NE(remove, nullptr);
        EXPECT_EQ(remove->isEnabled(), enabled);
        EXPECT_EQ(!remove->toolTip().isEmpty(), locked);
        QMenu menu;
        panel.fill_context_menu(menu);
        ASSERT_FALSE(menu.isEmpty());
        auto* item = menu.actions().last();
        EXPECT_EQ(item->text(), "Delete...");
        EXPECT_EQ(item->isEnabled(), enabled);
        if (locked) {
            EXPECT_EQ(item->toolTip(), remove->toolTip());
        }
    }
    SavedComparison entry(const std::string& name, const std::string& reference = "s.mkv") {
        SavedComparison saved;
        saved.label = name;
        saved.folder = folder.write("cache/v2/" + name + "/context.json", "{}").parent_path();
        saved.source = folder / reference;
        saved.distorted = folder / name;
        return saved;
    }
};

// Keep the first VMAF score as a different version, dated a day earlier.
static std::vector<SavedComparison> versions(const test::Folder& folder, std::size_t expected = 1) {
    const auto cache = folder / "cache";
    const auto source = folder / "s.mkv", video = folder / "t.mkv";
    const auto first = test::comparison(source, video, {test::scores("vmaf", {90, 80})});
    const auto older = test::save(cache, first, "t") / "vmaf_0000000000000000.npz";
    // The first save has one archive. Build the index only after both versions exist.
    fs::path original;
    for (const auto& entry : fs::directory_iterator(older.parent_path())) {
        if (entry.path().extension() == ".npz") original = entry.path();
    }
    EXPECT_FALSE(original.empty());
    fs::rename(original, older);
    fs::last_write_time(older, fs::last_write_time(older) - std::chrono::hours(24));
    test::save(cache, test::comparison(source, video, {test::scores("vmaf", {70, 60}), test::scores("psnr", {40, 30})}), "t");
    auto list = list_saved_comparisons(cache);
    EXPECT_EQ(list.size(), expected);
    // The audit also stages a.mkv. Keep t.mkv first regardless of timestamps.
    std::ranges::sort(list, std::greater{}, &SavedComparison::distorted);
    EXPECT_EQ(list.at(0).distorted, video);
    EXPECT_EQ(list.at(0).scores.at(0).file, original);
    EXPECT_EQ(list.at(0).scores.at(1).file, older);
    return list;
}

TEST_F(SavedResultsPanelTest, FilmLengthNamesFitWithoutObscuringTheRow) {
    const auto path = [&](int i) { return folder.path() / platform::path_from_text(test_names::varied[i]); };
    const auto name = test_names::stem(test_names::varied[3]);
    test::save(cache, test::comparison(path(5), path(3), {test::scores("vmaf", {95, 60})}), name.toStdString());
    show(1280);
    panel.show_list(list_saved_comparisons(cache));
    QApplication::processEvents();
    ASSERT_EQ(table.rowCount(), 1);
    EXPECT_EQ(table.item(0, 0)->text(), name);
    EXPECT_EQ(table.item(0, 1)->text(), test_names::qtext(test_names::varied[5]));
    EXPECT_TRUE(test_names::row_shown_whole(table, 0));
}

TEST_F(SavedResultsPanelTest, SelectionReadsOnceAndUsesOnlyCurrentScores) {
    auto result = test::comparison(folder / "s.mp4", folder / "t.mp4",
                                   {test::scores("vmaf", {95, 60, 95}), test::scores("psnr", {40, 30, 40}),
                                    test::scores("xpsnr", {40, 30, 40})});
    // Whole-video JOD differs from the mean of the two timeline samples.
    const MetricProvenance gpu{"Vship/cvvdp", "Vship-fast", "gpu", "cvvdp-vship-gpu-v2", {}};
    result.metric_results.add(SequenceMetricResult{"cvvdp", 8.75, gpu, {0, 30}, {0, 1}, {8, 9}});
    result.source_info.pix_fmt = result.distorted_info.pix_fmt = "yuv420p10le";  // FFmpeg XPSNR is stale
    const auto saved = test::save(cache, result, "t");
    const auto list = list_saved_comparisons(cache);
    panel.show_list(list);
    ASSERT_EQ(table.rowCount(), 1);
    EXPECT_EQ(table.item(0, 0)->text(), "t");
    EXPECT_EQ(table.item(0, 1)->text(), "s.mp4");
    EXPECT_TRUE(table.item(0, 3)->text().contains("XPSNR"));
    EXPECT_TRUE(table.item(0, 3)->text().split(", ").contains("PSNR"));
    panel.filter()->setText("nothing like it");
    EXPECT_TRUE(table.isRowHidden(0));
    panel.filter()->setText("T.MP4");
    EXPECT_FALSE(table.isRowHidden(0));
    show(900, 700);
    const int height = table.height();
    const auto mentions = [&](const QString& phrase) {
        const auto all = panel.findChildren<QLabel*>();
        return std::ranges::count_if(all, [&](auto* label) { return label->text().contains(phrase); });
    };
    table.selectRow(0);
    EXPECT_EQ(mentions("Reading..."), 1);
    panel.wait_for_details();
    panel.layout()->activate();
    EXPECT_EQ(mentions("Reading..."), 0);
    EXPECT_EQ(mentions("out of date"), 1);
    EXPECT_GT(mentions("VMAF"), 0);
    EXPECT_EQ(table.height(), height);
    EXPECT_TRUE(active_vmaf());
    EXPECT_TRUE(picks().empty());
    auto* column = panel.findChild<QWidget*>("savedScoresColumn");
    ASSERT_NE(column, nullptr);
    EXPECT_LT(column->geometry().right(), table.geometry().left());
    panel.scores_settings_changed();
    panel.scores_settings_changed();
    const auto tile = [&](QString name, QString value, QString device) {
        SCOPED_TRACE(name.toStdString());
        const auto tiles = panel.findChildren<QWidget*>("tile_" + name);
        const auto scores = panel.findChildren<QLabel*>("score_" + name);
        ASSERT_EQ(tiles.size(), 1);
        ASSERT_EQ(scores.size(), 1);
        auto* score = scores.front();
        auto* made = tiles.front()->findChild<ElidedLabel*>("made_" + name);
        ASSERT_NE(made, nullptr);
        EXPECT_TRUE(tiles.front()->isAncestorOf(score));
        EXPECT_TRUE(tiles.front()->accessibleName().endsWith(value));
        EXPECT_EQ(score->text(), value);
        EXPECT_GT(score->font().pointSizeF(), made->font().pointSizeF());
        EXPECT_TRUE(made->toolTip().isEmpty());
        EXPECT_EQ(made->full_text(), device);
    };
    tile("vmaf", "83.33", "CPU");
    tile("psnr", "36.67", "CPU");
    tile("cvvdp", "8.750", "GPU");

    // Open must reuse the completed read even if the underlying files have vanished.
    for (const auto& score : list.front().scores) {
        ASSERT_TRUE(fs::remove(score.file));
    }
    const auto read = panel.selected_results();
    ASSERT_EQ(read.size(), 1U);
    EXPECT_EQ(read[0].label, "t");
    EXPECT_EQ(read[0].folder, saved);
    const auto& metrics = read[0].result->metric_results;
    ASSERT_TRUE(metrics.frame("vmaf"));
    EXPECT_EQ(metrics.frame("vmaf")->values, (std::vector<float>{95, 60, 95}));
    EXPECT_FALSE(metrics.frame("xpsnr"));
    ASSERT_NE(metrics.sequence("cvvdp"), nullptr);
    EXPECT_EQ(metrics.sequence("cvvdp")->values, (std::vector<float>{8, 9}));
}

static void expect_older_version(const Results& results) {
    ASSERT_EQ(results.size(), 1U);
    EXPECT_EQ(results.front().label, "t");
    ASSERT_TRUE(results.front().result);
    const auto* vmaf = results.front().result->metric_results.frame("vmaf");
    ASSERT_NE(vmaf, nullptr);
    EXPECT_EQ(vmaf->values, (std::vector<float>{90, 80}));
}

TEST_F(SavedResultsPanelTest, VersionChoicesInTabOrderAndSharedExportActions) {
    settings.saved_score_versions = "each";
    host.formats = {"csv"};
    select(versions(folder));
    show();
    panel.wait_for_details();
    QApplication::processEvents();
    ASSERT_EQ(picks().size(), 2);
    EXPECT_EQ(dev::tab_stops(&panel), (std::vector<QWidget*>{
        panel.filter(), button("Refresh"), panel.save_button(), &table, panel.details_button(),
        panel.findChild<QScrollArea*>(), picks()[0], picks()[1], button("Open in Metric Graphs"),
        button("Relocate files..."), button("Reports..."), button("Delete...")}));
    picks()[1]->click();
    QCoreApplication::sendPostedEvents(&panel);
    QMenu context, quick;
    panel.fill_context_menu(context);
    panel.save_button()->save_as(quick);
    using Grabs = std::vector<std::pair<QString, Export>>;
    const Grabs grabs{
        {"Results as JSON...", Export::results_json}, {"Results as CSV...", Export::results_csv},
        {"Per-frame scores as JSON...", Export::frames_json}, {"Per-frame scores as CSV...", Export::frames_csv},
        {"Score summary as JSON...", Export::score_summary_json}, {"Score summary as CSV...", Export::score_summary_csv},
        {"Graphs as ZIP...", Export::graphs}, {"Weak segments as JSON or CSV...", Export::segments},
        {"Run file (.metrics.json)...", Export::run_file}};
    const QString contents = "Export this video's results, graphs, worst frames and weak segments...";
    ASSERT_EQ(labels(context), (QStringList{"Open in Metric Graphs", contents} + labels(quick) + QStringList{"Delete..."}));
    QSignalSpy opened(&panel, &SavedResultsPanel::open_requested);
    emit table.cellDoubleClicked(0, 0);
    EXPECT_EQ(opened.size(), 1);
    context.actions().first()->trigger();
    EXPECT_EQ(opened.size(), 2);
    button("Open in Metric Graphs")->click();
    ASSERT_EQ(opened.size(), 3);
    for (const auto& request : opened) expect_older_version(request[0].value<Results>());
    QSignalSpy sent(&panel, &SavedResultsPanel::export_requested);
    Grabs dispatched;
    for (auto* action : quick.actions()) {
        if (action->isSeparator()) continue;
        SCOPED_TRACE(action->text().toStdString());
        action->trigger();
        wait_for_reads();
        ASSERT_EQ(sent.size(), 1);
        const auto request = sent.takeFirst();
        dispatched.emplace_back(action->text(), request[0].value<Export>());
        expect_older_version(request[1].value<Results>());
    }
    EXPECT_EQ(dispatched, grabs);
    ASSERT_TRUE(panel.save_button()->isEnabled());
    panel.save_button()->save();
    wait_for_reads();
    EXPECT_EQ(host.results_saved, 1);
    EXPECT_EQ(panel.segment_rule_choice(), "in-use");
    EXPECT_EQ(condition_texts(panel.segment_rules().conditions), settings.weak_segment_conditions);
    panel.pick_segment_rules("preset:animation");
    EXPECT_EQ(panel.segment_rule_choice(), "preset:animation");
    EXPECT_EQ(condition_texts(panel.segment_rules().conditions), condition_texts(segment_preset("animation")->rules.conditions));
    panel.pick_segment_rules("profile:removed");
    EXPECT_EQ(panel.segment_rule_choice(), "in-use");
    EXPECT_EQ(condition_texts(panel.segment_rules().conditions), settings.weak_segment_conditions);
}

TEST_F(SavedResultsPanelTest, FilteringDropsHiddenSelectionsAndUnlocksSingleReferenceExports) {
    for (const auto& [name, ref] : {std::pair{"first.mkv", "s.mkv"}, std::pair{"second.mkv", "other.mkv"}}) {
        test::save(cache, test::comparison(folder / ref, folder / name, {test::scores("vmaf", {95, 60})}), name);
    }
    auto list = list_saved_comparisons(cache);
    ASSERT_EQ(list.size(), 2U);
    for (auto& saved : list) saved.reference_found = false;
    panel.show_list(list);
    table.sortItems(0, Qt::AscendingOrder);
    table.selectRow(0);
    panel.wait_for_details();
    EXPECT_EQ(title(), "first.mkv");
    EXPECT_TRUE(button("Open in Metric Graphs")->isEnabled());
    panel.filter()->setText("second");
    EXPECT_TRUE(title().isEmpty());
    EXPECT_FALSE(button("Open in Metric Graphs")->isEnabled());
    EXPECT_FALSE(button("Delete...")->isEnabled());
    EXPECT_TRUE(panel.selected_results().empty());
    panel.filter()->clear();
    EXPECT_TRUE(table.selectionModel()->selectedRows().empty());
    table.selectAll();
    const auto check_exports = [&](bool enabled) {
        SCOPED_TRACE(enabled);
        QMenu menu;
        panel.add_export_items(menu);
        const auto actions = menu.actions();
        ASSERT_FALSE(actions.empty());
        auto* archive = actions.front();
        EXPECT_TRUE(archive->text().startsWith(enabled ? "Export this video's" : "Export the selected videos'"));
        EXPECT_EQ(archive->isEnabled(), enabled);
        for (const QString& name : QStringList{"Graphs as ZIP...", "Weak segments as JSON or CSV..."}) {
            const auto action = std::ranges::find(actions, name, &QAction::text);
            ASSERT_NE(action, actions.end()) << name.toStdString();
            EXPECT_EQ((*action)->isEnabled(), enabled) << name.toStdString();
            if (!enabled) {
                EXPECT_TRUE((*action)->toolTip().contains("one reference"));
            }
        }
        if (enabled) archive->trigger();
    };
    check_exports(false);
    panel.filter()->setText("second");
    panel.wait_for_details();
    EXPECT_EQ(table.selectionModel()->selectedRows().size(), 1);
    EXPECT_EQ(title(), "second.mkv");
    EXPECT_EQ(panel.selected_labels(), std::vector<QString>{"second.mkv"});
    QSignalSpy sent(&panel, &SavedResultsPanel::export_requested);
    check_exports(true);
    panel.filter()->setText("found");  // Hide both rows before delivering the export callback.
    wait_for_reads();
    ASSERT_EQ(sent.size(), 1);
    EXPECT_EQ(sent.front()[0].value<Export>(), Export::contents);
    const auto results = sent.front()[1].value<Results>();
    ASSERT_EQ(results.size(), 1U);
    EXPECT_EQ(results.front().label, "second.mkv");
    EXPECT_TRUE(table.isRowHidden(0));
    EXPECT_TRUE(table.isRowHidden(1));
    panel.filter()->setText("S.MKV");
    EXPECT_FALSE(table.isRowHidden(0));
}

TEST_F(SavedResultsPanelTest, BothDeleteActionsRespectActivePairsAndTheirCacheFolders) {
    const auto source = folder / "s.mp4", test_file = folder / "t.mp4", other = folder / "other.mp4";
    const auto saved = test::save(cache, test::comparison(source, test_file, {test::scores("vmaf", {95, 60})}), "t");
    select(list_saved_comparisons(cache));
    const auto elsewhere = saved.parent_path() / "another";
    const auto pair = [&](const fs::path& ref, const fs::path& file) {
        panel.set_run_active(true, {{source, other}, {ref, file}});
        panel.add_run_folders({elsewhere}, true);
        expect_delete(false, true);
    };
    pair(source, test_file);
    panel.delete_selected();
    EXPECT_TRUE(fs::exists(saved));
    pair(source, folder / "sub" / ".." / "t.mp4");
#ifdef _WIN32
    pair(folder / "S.MP4", folder / "T.MP4");
#endif
    panel.set_run_active(true, {{source, folder / "moved" / "t.mp4"}});
    expect_delete(false, true);
    panel.add_run_folders({elsewhere, saved.parent_path() / "." / saved.filename()}, true);
    expect_delete(false, true);
    panel.set_run_active(true, {{source, other}, {other, test_file}});
    expect_delete(false, true);
    panel.add_run_folders({elsewhere}, false);
    expect_delete(false, true);
    panel.add_run_folders({elsewhere}, true);
    expect_delete(true);
    panel.delete_selected();
    expect_delete(false);
    drain();
    EXPECT_TRUE(button("Delete...")->isEnabled() || table.rowCount() == 0);
    EXPECT_FALSE(fs::exists(saved));
    panel.set_run_active(false);
}

TEST_F(SavedResultsPanelTest, DeleteSnapshotsTheSelectionAndRechecksLocksAfterConfirmation) {
    const auto chosen = entry("first"), other = entry("second");
    select({chosen});
    dialogs.message = [&](const Message&) {
        panel.set_run_active(true);
        return MessageAnswer{0, false};
    };
    panel.delete_selected();
    expect_delete(false, true);
    EXPECT_TRUE(writes.idle());
    EXPECT_TRUE(deleted.empty());
    EXPECT_TRUE(fs::exists(chosen.folder));
    panel.set_run_active(false);
    panel.add_run_folders({chosen.folder}, true);  // late notification
    expect_delete(true);
    dialogs.message = [&](const Message&) {
        panel.show_list({other, chosen});
        return MessageAnswer{0, false};
    };
    panel.delete_selected();
    drain();
    EXPECT_FALSE(fs::exists(chosen.folder));
    EXPECT_TRUE(fs::exists(other.folder));
}

TEST_F(SavedResultsPanelTest, MissingReferencesAppearAfterListingAndBeforeDeleteConfirmation) {
    folder.write("here.mkv", "here");
    auto here = entry("a", "here.mkv"), gone = entry("b", "gone.mkv");
    here.reference_checked = gone.reference_checked = false;
    QSignalSpy checked(&panel, &SavedResultsPanel::references_checked);
    panel.show_list({gone, here});
    table.sortItems(0, Qt::AscendingOrder);
    const auto missing = [&](int row) { return table.item(row, 1)->text().contains("not found"); };
    if (checked.empty()) {
        EXPECT_FALSE(missing(1));
        wait_for_reads();
    }
    ASSERT_EQ(checked.size(), 1);
    EXPECT_FALSE(missing(0));
    EXPECT_TRUE(missing(1));

    int confirmations = 0;
    int waits = 0;
    dialogs.message = [&](const Message& message) {
        ++confirmations;
        EXPECT_EQ(waits, 1);
        EXPECT_EQ(checked.size(), 2);
        EXPECT_TRUE(message.text.contains("1 of them cannot be recalculated"));
        EXPECT_TRUE(message.text.contains("not found"));
        EXPECT_FALSE(missing(0));
        EXPECT_TRUE(missing(1));
        return MessageAnswer{1, false};
    };
    panel.show_list({gone, here});
    table.selectAll();
    QPromise<std::vector<bool>> pending;
    const auto answer = hold_references(pending);
    dialogs.wait_for_read = [&](QFutureWatcherBase& read, const char* operation) {
        ++waits;
        EXPECT_TRUE(read.isRunning());
        EXPECT_EQ(confirmations, 0);
        EXPECT_EQ(checked.size(), 1);
        EXPECT_FALSE(missing(1));
        pending.addResult(answer.result());
        pending.finish();
        wait_with_cursor(read, operation);
    };
    panel.delete_selected();
    ASSERT_EQ(waits, 1);  // Avoid waiting on an unreleased promise on failure.
    EXPECT_EQ(confirmations, 1);
    wait_for_reads();
    EXPECT_EQ(checked.size(), 2);
    EXPECT_TRUE(deleted.empty());
    EXPECT_TRUE(fs::exists(here.folder));
    EXPECT_TRUE(fs::exists(gone.folder));
}

TEST_F(SavedResultsPanelTest, DeleteRunsAfterPreviouslyQueuedSaves) {
    const auto saved = entry("first");
    select({saved});
    QMenu menu;
    panel.fill_context_menu(menu);
    ASSERT_FALSE(menu.isEmpty());
    auto* remove = menu.actions().last();
    ASSERT_EQ(remove->text(), "Delete...");
    ASSERT_TRUE(remove->isEnabled());
    struct Order {
        std::mutex gate;
        bool saved = false, deleted = false;
    };
    const auto order = std::make_shared<Order>();
    {
        const std::lock_guard hold(order->gate);  // Release on every exit, even if triggering Delete fails.
        writes.submit("save", [order, folder = saved.folder] {
            const std::lock_guard lock(order->gate);
            std::ofstream(folder / "vmaf_0.npz") << "score";
            order->saved = fs::exists(folder / "context.json") && fs::file_size(folder / "vmaf_0.npz") == 5;
        });
        remove->trigger();
        EXPECT_TRUE(fs::exists(saved.folder / "context.json"));
        writes.submit("after Delete", [order, folder = saved.folder] { order->deleted = !fs::exists(folder); });
    }
    ASSERT_NO_FATAL_FAILURE(drain());
    EXPECT_TRUE(order->saved);
    EXPECT_TRUE(order->deleted);
    EXPECT_FALSE(fs::exists(saved.folder));
}

TEST_F(SavedResultsPanelTest, AFailedDeleteCanBeRetried) {
    const auto saved = entry("first");
    select({saved});
    expect_delete(true);
    QSignalSpy failed(&writes, &FileWrites::write_failed);
    fail_delete();
    expect_delete(false);
    drain();
    EXPECT_EQ(failed.size(), 1);
    select({saved});
    expect_delete(true);
}

#ifdef _WIN32
TEST_F(SavedResultsPanelTest, AHeldFileLeavesItsComparisonIntact) {
    const auto saved = entry("first");
    const auto context = saved.folder / "context.json";
    select({saved});
    auto* held = _wfsopen(context.c_str(), L"rb", _SH_DENYNO);
    ASSERT_NE(held, nullptr);
    panel.delete_selected();
    drain();
    std::fclose(held);
    auto* note = panel.findChild<QLabel*>("savedDeleteNote");
    ASSERT_NE(note, nullptr);
    EXPECT_TRUE(note->text().endsWith("1 saved result could not be deleted: one of its files may be open."));
    EXPECT_TRUE(fs::exists(context));
}
#endif

TEST_F(SavedResultsPanelTest, ManyScoresFitThreePerRowWithoutMovingTheClickedRow) {
    auto many = entry("many");
    for (const auto& metric : metrics()) {
        if (metric.is_plane()) continue;
        const std::string key(metric.key);
        for (int i : {1, 2}) many.scores.push_back({many.folder / (key + std::to_string(i)), key, {}, 0});
    }
    std::vector<SavedComparison> list(40, many);
    for (int i = 0; i < 40; ++i) {
        list[i].label = std::to_string(i);
        list[i].folder /= list[i].label;
    }
    panel.show_list(std::move(list));
    show(900, 700);
    auto* scroll = table.verticalScrollBar();
    scroll->setValue(scroll->maximum());
    const int height = table.height(), scrolled = scroll->value();
    const int last = table.rowAt(table.viewport()->height() - 2);
    ASSERT_GE(last, 0);
    const auto click = table.visualItemRect(table.item(last, 0)).center();
    QTest::mouseClick(table.viewport(), Qt::LeftButton, {}, click);
    panel.wait_for_details();
    panel.layout()->activate();
    QApplication::processEvents();
    // The layout fixture lists two missing files per metric. The first remains visible with a warning.
    EXPECT_EQ(active_vmaf("can't be read"), many.folder / "vmaf1");
    EXPECT_EQ(table.height(), height);
    EXPECT_EQ(scroll->value(), scrolled);
    EXPECT_EQ(table.rowAt(click.y()), last);
    auto* first = panel.findChild<QWidget*>("tile_vmaf");
    ASSERT_NE(first, nullptr);
    EXPECT_LE(first->geometry().top(), 2);
    int count = 0;
    for (const auto& metric : metrics()) {
        if (metric.is_plane()) continue;
        auto* tile = panel.findChild<QWidget*>("tile_" + QString::fromStdString(std::string(metric.key)));
        ASSERT_NE(tile, nullptr) << metric.key;
        count += tile->geometry().top() == first->geometry().top();
    }
    EXPECT_EQ(count, SavedResultsPanel::tiles_a_row);
    for (auto* label : first->findChildren<QLabel*>()) {
        EXPECT_LE(label->sizeHint().width(), first->contentsRect().width());
    }
}

TEST_F(SavedResultsPanelTest, DetailsAndExportsUseThePickedVersion) {
    const auto list = versions(folder);
    const auto& files = list.front().scores;
    show();
    select(list);
    panel.wait_for_details();
    EXPECT_EQ(active_vmaf(), files.at(0).file);
    auto* badge = panel.findChild<QLabel*>("saved_vmaf");
    ASSERT_NE(badge, nullptr);
    EXPECT_EQ(badge->text(), "2 saved");
    EXPECT_EQ(panel.findChild<QLabel*>("saved_psnr"), nullptr);
    EXPECT_TRUE(picks().empty());
    EXPECT_TRUE(panel.details_button()->isEnabled());
    auto* details = panel.open_details();
    ASSERT_NE(details, nullptr);
    auto& rows = *details->table();
    ASSERT_EQ(rows.rowCount(), 3);
    ASSERT_EQ(headings(rows), (QStringList{"Metric", "Score", "Min", "Max", "Worst 1%", "Model or display",
                                           "Engine", "CPU or GPU", "Saved", "Used"}));
    EXPECT_EQ(rows.item(0, 0)->text().toStdString(), find_metric("vmaf")->short_label);
    EXPECT_EQ(rows.item(1, 0)->text(), "");
    EXPECT_EQ(rows.item(0, 2)->text(), "60.00");
    EXPECT_EQ(rows.item(0, 9)->text(), "\u25CF");
    EXPECT_EQ(rows.item(1, 9)->text(), "");
    emit rows.cellClicked(1, 0);
    EXPECT_EQ(rows.item(0, 9)->text(), "");
    EXPECT_EQ(rows.item(1, 9)->text(), "\u25CF");
    EXPECT_EQ(active_vmaf(), files.at(1).file);
    const auto read = panel.selected_results();
    ASSERT_NO_FATAL_FAILURE(expect_older_version(read));
    EXPECT_EQ(read.front().saved.at("vmaf"), files.at(1).saved);

    Results later;
    panel.load_selected([&](Results loaded) {
        EXPECT_EQ(QThread::currentThread(), QApplication::instance()->thread());
        EXPECT_EQ(QApplication::overrideCursor(), nullptr);
        later = std::move(loaded);
    });
    EXPECT_TRUE(later.empty());
    wait_for_reads();
    ASSERT_NO_FATAL_FAILURE(expect_older_version(later));
    EXPECT_EQ(later.front().saved, read.front().saved);
    details->close();

    settings.saved_score_versions = "each";
    panel.scores_settings_changed();
    ASSERT_EQ(picks().size(), 2);
    EXPECT_TRUE(picks()[1]->isChecked());
    picks()[0]->setChecked(true);
    EXPECT_EQ(active_vmaf(), files.at(0).file);
    QApplication::processEvents();
    ASSERT_EQ(picks().size(), 2);
    EXPECT_TRUE(picks()[0]->isChecked());
}

TEST_F(SavedResultsPanelTest, HeaderMenuAndSettingsKeepVisibilityAndWidths) {
    const auto file = folder / "settings.json";
    settings.saved_results_hidden_columns = {"reference", "size", "test"};
    settings.saved_results_column_widths = {310, 250, 140, 230, 90};
    ASSERT_EQ(settings.save_to(file), std::nullopt);
    const auto loaded = Settings::load_from(file);
    SavedResultsPanel restored(loaded, dialogs, writes, host);
    EXPECT_EQ(restored.hidden_columns(), (std::vector<std::string>{"reference", "size"}));
    EXPECT_EQ(restored.column_widths(), settings.saved_results_column_widths);
    EXPECT_FALSE(restored.table()->isColumnHidden(0));
    EXPECT_EQ(restored.table()->columnWidth(0), 310);
    EXPECT_EQ(restored.table()->columnWidth(2), 140);
    QMenu widths;
    restored.fill_column_menu(widths);
    widths.actions()[1]->trigger();
    EXPECT_FALSE(restored.table()->isColumnHidden(1));
    EXPECT_EQ(restored.table()->columnWidth(1), 250);
    widths.actions().last()->trigger();
    EXPECT_TRUE(restored.column_widths().empty());

    EXPECT_TRUE(panel.hidden_columns().empty());
    EXPECT_TRUE(panel.column_widths().empty());
    QSignalSpy changed(&panel, &SavedResultsPanel::columns_changed);
    QMenu menu;
    panel.fill_column_menu(menu);
    const auto columns = menu.actions();
    ASSERT_EQ(columns.size(), table.columnCount() + 2);
    for (int c = 0; c < table.columnCount(); ++c) {
        EXPECT_TRUE(columns[c]->isChecked());
        EXPECT_FALSE(table.isColumnHidden(c));
    }
    EXPECT_FALSE(columns[0]->isEnabled());
    columns[0]->trigger();
    EXPECT_FALSE(table.isColumnHidden(0));
    EXPECT_TRUE(changed.empty());
    columns[3]->trigger();
    EXPECT_TRUE(table.isColumnHidden(3));
    EXPECT_EQ(panel.hidden_columns(), std::vector<std::string>{"metrics"});
    EXPECT_EQ(changed.size(), 1);
    columns[3]->trigger();
    EXPECT_FALSE(table.isColumnHidden(3));
    EXPECT_TRUE(panel.hidden_columns().empty());
    EXPECT_EQ(changed.size(), 2);
}

static void expect_health_exports(const ExportOutcome& saved, const fs::path& output, const fs::path& gone) {
    const auto json_path = output / "Health Report.json";
    const auto csv_path = output / "Health Report.csv";
    ASSERT_TRUE(saved.error.isEmpty()) << saved.error.toStdString();
    EXPECT_EQ(saved.files, (QStringList{text_of(json_path), text_of(csv_path)}));
    const auto report = test::read_json(json_path);
    EXPECT_EQ(report.at("stopped"), false);
    EXPECT_FALSE(report.contains("card"));
    const auto& health = report.at("health");
    ASSERT_EQ(health.size(), 2U);
    const auto contents = platform::read_file(csv_path);
    ASSERT_TRUE(contents) << csv_path;
    const auto csv = csv_rows(*contents);
    ASSERT_EQ(csv.size(), 3U);
    const auto& header = csv.front().fields;
    ASSERT_GE(header.size(), 10U);
    EXPECT_EQ(header.at(1), "Test video");
    EXPECT_EQ(header.at(2), "Reference");
    EXPECT_EQ(header.at(8), "Reference file");
    EXPECT_EQ(header.at(9), "Test file");
    const auto source = gone.parent_path() / "s.mkv";
    for (std::size_t i = 0; i < 2; ++i) {
        const auto& entry = health.at(i);
        const auto& row = csv[i + 1].fields;
        const auto name = i == 0 ? "t.mkv" : "a.mkv";
        const auto state = i == 0 ? "here" : "gone";
        SCOPED_TRACE(name);
        ASSERT_EQ(row.size(), header.size());
        EXPECT_EQ(row.at(1), name);
        EXPECT_EQ(row.at(2), "s.mkv");
        EXPECT_EQ(row.at(8), "here");
        EXPECT_EQ(row.at(9), state);
        EXPECT_EQ(entry.at("test"), platform::path_text(i == 0 ? gone.parent_path() / "t.mkv" : gone));
        EXPECT_EQ(entry.at("reference"), platform::path_text(source));
        EXPECT_EQ(entry.at("reference_file"), "here");
        EXPECT_EQ(entry.at("test_file"), state);
        EXPECT_EQ(entry.at("lost"), false);
    }
}

TEST(SavedAuditDialogTest, ReportsShowHealthAndNewestScores) {
    const test::Folder folder;
    const Dialogs dialogs{};
    const auto output = folder / "exports";
    QuickSaves saves{[&] { return text_of(output); },
                     [] { return std::vector<std::string>{"json", "csv"}; }, {}};
    std::vector<ExportOutcome> told;
    const auto video = folder / "a.mkv";
    test::save(folder / "cache", test::comparison(folder / "s.mkv", video, {test::scores("vmaf", {90, 80})}), "a");
    auto list = versions(folder, 2);
    ASSERT_EQ(list.size(), 2U);
    ASSERT_EQ(list.back().distorted, video);
    ASSERT_TRUE(fs::remove(video));  // The test disappeared between listing and audit.
    SavedAuditDialog reports(nullptr, std::move(list), Settings{}, {}, dialogs, saves,
                             [&](const ExportOutcome& outcome) { told.push_back(outcome); });
    reports.wait_for_scan();
    auto* save = reports.save_button(AuditReport::health);
    EXPECT_EQ(save->text(), "Save health report");
    EXPECT_EQ(reports.save_button(AuditReport::card)->text(), "Save report card");
    ASSERT_TRUE(save->isEnabled());
    save->save();
    ASSERT_EQ(told.size(), 1U);
    expect_health_exports(told.front(), output, video);
    QMenu menu;
    save->save_as(menu);
    EXPECT_EQ(labels(menu), (QStringList{"Health Report as JSON...", "Health Report as CSV...",
                                         "Both reports as JSON...", "Both reports as CSV..."}));
    auto* card = reports.card_table();
    ASSERT_EQ(reports.health_table()->rowCount(), 2);
    ASSERT_EQ(card->rowCount(), 2);
    EXPECT_EQ(reports.health_table()->item(0, 8)->text(), "Here");
    const int vmaf = static_cast<int>(headings(*card).indexOf("VMAF v0.6.1"));
    ASSERT_GE(vmaf, 0);
    EXPECT_EQ(card->item(0, vmaf)->text(), "65.00");
    EXPECT_TRUE(reports.summary()->text().startsWith("2 saved results: "));
    EXPECT_FALSE(reports.audit().card.at(0).missing.empty());
    card->sortByColumn(1, Qt::AscendingOrder);  // a.mkv now precedes t.mkv
    reports.set_wanted({"vmaf", "psnr"});
    EXPECT_TRUE(reports.audit().card.at(0).missing.empty());
    const int missing = card->columnCount() - 2;
    EXPECT_EQ(card->item(0, 1)->text(), "a.mkv");
    EXPECT_EQ(card->item(0, missing)->text(), "PSNR");
    EXPECT_TRUE(card->item(1, missing)->text().isEmpty());
    card->sortByColumn(missing + 1, Qt::AscendingOrder);
    EXPECT_EQ(card->item(0, 1)->text(), "t.mkv");
    reports.set_wanted({"vmaf"});
    EXPECT_TRUE(reports.summary()->text().contains("0 missing metrics"));
}

}  // namespace vml::app
