// The files and settings kept while a dialog is open, and the snapshot queued for export.
#include <QCheckBox>
#include <QCoreApplication>
#include <QItemSelectionModel>
#include <QFile>
#include <QFileInfo>
#include <QJsonDocument>
#include <QJsonObject>
#include <QLineEdit>
#include <QMenu>
#include <QPushButton>
#include <QRadioButton>
#include <QStandardItemModel>
#include <QTableWidget>
#include <QTabWidget>
#include <QTemporaryDir>
#include <chrono>
#include <gtest/gtest.h>
#include <nlohmann/json.hpp>

#include "chart.h"
#include "exports.h"
#include "fake_hosts.h"
#include "file_writes.h"
#include "frame_controls.h"
#include "main_window.h"
#include "series_colors.h"
#include "quick_save.h"
#include "table_widgets.h"
#include "test_data.h"
#include "test_session.h"
#include "window_exports.h"
#include "vml/segment_presets.h"
#include "vml/segment_profiles.h"

namespace vml::app {
namespace {

TEST(SettingsTransfers, PortableExportIncludesPendingTextAndReportsUnwritableDestinations) {
    QTemporaryDir dir;
    ASSERT_TRUE(dir.isValid());
    QString path = dir.filePath("portable.json");
    Settings settings;
    FakeSettingsHost host;
    FileWrites writes(test_session().writes());
    Dialogs dialogs;
    int failures = 0;
    dialogs.message = [&](const Message& m) {
        EXPECT_EQ(m.kind, MessageKind::failure);
        ++failures;
        return MessageAnswer{};
    };
    dialogs.save_file = [&](auto, auto, auto) { return path; };
    dialogs.open_file = [&](auto, auto) { return path; };
    SettingsPanel panel(settings, writes, dialogs, host);
    panel.notify_title->setText("Watch the dusk");
    panel.ffmpeg_edit->setText(dir.path());
    panel.export_settings_file(SettingsExport::scrubbed);
    QFile file(path);
    ASSERT_TRUE(file.open(QIODevice::ReadOnly));
    const auto bytes = file.readAll();
    EXPECT_TRUE(bytes.contains("Watch the dusk"));
    EXPECT_FALSE(bytes.contains(QFileInfo(dir.path()).fileName().toUtf8()));
    file.close();
    path += "/not-a-folder.json";
    panel.export_settings_file(SettingsExport::complete);
    panel.import_file(true);
    EXPECT_EQ(failures, 2);
}

TEST(SettingsTransfers, KeepingBothProfilesAppliesTheChoiceToAllClashesWithoutRestart) {
    QTemporaryDir dir;
    ASSERT_TRUE(dir.isValid());
    const auto file = dir.filePath("profiles.json");
    Settings settings;
    FakeSettingsHost host;
    FileWrites writes(test_session().writes());
    Dialogs dialogs;
    dialogs.save_file = [&](auto, auto, auto) { return file; };
    dialogs.open_file = [&](auto, auto) { return file; };
    int questions = 0;
    dialogs.message = [&](const Message& m) {
        if (m.kind == MessageKind::question) {
            ++questions;
            EXPECT_FALSE(m.check.isEmpty());
        }
        EXPECT_NE(m.kind, MessageKind::failure);
        return MessageAnswer{1, true};
    };
    auto rule = segment_presets().front().rules;
    rule.min_frames = 17;
    for (const auto* name : {"Lake", "Hill"}) store_segment_profile(settings, name, rule);
    SettingsPanel panel(settings, writes, dialogs, host);
    panel.export_profiles_file(true);
    rule.min_frames = 29;
    for (const auto* name : {"Lake", "Hill"}) store_segment_profile(settings, name, rule);
    panel.import_file(true);
    EXPECT_EQ(questions, 1);
    EXPECT_TRUE(host.taken.empty());
    for (const std::string name : {"Lake", "Hill"}) {
        const auto local = segment_profile_named(settings, name);
        const auto extra = segment_profile_named(settings, name + " (2)");
        ASSERT_TRUE(local && extra);
        EXPECT_EQ(local->rules.min_frames, 29);
        EXPECT_EQ(extra->rules.min_frames, 17);
    }
}

std::shared_ptr<ComparisonResult> lineFor(const std::string& file, long long rate, float score) {
    auto result = std::make_shared<ComparisonResult>();
    result->source = "source.mov";
    result->source_info.path = result->source;
    result->distorted = file;
    result->distorted_info.path = file;
    result->distorted_info.bit_rate = rate;
    result->fps = 8;
    result->compared_frame_count = 32;
    FrameMetricResult samples;
    samples.key = "vmaf";
    samples.frame = {0, 8, 16, 24};
    samples.time = {0., 1., 2., 3.};
    samples.values = {score - 4, score + 4, score - 2, score + 2};
    result->metric_results.add(std::move(samples));
    return result;
}

class QueuedWindowExports : public testing::Test {
protected:
    QTemporaryDir root;
    Settings settings;
    Dialogs dialogs;
    RowsModel rows;
    FakeExports panelExports;
    FakeGraphHost graphHost;
    FakeBitrateHost bitrateHost;
    FakeSavedResultsHost savedHost;
    VideoColors colors;
    FileWrites writes{test_session().writes()};
    ExportIndicator status;
    GraphPanel graph{&colors, test_session().writes(), panelExports, graphHost};
    BitratePanel bitrate{&colors, test_session().work(), panelExports, bitrateHost};
    SavedResultsPanel saved{settings, dialogs, writes, savedHost};
    QTabWidget tabs;
    QStandardItemModel model{0, 1};
    FillColumnTable table{model, 0, {}};
    QPushButton button;
    std::vector<PendingBundle> bundles;
    Exports exports{{settings, dialogs, writes, status, [this](PendingBundle b) { bundles.push_back(std::move(b)); }}};
    WindowExports targets{{tabs, rows, settings, exports, dialogs, graph, saved, bitrate, tabs, table, button,
        [](const RowData& row, const std::vector<std::string>& failed) {
            return row.path != "retry.mp4" || failed == std::vector<std::string>{"ssim"};
        },
        [](const RowData&, const ComparisonResult&) { return std::shared_ptr<const RunFacts>{}; },
        [] { return MachineFacts{}; }, [] {}}};

    void SetUp() override {
        ASSERT_TRUE(root.isValid());
        dialogs.export_folder = [this] { return root.path(); };
        settings.export_items = {"graphs", "results", "frames"};
        settings.export_formats = {"json"};
        settings.export_zip = true;
        tabs.addTab(new QWidget, "&Videos");
        tabs.addTab(new QWidget, "&Graphs");
        while (tabs.count() <= tab_saved_results) tabs.addTab(new QWidget, "Saved");
        VideoInfo reference;
        reference.path = "source.mov";
        reference.fps = 8;
        rows.set_reference(reference);
    }

    RowData& scored(const std::string& file, const QString& label) {
        auto row = std::make_shared<RowData>();
        row->path = file;
        row->completed_run = std::make_shared<CompletedRun>();
        auto& run = row->completed_run;
        run->label = label;
        run->result = *lineFor(file, 125000, 84);
        model.insertRow(model.rowCount());
        rows.append(row);
        return *row;
    }
};

TEST_F(QueuedWindowExports, DeferredReportRetainsOriginalRowsWithGraphOnlyResultsAndNoDuplicateGraphLine) {
    auto& first = scored("day.mp4", "Day");
    const auto& run = first.completed_run;
    graph.add_run({std::shared_ptr<const ComparisonResult>(run, &run->result), "Day", run->graph_identity, {}});
    graph.add_run({lineFor("archive.mp4", 250000, 80), "Archive", "saved-only", {}});
    scored("night.mp4", "Night").completed_run->from_saved_scores = true;
    scored("partial.mp4", "Partial").completed_run->partial = true;
    settings.export_items = {"graphs", "score_summary", "frames"};
    targets.export_videos(false);
    ASSERT_EQ(bundles.size(), 1u);
    auto& pending = bundles.front();
    EXPECT_TRUE(pending.together);
    EXPECT_EQ(pending.output.folders.size(), 2u);
    ASSERT_TRUE(pending.prepare);
    rows.clear();
    settings.export_items = {"graphs", "results", "frames"};
    auto make = pending.prepare();
    const auto [files, frames] = make();
    ASSERT_EQ(files.size(), 1u);
    EXPECT_EQ(frames.size(), 2u);
    const auto document = nlohmann::json::parse(files.front().second);
    const auto& list = document.at("videos");
    ASSERT_EQ(list.size(), 3u);
    EXPECT_EQ(list.at(0).at("label"), "Day");
    EXPECT_EQ(list.at(1).at("label"), "Night");
    EXPECT_EQ(list.at(2).at("label"), "Archive");
}

TEST_F(QueuedWindowExports, ExplicitResultsKeepOnlySelectedCompletedVideosInTableOrder) {
    scored("a.mp4", "Morning");
    scored("b.mp4", "Noon");
    scored("c.mp4", "Evening");
    scored("d.mp4", "Night").completed_run->partial = true;
    // A selected partial run, an unselected complete run and a graph-only result are all excluded.
    graph.add_run({lineFor("archive.mp4", 250000, 80), "Archive", "saved-only", {}});
    for (int row : {3, 2, 0}) table.selectionModel()->select(model.index(row, 0), QItemSelectionModel::Select);
    dialogs.save_file = [&](const QString&, const QString& name, const QString&) { return root.filePath(name); };
    targets.export_rows_as(SavedResultsPanel::Export::results_json);
    targets.export_rows_as(SavedResultsPanel::Export::results_csv);
    ASSERT_TRUE(writes.wait_until_idle(std::chrono::seconds(10)));
    QCoreApplication::sendPostedEvents(&writes);
    QFile json(root.filePath("source - results.json"));
    ASSERT_TRUE(json.open(QIODevice::ReadOnly));
    const auto videos = nlohmann::json::parse(json.readAll().toStdString()).at("videos");
    ASSERT_EQ(videos.size(), 2u);
    EXPECT_EQ(videos.at(0).at("label"), "Morning");
    EXPECT_EQ(videos.at(1).at("label"), "Evening");
    QFile csv(root.filePath("source - results.csv"));
    ASSERT_TRUE(csv.open(QIODevice::ReadOnly));
    ASSERT_TRUE(csv.readLine().contains("label"));
    EXPECT_TRUE(csv.readLine().contains("Morning"));
    EXPECT_TRUE(csv.readLine().contains("Evening"));
    EXPECT_TRUE(csv.atEnd());
}

TEST_F(QueuedWindowExports, GraphOnlyResultsCanBeSavedWithoutAnyVideoRows) {
    graph.add_run({lineFor("archive.mp4", 250000, 80), "Archive", "saved-only", {}});
    bool offered = false;
    dialogs.save_file = [&](const QString&, const QString&, const QString&) {
        offered = true;
        return QString();  // Cancel at the destination dialog.
    };
    targets.export_rows();
    EXPECT_TRUE(offered);
    EXPECT_TRUE(bundles.empty());
}

TEST_F(QueuedWindowExports, AutomaticFolderExportIsQuietAndRejectsUnsettledOrRemovedRows) {
    const auto& row = scored("retry.mp4", "Second pass");
    settings.after_run_export = true;
    settings.after_run_place = "folder";
    settings.export_dir = root.path().toStdString();
    targets.export_automatically(row);
    EXPECT_TRUE(bundles.empty());
    const auto held = rows[0];
    held->metric_failures.emplace("ssim", "failed");
    targets.export_automatically(*held);
    rows.clear();
    targets.export_automatically(*held);
    ASSERT_EQ(bundles.size(), 1u);
    EXPECT_TRUE(bundles.front().automatic);
    EXPECT_TRUE(bundles.front().output.numbered);
    EXPECT_EQ(bundles.front().output.destination.parent_path(), std::filesystem::path(root.path().toStdWString()));
}

TEST_F(QueuedWindowExports, SavedVideosWithMatchingNamesKeepDistinctFoldersWithoutReports) {
    settings.export_items = {"graphs", "frames"};
    dialogs.save_file = [this](const QString&, const QString&, const QString&) { return root.filePath("saved.zip"); };
    targets.export_saved_results(SavedResultsPanel::Export::contents,
        {{lineFor("one/day.mp4", 250000, 92), "Day", "first", {}},
         {lineFor("two/day.mp4", 125000, 78), "Day", "second", {}}});
    ASSERT_EQ(bundles.size(), 1u);
    const auto& pending = bundles.front();
    EXPECT_FALSE(pending.prepare);
    ASSERT_EQ(pending.output.folders.size(), 2u);
    EXPECT_NE(pending.output.folders[0], pending.output.folders[1]);
}

TEST_F(QueuedWindowExports, MixedReferencesRefuseCombinedGraphsBeforePromptingForOutput) {
    auto day = lineFor("day.mp4", 250000, 92);
    auto night = lineFor("night.mp4", 125000, 78);
    night->source = "other.mov";
    dialogs.save_file = [](const QString&, const QString&, const QString&) {
        ADD_FAILURE() << "Mixed references must be rejected before choosing the archive";
        return QString();
    };
    targets.export_saved_results(SavedResultsPanel::Export::contents,
        {{day, "Day", "day-store", {}}, {night, "Night", "night-store", {}}});
    EXPECT_TRUE(status.failed());
    EXPECT_TRUE(bundles.empty());
}

}  // namespace
}  // namespace vml::app
