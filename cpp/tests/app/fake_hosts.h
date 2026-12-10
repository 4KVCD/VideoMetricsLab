// Stand-ins for the window in the panels' tests: each answers what the test
// set in its fields, and keeps what it was told.
#pragma once

#include <QString>
#include <QStringList>
#include <gtest/gtest.h>

#include <filesystem>
#include <optional>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "bitrate_panel.h"
#include "export_panel.h"
#include "frame_compare_panel.h"
#include "graph_panel.h"
#include "panel_exports.h"
#include "saved_results_panel.h"
#include "settings_panel.h"

namespace vml::app {

struct FakeExports final : PanelExports {
    theme::ChartColours colours = theme::chart_colours(false);
    QuickSaves saves;  // no folder, no format, written at once
    std::vector<ExportOutcome> told;
    std::vector<std::pair<QString, QString>> failures;  // (line, details)
    bool failures_unexpected = false;                   // a failure said fails the test

    theme::ChartColours export_colours() const override { return colours; }
    void report_export(const ExportOutcome& outcome) override { told.push_back(outcome); }
    QuickSaves quick_saves() const override { return saves; }
    void notify_failed(const QString& line, const QString& details) override {
        EXPECT_FALSE(failures_unexpected) << line.toStdString() << ": " << details.toStdString();
        failures.emplace_back(line, details);
    }
};

struct FakeGraphHost final : GraphPanel::Host {
    std::vector<std::string> items;
    std::set<std::string> exportable;
    std::vector<std::string> rows;

    std::vector<std::string> export_items() const override { return items; }
    bool video_exportable(const std::string& identity) const override { return exportable.contains(identity); }
    std::vector<std::string> row_identities() const override { return rows; }
};

struct FakeBitrateHost final : BitratePanel::Host {
    std::string ffprobe_path = "ffprobe";
    std::filesystem::path store;  // none

    std::string ffprobe() const override { return ffprobe_path; }
    std::filesystem::path store_folder() const override { return store; }
};

struct FakeFrameCompareHost final : FrameComparePanel::Host {
    std::string ffmpeg_path = "ffmpeg";
    QString folder;  // none
    QString chosen;  // Save as...'s answer; empty: Cancel
    QString times_file;  // Load from file...'s answer; empty: Cancel

    std::string ffmpeg() const override { return ffmpeg_path; }
    QString export_folder() const override { return folder; }
    QString choose_folder() override { return chosen; }
    QString choose_times_file() override { return times_file; }
};

struct FakeSavedResultsHost final : SavedResultsPanel::Host {
    std::vector<std::string> formats;
    int results_saved = 0;
    int summaries_saved = 0;
    QuickSaves saves;  // no folder, no format, written at once
    std::vector<ExportOutcome> told;

    void save_results(const std::vector<LoadedSavedResult>& /*results*/) override { ++results_saved; }
    std::vector<std::string> quick_formats() const override { return formats; }
    void save_score_summary(const std::vector<LoadedSavedResult>& /*results*/) override { ++summaries_saved; }
    QuickSaves quick_saves() const override { return saves; }
    void report_export(const ExportOutcome& outcome) override { told.push_back(outcome); }
    // None: the newest, as Settings' rule without the Videos tab's check.
    bool videos_would_use(const SavedComparison& /*saved*/, const std::string& /*key*/,
                          const SavedScoreChoice& /*choice*/) override {
        return false;
    }
};

struct FakeSettingsHost final : SettingsPanel::Host {
    ToolsStatus status;
    QStringList said;
    std::vector<ExportOutcome> told;
    int saves = 0;  // edits handed to the window to save
    bool saved = true;  // false: a save fails
    std::set<std::string> taken;  // by an import

    ToolsStatus tools() const override { return status; }
    bool checking_tools() const override { return false; }
    void notify(const QString& text, ExportIndicator::Note /*kind*/, const QString& /*from*/) override { said << text; }
    void report_export(const ExportOutcome& outcome) override { told.push_back(outcome); }
    void save() override { ++saves; }
    void when_saved(std::function<void()> then) override {
        if (saved) {
            then();
        }
    }
    bool save_now(const std::set<std::string>& imported) override {
        ++saves;
        taken = imported;
        return saved;
    }
};

struct FakeExportPanelHost final : ExportPanel::Host {
    ExportPanel::Videos shown;
    std::vector<std::pair<QString, QString>> rules;
    QString rule;
    QString export_folder;
    int changes = 0;               // the ticks changed
    std::optional<bool> exported;  // Export, of the selection (true) or of all

    ExportPanel::Videos videos() const override { return shown; }
    std::vector<std::pair<QString, QString>> rule_choices() const override { return rules; }
    QString rule_choice() const override { return rule; }
    void pick_rules(const QString& choice) override { rule = choice; }
    QString folder() const override { return export_folder; }
    void change_folder() override {}
    void choices_changed() override { ++changes; }
    void export_videos(bool selection) override { exported = selection; }
};

}  // namespace vml::app
