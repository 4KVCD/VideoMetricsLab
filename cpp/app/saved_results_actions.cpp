#include "saved_results_panel.h"

#include <QAction>
#include <QFutureWatcher>
#include <QLabel>
#include <QMenu>
#include <QPushButton>
#include <QTableWidget>
#include <QToolButton>

#include <algorithm>
#include <utility>

#include "i18n.h"
#include "relocate_dialog.h"
#include "results_export.h"
#include "saved_audit_dialog.h"
#include "saved_deletion.h"
#include "theme.h"
#include "widgets.h"
#include "window_helpers.h"
#include "vml/segment_presets.h"
#include "vml/segment_profiles.h"

namespace vml::app {

std::vector<QString> SavedResultsPanel::selected_labels() const {
    std::vector<QString> labels;
    for (const QModelIndex& row : ordered_rows()) {
        labels.push_back(qt_text(comparison(row).label));
    }
    return labels;
}

std::vector<std::pair<QString, QString>> SavedResultsPanel::segment_rule_choices() const {
    std::vector<std::pair<QString, QString>> choices;
    const auto [profiles, active] = selected_segment_profiles(settings_);
    const auto& in_use = profiles[active];
    choices.emplace_back(QStringLiteral("in-use"),
                         app::tr("Profile in use ({name})",
                                 {{"name", in_use.name.empty() ? app::tr("Default") : qt_text(in_use.name)}}));
    for (const auto& profile : profiles) {
        choices.emplace_back(QStringLiteral("profile:") + qt_text(profile.name),
                             app::tr("Profile: {name}",
                                     {{"name", profile.name.empty() ? app::tr("Default") : qt_text(profile.name)}}));
    }
    for (const SegmentPreset& preset : segment_presets()) {
        choices.emplace_back(QStringLiteral("preset:") + qt_text(std::string(preset.key)),
                             app::tr("Preset: {name}", {{"name", app::tr(preset.name)}}));
    }
    return choices;
}

void SavedResultsPanel::pick_segment_rules(const QString& choice) {
    rules_choice_ = choice;
}

SegmentRules SavedResultsPanel::segment_rules() const {
    // Resolve the selected preset/profile, falling back to the active profile if deleted.
    const std::string choice = rules_choice_.toStdString();
    if (choice.starts_with("preset:")) {
        if (const SegmentPreset* preset = segment_preset(choice.substr(7))) {
            return preset->rules;
        }
    } else if (choice.starts_with("profile:")) {
        auto profiles = segment_profiles(settings_);
        auto index = segment_profile_index(profiles, choice.substr(8));
        if (!index) index = segment_profile_index(profiles, settings_.weak_segment_profile);
        return std::move(profiles[index.value_or(0)].rules);
    }
    return segment_profile_in_use(settings_).rules;
}

namespace {

// Normalizes a path lexically (and case-folds on Windows) without touching the disk,
// so locked_by_run() stays fast even for large selections on network shares.
QString run_key(const std::filesystem::path& path) {
    QString text = text_of(path.lexically_normal().make_preferred());
#ifdef _WIN32
    text = text.toCaseFolded();
#endif
    return text;
}

// Composite key for a (reference, test) pair used by run_pairs_.
QString pair_key(const std::filesystem::path& reference, const std::filesystem::path& test) {
    return run_key(reference) + QLatin1Char('\n') + run_key(test);
}

}  // namespace

void SavedResultsPanel::set_run_active(
    bool active, const std::vector<std::pair<std::filesystem::path, std::filesystem::path>>& pairs) {
    run_active_ = active;
    run_pairs_.clear();
    run_folders_.clear();
    run_folders_known_ = false;
    if (active) {
        for (const auto& [reference, test] : pairs) {
            run_pairs_.insert(pair_key(reference, test));
        }
    }
    update_buttons();
}

void SavedResultsPanel::add_run_folders(const std::vector<std::filesystem::path>& folders, bool all) {
    if (!run_active_) {
        return;  // Ignore late notification arriving after the run ended
    }
    for (const std::filesystem::path& folder : folders) {
        run_folders_.insert(run_key(folder));
    }
    run_folders_known_ = run_folders_known_ || all;
    update_buttons();
}

void SavedResultsPanel::open_reports() {
    if (reports_) {
        reports_->raise();
        reports_->activateWindow();
        return;
    }
    // Pass a snapshot of the current listing; the audit dialog only reads files.
    reports_ = new SavedAuditDialog(window(), list_, settings_, segment_rules(), dialogs_, host_.quick_saves(),
                                    [this](const ExportOutcome& outcome) { host_.report_export(outcome); });
    reports_->setAttribute(Qt::WA_DeleteOnClose);
    reports_->show();
}

bool SavedResultsPanel::locked_by_run(const SavedComparison& saved) const {
    return folder_locked_by_run(saved.folder) ||
           (run_active_ && run_pairs_.contains(pair_key(saved.source, saved.distorted)));
}

bool SavedResultsPanel::folder_locked_by_run(const std::filesystem::path& folder) const {
    return run_active_ && (!run_folders_known_ || run_folders_.contains(run_key(folder)));
}

void SavedResultsPanel::relocate_files() {
    // Suggest parent folders of missing references, ordered by most affected results first.
    std::map<QString, int> missing;
    for (const SavedComparison& saved : list_) {
        if (saved.reference_checked && !saved.reference_found && !saved.source.empty()) {
            ++missing[text_of(saved.source.parent_path())];
        }
    }
    std::vector<std::pair<QString, int>> folders(missing.begin(), missing.end());
    std::stable_sort(folders.begin(), folders.end(), [](const auto& a, const auto& b) { return a.second > b.second; });
    QStringList suggested;
    for (const auto& [folder, count] : folders) {
        suggested << folder;
    }
    RelocateDialog dialog(this, base(), suggested,
                          [this](const std::filesystem::path& folder) {
                              if (!run_active_) {
                                  return false;  // Skip list scan when no run is active
                              }
                              // Fall back to folder-only lock check if the run created a folder after the last refresh.
                              const auto found = std::find_if(list_.begin(), list_.end(), [&folder](const auto& saved) {
                                  return saved.folder == folder;
                              });
                              return found != list_.end() ? locked_by_run(*found) : folder_locked_by_run(folder);
                          },
                          dialogs_.choose_folder);
    dialog.exec();
    if (dialog.rewritten() > 0) {
        refresh();
    }
}

QString SavedResultsPanel::save_issue(bool empty) const {
    if (empty) return app::tr("Select the results to save.");
    return host_.quick_formats().empty() ? no_format_text() : QString();
}

QString SavedResultsPanel::save_description(const QModelIndexList& rows) const {
    const QString what = rows.size() == 1
                             ? app::tr("the selected result ({name})",
                                       {{"name", text_of(comparison(rows.front()).distorted.filename())}})
                             : app::tr("the selected results ({count})",
                                       {{"count", static_cast<long long>(rows.size())}});
    return quick_save_tooltip(what, host_.quick_formats());
}

void SavedResultsPanel::update_buttons(const QModelIndexList& rows) {
    const bool locked = run_active_ && std::any_of(rows.begin(), rows.end(), [this](const QModelIndex& row) {
        return locked_by_run(comparison(row));
    });
    const QString issue = save_issue(rows.empty());
    const QString tip = issue.isEmpty() ? save_description(rows) : issue;
    open_button_->setEnabled(!rows.empty());
    save_button_->setEnabled(issue.isEmpty());
    save_button_->set_description(tip);
    delete_button_->setEnabled(!rows.empty() && !locked && !deleting_);
    delete_button_->setToolTip(locked ? app::tr("Locked while metrics are calculated: the run saves its "
                                                "scores there.")
                                      : QString());
}

void SavedResultsPanel::add_quick_grabs(QMenu& menu, bool enabled, const std::function<void(Export)>& chosen,
                                        const std::map<Export, QString>& refused) {
    menu.setToolTipsVisible(true);
    const auto add = [&menu, enabled, &chosen, &refused](const QString& text, Export kind) {
        QAction* action = menu.addAction(text);
        const auto why = refused.find(kind);
        action->setEnabled(enabled && why == refused.end());
        if (enabled && why != refused.end()) {
            action->setToolTip(why->second);
        }
        QObject::connect(action, &QAction::triggered, &menu, [chosen, kind] { chosen(kind); });
        return action;
    };
    add(app::tr("Results as JSON..."), Export::results_json);
    add(app::tr("Results as CSV..."), Export::results_csv);
    add(app::tr("Per-frame scores as JSON..."), Export::frames_json);
    add(app::tr("Per-frame scores as CSV..."), Export::frames_csv);
    add(app::tr("Score summary as JSON..."), Export::score_summary_json);
    add(app::tr("Score summary as CSV..."), Export::score_summary_csv);
    QAction* graphs = add(app::tr("Graphs as ZIP..."), Export::graphs);
    if (!enabled || !refused.contains(Export::graphs)) {  // Show contents tooltip when not refused
        graphs->setToolTip(app::tr("Exports PNG graphs for every metric per video, combined graphs when multiple "
                                   "videos share a reference, and bitrate graphs if the video files are still present."));
    }
    add(app::tr("Weak segments as JSON or CSV..."), Export::segments);
    menu.addSeparator();
    add(app::tr("Run file (.metrics.json)..."), Export::run_file);
}

void SavedResultsPanel::add_quick_items(QMenu& menu, ExportSelection selection) {
    // Add quick-grab items, disabling multi-reference-incompatible exports with an explanation.
    std::map<Export, QString> refused;
    if (selection.mixed) {
        refused[Export::graphs] = one_reference_text();
        refused[Export::segments] = one_reference_text();
    }
    add_quick_grabs(menu, selection.count != 0,
                    [this](Export kind) { export_selected(kind); }, refused);
}

void SavedResultsPanel::export_selected(Export kind) {
    load_selected(
        [this, kind](const std::vector<LoadedSavedResult>& results) { emit export_requested(kind, results); });
}

QString SavedResultsPanel::segment_rule_choice() const {
    for (const auto& [choice, text] : segment_rule_choices()) {
        if (choice == rules_choice_) {
            return choice;
        }
    }
    return QStringLiteral("in-use");  // Fall back if the previously chosen profile was deleted
}

void SavedResultsPanel::add_export_items(QMenu& menu, ExportSelection selection) {
    if (!selection.count) {
        return;
    }
    const std::vector<std::string> items = exported_items(settings_);
    const ExportScope scope = selection.count == 1 ? ExportScope::this_video : ExportScope::selected_videos;
    QAction* contents = menu.addAction(export_action_text(scope, items));
    const bool needs_one_reference = std::find(items.begin(), items.end(), "graphs") != items.end() ||
                                     std::find(items.begin(), items.end(), "weak_segments") != items.end();
    const bool refused = needs_one_reference && selection.mixed;
    contents->setEnabled(!export_contents(items).isEmpty() && !refused);
    if (refused) {
        menu.setToolTipsVisible(true);
        contents->setToolTip(one_reference_text());
    }
    connect(contents, &QAction::triggered, this, [this] { export_selected(Export::contents); });
    menu.addSeparator();
    add_quick_items(menu, selection);
}

SavedResultsPanel::ExportSelection SavedResultsPanel::export_selection() const {
    const auto rows = visible_rows();
    if (rows.size() < 2) return {rows.size(), false};
    const auto& source = comparison(rows.front()).source;
    const bool mixed = std::any_of(rows.begin() + 1, rows.end(), [this, &source](const QModelIndex& row) {
        return !same_path(comparison(row).source, source);
    });
    return {rows.size(), mixed};
}

void SavedResultsPanel::fill_context_menu(QMenu& menu) {
    // Mirror the main actions in context: Open in Metric Graphs, Export items, and Delete.
    const auto selection = export_selection();
    if (!selection.count) {
        return;
    }
    connect(menu.addAction(app::tr("Open in Metric Graphs")), &QAction::triggered, this,
            [this] { emit open_requested(selected_results()); });
    menu.addSeparator();
    add_export_items(menu, selection);
    menu.addSeparator();
    QAction* remove = menu.addAction(app::tr("Delete..."));
    remove->setEnabled(delete_button_->isEnabled());
    remove->setToolTip(delete_button_->toolTip());
    menu.setToolTipsVisible(true);
    connect(remove, &QAction::triggered, this, [this] { delete_selected(); });
}

void SavedResultsPanel::delete_selected() {
    // Copy selected entries because the confirmation dialog runs a nested event loop
    // during which a background refresh may replace list_.
    std::vector<SavedComparison> chosen;
    for (const QModelIndex& row : ordered_rows()) {
        chosen.push_back(comparison(row));
    }
    // Re-check lock status after the modal dialog in case a run started while it was open.
    const auto locked = [this, &chosen] {
        return deleting_ || std::any_of(chosen.begin(), chosen.end(),
                                        [this](const SavedComparison& saved) { return locked_by_run(saved); });
    };
    if (chosen.empty() || locked()) {
        return;
    }
    // Wait for any in-flight reference existence check so the confirmation accurately
    // reports how many selected results cannot be rescored.
    if (checking_->isRunning()) {
        dialogs_.wait_for_read(*checking_, "saved list's reference check");
    }
    show_references();
    // Index by folder to avoid O(N*M) lookup when thousands of rows are selected.
    std::map<std::filesystem::path, bool> found;
    for (const SavedComparison& listed : list_) {
        found.emplace(listed.folder, listed.reference_found);
    }
    for (SavedComparison& saved : chosen) {
        if (const auto same = found.find(saved.folder); same != found.end()) {
            saved.reference_found = same->second;
        }
    }
    // Show the shared danger confirmation dialog (saved_deletion.h).
    if (dialogs_.message(saved_deletion_message(saved_deletion(chosen, base()))).button != 0 || locked()) {
        return;
    }
    // Run deletion on FileWrites so it executes after any queued score writes (otherwise
    // a late write could recreate a deleted folder without context.json).
    deleting_ = std::make_shared<ClearedResults>();
    delete_note_->clear();
    update_buttons();
    file_writes_.submit(app::tr("delete saved results"),
                        [folder = base(), chosen = std::move(chosen), deleting = deleting_] {
                            *deleting = delete_and_count(folder, chosen);
                        });
}

void SavedResultsPanel::on_writes_idle() {
    // Wait until the entire write queue (including our delete) has drained.
    if (!deleting_ || !file_writes_.idle()) {
        return;
    }
    const int failed = static_cast<int>(deleting_->failed.size());
    deleting_.reset();
    update_buttons();
    if (failed > 0) {
        // Display partial-failure count inline next to Delete until the next Delete attempt.
        delete_note_->setText(QString::fromUtf8("\xE2\x9C\x95 ") + not_deleted_text(failed));
    }
    emit deleted();
    refresh();
}

}  // namespace vml::app
