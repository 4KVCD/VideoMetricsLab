// Save/open comparison list files (.comparison.json, docs/COMPARISON_LIST.md),
// interoperable with `vml-cli compare --save-list` and `--list`.
#include "comparison_file_controller.h"

#include <QFileInfo>
#include <QStringList>
#include <QTimer>
#include <set>
#include <string>

#include "i18n.h"
#include "main_window.h"
#include "metric_order.h"
#include "options_controller.h"
#include "run_controller.h"
#include "vml/comparison_list_file.h"
#include "window_helpers.h"

namespace vml::app {

namespace {

QString comparison_file_filter() { return app::tr("Comparison files (*.comparison.json)"); }

// Matches the standard extension used by Save comparison (CLI --save-list
// files with arbitrary names can still be opened via Open comparison).
bool is_comparison_file(const std::filesystem::path& path) {
    return name_of(path).endsWith(QStringLiteral(".comparison.json"), Qt::CaseInsensitive);
}

// Joins basenames with newlines for summary notices.
QString names_of(const std::vector<std::filesystem::path>& paths) {
    QStringList names;
    for (const std::filesystem::path& path : paths) {
        names << name_of(path);
    }
    return names.join('\n');
}

// Formats reasons why entries were excluded by prepare_list_for_saving(), or empty if none.
QString left_out_note(const LeftOutOfList& left_out) {
    QStringList parts;
    const auto add = [&parts](const QString& why, const std::vector<std::filesystem::path>& paths) {
        if (!paths.empty()) {
            parts << why + "\n" + names_of(paths);
        }
    };
    add(app::tr("No metrics checked:"), left_out.without_metrics);
    add(app::tr("Added from a video that is no longer in the list:"), left_out.without_original);
    add(app::tr("Imported from a run file, and not something the command line can compare again:"),
        left_out.read_otherwise);
    return parts.join("\n\n");
}

// Builds the confirmation prompt before replacing the current list, or empty if already empty.
QString replace_question(bool has_reference, long long videos) {
    if (has_reference && videos == 0) {
        return app::tr("Replace the reference with the comparison's?");
    }
    if (!has_reference && videos > 0) {
        return ntr("Replace the {count} video with the comparison's?",
                   "Replace the {count} videos with the comparison's?", videos);
    }
    if (has_reference) {
        return ntr("Replace the reference and the {count} video with the comparison's?",
                   "Replace the reference and the {count} videos with the comparison's?", videos);
    }
    return {};
}

// Returns hidden parent metrics requested by `list` (mapping plane keys to their parent metric).
std::set<std::string> asked_hidden(const ComparisonList& list, const std::set<std::string>& hidden) {
    std::set<std::string> asked;
    for (const ComparisonEntry& entry : list.entries) {
        for (const std::string& key : entry.metrics) {
            std::string parent(scored_by(key));
            if (hidden.contains(parent)) asked.insert(std::move(parent));
        }
    }
    return asked;
}

}  // namespace

std::vector<int> listed_order(const ComparisonList& list,
                              const std::function<std::optional<int>(const std::filesystem::path&)>& row_of,
                              int row_count) {
    std::vector<int> order;
    std::vector<bool> placed(static_cast<std::size_t>(row_count), false);
    for (const ComparisonEntry& entry : list.entries) {
        if (const std::optional<int> row = row_of(entry.path); row && !placed[static_cast<std::size_t>(*row)]) {
            order.push_back(*row);
            placed[static_cast<std::size_t>(*row)] = true;
        }
    }
    for (int row = 0; row < row_count; ++row) {
        if (!placed[static_cast<std::size_t>(row)]) {
            order.push_back(row);
        }
    }
    return order;
}

ComparisonList ComparisonFileController::list_of_rows() const {
    ComparisonList list;
    list.reference = window_.rows_.reference()->path;
    list.reference_film_grain = window_.rows_.reference()->with_film_grain;
    for (const std::shared_ptr<RowData>& row_data : window_.rows_) {
        ComparisonEntry entry = OptionsController::entry_of(*row_data);
        // Exclude hidden metrics (even if ticked in RowData) so the CLI calculates
        // the same set of metrics the GUI would.
        std::erase_if(entry.metrics, [this](const std::string& key) { return !window_.metrics_.metric_shown(key); });
        list.entries.push_back(std::move(entry));
    }
    make_paths_absolute(list);
    return list;
}

void ComparisonFileController::save() {
    if (!window_.rows_.reference() || window_.rows_.empty()) {
        window_.dialogs_.inform(app::tr("Nothing to save"),
                                app::tr("A comparison needs a reference and at least one test video."));
        return;
    }
    // Wait until probing finishes so each video's film-grain choice is known and saved.
    if (window_.reading_reference() || window_.reading_videos()) {
        window_.dialogs_.inform(app::tr("Videos are still being read"),
                                app::tr("Save the comparison once they are read: each video's film grain choice is "
                                        "saved with it."));
        return;
    }
    ComparisonList list = list_of_rows();
    PreparedList prepared;
    try {
        prepared = prepare_list_for_saving(list);
    } catch (const ComparisonListError& error) {
        window_.notify_failed(app::tr("The comparison was not saved"), tr_message(QString::fromStdString(error.what())));
        return;
    }
    if (list.entries.empty()) {
        window_.dialogs_.inform(app::tr("Nothing to save"), left_out_note(prepared.omitted));
        return;
    }
    const QString chosen = window_.dialogs_.save_file(
        app::tr("Save comparison"),
        suggested_file_name(QFileInfo(name_of(list.reference)).completeBaseName(), ".comparison.json"),
        comparison_file_filter());
    if (chosen.isEmpty()) {
        return;
    }
    try {
        write_comparison_list(path_of(chosen), prepared.text);
    } catch (const ComparisonListError& error) {
        window_.notify_failed(app::tr("Not saved: {file}", {{"file", name_of(path_of(chosen))}}),
                              tr_message(QString::fromStdString(error.what())));
        return;
    }
    if (const QString note = left_out_note(prepared.omitted); !note.isEmpty()) {
        window_.dialogs_.inform(app::tr("Saved without some videos"), note);
    }
}

std::vector<std::filesystem::path> ComparisonFileController::videos_of_drop(const QStringList& paths) {
    // Open a single dropped .comparison.json directly; reject comparison files
    // mixed with videos (ambiguous whether to replace or append).
    std::vector<std::filesystem::path> videos;
    std::vector<std::filesystem::path> comparisons;
    for (const QString& path : paths) {
        (is_comparison_file(path_of(path)) ? comparisons : videos).push_back(path_of(path));
    }
    if (comparisons.size() == 1 && videos.empty()) {
        open(comparisons.front());
    } else if (!comparisons.empty()) {
        window_.dialogs_.inform(app::tr("Comparison files not opened"),
                                app::tr("A comparison file opens when it is dropped alone.") + "\n\n" +
                                    names_of(comparisons));
        if (window_.reject_edit_during_run()) {
            return {};
        }
    }
    return videos;
}

void ComparisonFileController::open() {
    // Allow "All files" since `vml-cli --save-list` can write arbitrary filenames.
    const QString chosen =
        window_.dialogs_.open_file(app::tr("Open comparison"), comparison_file_filter() + ";;" + app::tr("All files (*)"));
    if (!chosen.isEmpty() && !window_.reject_edit_during_run()) {
        open(path_of(chosen));
    }
}

void ComparisonFileController::open(const std::filesystem::path& file) {
    // Inherit machine-local execution defaults (threads, GPUs, decoders) from default_options_.
    ComparisonList list;
    try {
        list = read_comparison_list(file, window_.default_options_);
    } catch (const ComparisonListError& error) {
        window_.notify_failed(app::tr("Not opened: {file}", {{"file", name_of(file)}}),
                              tr_message(QString::fromStdString(error.what())));
        return;
    }
    if (const QString replaced = replace_question(window_.rows_.reference().has_value() || window_.reading_reference(),
                                                  static_cast<long long>(window_.rows_.size()));
        !replaced.isEmpty() && !window_.ask_to_change(app::tr("Open comparison"), replaced)) {
        return;
    }
    window_.remove_all_rows();
    window_.set_reference(std::nullopt, MainWindow::ReferenceFrom::start_over);
    show_metrics_of(list);  // Reveal hidden metrics before rows exist to avoid redundant redraws/lookups.
    window_.choose_source(list.reference);
    // Install the listed settings before the first probe or saved-score request for a test.
    OpeningList opening{std::move(list), {}};
    std::vector<std::filesystem::path> videos;
    for (const auto& entry : opening.list.entries) {
        if (entry.media_path) continue;
        if (window_.rows_.index_of(entry.path)) {
            opening.not_added.push_back(entry.path);
            continue;
        }
        auto item_row = OptionsController::row_from_entry(entry);
        item_row->given_range = entry.options.compared_range();
        item_row->paired_with = {.path = opening.list.reference, .fps = 0.0};
        item_row->film_grain_from_list = entry.with_film_grain;
        item_row->analysis_status = RowState::reading;
        window_.add_table_row(std::move(item_row));
        videos.push_back(entry.path);
    }
    opening_list_ = std::move(opening);
    window_.read_added_videos(videos);
    add_listed_variants();  // A resolution-only list has no test probes to finish.
    window_.options_controller_->on_table_selection_changed();  // Sync Options panel to the selected row.
}

void ComparisonFileController::show_metrics_of(const ComparisonList& list) {
    // Unhide any hidden metrics (e.g. Specialized metrics) requested by the list
    // so the GUI calculates the same metrics as `vml-cli compare --list`.
    const std::set<std::string> asked = asked_hidden(list, window_.hidden_metrics_);
    if (asked.empty()) return;
    auto shown = window_.metrics_.visible_metric_keys();
    shown.insert(asked.begin(), asked.end());
    QStringList names;
    for (const auto* metric : shown_metrics()) {
        if (asked.contains(std::string(metric->key))) names << qt_text(metric->label);
    }
    window_.on_metrics_shown_changed(shown);
    window_.notify_info(
        app::tr("Showing metrics requested by the comparison file: {metrics}", {{"metrics", names.join(", ")}}));
}

void ComparisonFileController::add_listed_variants() {
    // Deferred second stage of open(): once probing finishes (and no
    // run is active), add variant/resample rows and reorder rows to match the file.
    if (!opening_list_ || !window_.rows_.reference() || window_.reading_reference() || window_.reading_videos() ||
        window_.run_controller_->active()) {
        return;
    }
    OpeningList opening = std::move(*opening_list_);
    opening_list_.reset();
    std::vector<std::filesystem::path> added_paths;
    for (const ComparisonEntry& entry : opening.list.entries) {
        if (!entry.media_path) {
            continue;
        }
        if (window_.rows_.index_of(entry.path)) {
            opening.not_added.push_back(entry.path);
            continue;
        }
        if (entry.options.resample_test) {
            window_.add_resample_row(entry, true);
            added_paths.push_back(entry.path);
            continue;
        }
        // Locate the parent row this variant derives from (CVVDP display, film-grain twin, or opposite scale).
        const std::filesystem::path& of = entry.cvvdp_display_of     ? *entry.cvvdp_display_of
                                          : entry.film_grain_twin_of ? *entry.film_grain_twin_of
                                                                     : *entry.media_path;
        const std::optional<int> row = window_.rows_.index_of(of);
        if (!row || !window_.rows_[static_cast<std::size_t>(*row)]->video_info) {
            opening.not_added.push_back(entry.path);  // Parent video failed to probe or was removed.
            continue;
        }
        const int added = window_.options_controller_->add_companion_row(*row, entry);
        added_paths.push_back(entry.path);
        if (const ComparedRange range = entry.options.compared_range(); !range.whole()) {
            window_.rows_[static_cast<std::size_t>(added)]->given_range = range;
        }
    }
    window_.videos_->reorder(listed_order(
        opening.list, [this](const std::filesystem::path& path) { return window_.rows_.index_of(path); },
        static_cast<int>(window_.rows_.size())));
    window_.options_controller_->finish_companions(added_paths);
    if (opening.not_added.empty()) {
        return;
    }
    // Defer the modal notice to the next tick (after any pending frame-rate prompts).
    QTimer::singleShot(0, &window_, [this, names = names_of(opening.not_added)] {
        window_.ask_new_frame_rates();
        if (window_.closing_) {
            return;
        }
        window_.dialogs_.inform(
            app::tr("Opened without some videos"),
            app::tr("Not added, as their video could not be read or is listed twice:") + "\n" + names);
    });
}

void ComparisonFileController::drop_pending_unless(const std::filesystem::path& reference) {
    if (opening_list_ && !same_path(reference, opening_list_->list.reference)) {
        opening_list_.reset();
    }
}

std::optional<bool> ComparisonFileController::pending_reference_film_grain(
    const std::filesystem::path& reference) const {
    return opening_list_ && same_path(reference, opening_list_->list.reference)
               ? opening_list_->list.reference_film_grain
               : std::nullopt;
}

}  // namespace vml::app
