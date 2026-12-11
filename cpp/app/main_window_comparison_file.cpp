// The Videos list as a comparison file (.comparison.json,
// docs/COMPARISON_LIST.md), the format of the command line's --save-list
// and --list: Save comparison writes the reference and the rows, so that
// `vml-cli compare --list` compares exactly them; Open comparison lists a
// file's again, the command line's too.
#include "main_window.h"

#include <QFileInfo>
#include <QStringList>
#include <QTimer>
#include <set>
#include <string>

#include "i18n.h"
#include "vml/comparison_list_file.h"
#include "window_helpers.h"

namespace vml::app {

namespace {

QString comparison_file_filter() { return app::tr("Comparison files (*.comparison.json)"); }

// Named as Save comparison names it: a file the command line's --save-list
// wrote under another name opens through Open comparison only.
bool is_comparison_file(const std::filesystem::path& path) {
    return name_of(path).endsWith(QStringLiteral(".comparison.json"), Qt::CaseInsensitive);
}

// `paths`' file names, one a line, for a note of what was left out.
QString names_of(const std::vector<std::filesystem::path>& paths) {
    QStringList names;
    for (const std::filesystem::path& path : paths) {
        names << name_of(path);
    }
    return names.join('\n');
}

// What prepare_list_for_saving left out, said by why: nothing where it
// left out nothing.
QString left_out_note(const LeftOutOfList& left_out) {
    QStringList parts;
    const auto add = [&parts](const QString& why, const std::vector<std::filesystem::path>& paths) {
        if (!paths.empty()) {
            parts << why + "\n" + names_of(paths);
        }
    };
    add(app::tr("No metrics ticked:"), left_out.without_metrics);
    add(app::tr("Added from a video that is no longer in the list:"), left_out.without_original);
    add(app::tr("Imported from a run file, and not something the command line can compare again:"),
        left_out.read_otherwise);
    return parts.join("\n\n");
}

// Open's question before it replaces what the list holds, naming only what
// is there: nothing where the list is empty.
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

// The metrics `list` asks for that `hidden` hides: a plane asks for its
// metric.
std::set<std::string> asked_hidden(const ComparisonList& list, const std::set<std::string>& hidden) {
    std::set<std::string> asked;
    for (const ComparisonEntry& entry : list.entries) {
        for (const std::string& key : entry.metrics) {
            const MetricDefinition& metric = metric_definition(key);
            if (std::string metric_key = metric.is_plane() ? std::string(metric.plane_of) : key;
                hidden.contains(metric_key)) {
                asked.insert(std::move(metric_key));
            }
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

ComparisonList MainWindow::list_of_rows() const {
    ComparisonList list;
    list.reference = rows_.reference()->path;
    list.reference_film_grain = rows_.reference()->with_film_grain;
    for (const std::shared_ptr<RowData>& row_data : rows_) {
        ComparisonEntry entry = entry_of(*row_data);
        // Not a hidden metric's tick, which the row keeps for when it is
        // shown again: the command line would calculate it, though the
        // window does not (the Specialized metrics are ticked and hidden at
        // first).
        std::erase_if(entry.metrics, [this](const std::string& key) { return !metrics_.metric_shown(key); });
        list.entries.push_back(std::move(entry));
    }
    make_paths_absolute(list);
    return list;
}

void MainWindow::on_save_comparison() {
    if (!rows_.reference() || rows_.empty()) {
        dialogs_.inform(app::tr("Nothing to save"),
                        app::tr("A comparison needs a reference and at least one test video."));
        return;
    }
    // A video not read yet has no film grain choice to save: the computer
    // that opens the file would make it with its own Settings.
    if (reading_reference() || reading_videos()) {
        dialogs_.inform(app::tr("Videos are still being read"),
                        app::tr("Save the comparison once they are read: each video's film grain choice is saved "
                                "with it."));
        return;
    }
    ComparisonList list = list_of_rows();
    LeftOutOfList left_out;
    try {
        left_out = prepare_list_for_saving(list);
    } catch (const ComparisonListError& error) {
        notify_failed(app::tr("The comparison was not saved"), tr_message(QString::fromStdString(error.what())));
        return;
    }
    if (list.entries.empty()) {
        dialogs_.inform(app::tr("Nothing to save"), left_out_note(left_out));
        return;
    }
    const QString chosen = dialogs_.save_file(
        app::tr("Save comparison"),
        suggested_file_name(QFileInfo(name_of(list.reference)).completeBaseName(), ".comparison.json"),
        comparison_file_filter());
    if (chosen.isEmpty()) {
        return;
    }
    try {
        write_comparison_list(path_of(chosen), list);
    } catch (const ComparisonListError& error) {
        notify_failed(app::tr("Not saved: {file}", {{"file", name_of(path_of(chosen))}}),
                      tr_message(QString::fromStdString(error.what())));
        return;
    }
    if (const QString note = left_out_note(left_out); !note.isEmpty()) {
        dialogs_.inform(app::tr("Saved without some videos"), note);
    }
}

std::vector<std::filesystem::path> MainWindow::videos_of_drop(const QStringList& paths) {
    // A comparison file dropped alone is opened; dropped with other files
    // it is left out of them with a note, as whether the drop meant to
    // replace the list or add to it is unclear.
    std::vector<std::filesystem::path> videos;
    std::vector<std::filesystem::path> comparisons;
    for (const QString& path : paths) {
        (is_comparison_file(path_of(path)) ? comparisons : videos).push_back(path_of(path));
    }
    if (comparisons.size() == 1 && videos.empty()) {
        open_comparison(comparisons.front());
    } else if (!comparisons.empty()) {
        dialogs_.inform(app::tr("Comparison files not opened"),
                        app::tr("A comparison file opens when it is dropped alone.") + "\n\n" + names_of(comparisons));
        if (too_late_to_change()) {
            return {};
        }
    }
    return videos;
}

void MainWindow::on_open_comparison() {
    // All files too: the command line's --save-list writes any name.
    const QString chosen =
        dialogs_.open_file(app::tr("Open comparison"), comparison_file_filter() + ";;" + app::tr("All files (*)"));
    if (!chosen.isEmpty() && !too_late_to_change()) {
        open_comparison(path_of(chosen));
    }
}

void MainWindow::open_comparison(const std::filesystem::path& file) {
    // Read with what a new row starts with: where and with what it runs
    // (threads, GPUs, decoders) is this computer's, not the file's.
    ComparisonList list;
    try {
        list = read_comparison_list(file, default_options_, automatic_perceptual_backends);
    } catch (const ComparisonListError& error) {
        notify_failed(app::tr("Not opened: {file}", {{"file", name_of(file)}}),
                      tr_message(QString::fromStdString(error.what())));
        return;
    }
    if (const QString replaced =
            replace_question(rows_.reference().has_value() || reading_reference(), static_cast<long long>(rows_.size()));
        !replaced.isEmpty() && !ask_to_change(app::tr("Open comparison"), replaced)) {
        return;
    }
    remove_all_rows();
    set_reference(std::nullopt, ReferenceFrom::start_over);
    show_metrics_of(list);  // with no rows yet, so no row is redrawn or looked up again for it
    choose_source(list.reference);
    // The test videos are read as Add files reads them, each row given its
    // entry's choices; the variants and resolution tests wait until the
    // reference and their videos are read (add_listed_variants).
    std::vector<std::filesystem::path> videos;
    for (const ComparisonEntry& entry : list.entries) {
        if (!entry.media_path) {
            videos.push_back(entry.path);
        }
    }
    opening_list_ = OpeningList{std::move(list), {}};
    add_test_videos(videos);
    std::set<std::filesystem::path> taken;
    for (const ComparisonEntry& entry : opening_list_->list.entries) {
        if (entry.media_path) {
            continue;
        }
        const std::optional<int> row = row_index_of_path(entry.path);
        if (!row || !taken.insert(entry.path).second) {
            opening_list_->not_added.push_back(entry.path);  // one row per video
            continue;
        }
        RowData& row_data = *rows_[static_cast<std::size_t>(*row)];
        take_entry(row_data, entry);
        // The file's range and leads are its reference's: they go with it, also where another one is chosen
        // before it is read.
        row_data.given_range = entry.options.compared_range();
        row_data.paired_with = {.path = opening_list_->list.reference, .fps = 0.0};
        row_data.film_grain_from_list = entry.with_film_grain;
        set_row_metrics(*row);
    }
    // Again with the entries' choices: the lookup add_test_videos started
    // asked with the defaults, and its answer is refused.
    start_cache_lookup(videos);
    on_table_selection_changed();  // the Options panel shows the selected row's
}

void MainWindow::show_metrics_of(const ComparisonList& list) {
    // A file the command line's --save-list wrote, or one saved where a
    // metric was shown, can ask for a metric hidden here (the Specialized
    // metrics are hidden at first). Left hidden, its tick would stay and the
    // window would quietly not calculate it, where `vml-cli compare --list`
    // does. Planes follow their metric and Settings' Y, U and V choice; a
    // plane the file asks for asks for its metric.
    const std::set<std::string> asked = asked_hidden(list, hidden_metrics_);
    std::set<std::string> shown;
    for (const MetricColumn& item : metric_columns()) {
        if (!metric_definition(item.key).is_plane() && !hidden_metrics_.contains(item.key)) {
            shown.insert(item.key);
        }
    }
    QStringList names;
    for (const MetricColumn& item : metric_columns()) {  // named in the window's order
        if (asked.contains(item.key)) {
            shown.insert(item.key);
            names << qt_text(metric_definition(item.key).label);
        }
    }
    if (!names.isEmpty()) {
        on_metrics_shown_changed(shown);
        notify_info(app::tr("Shown, as the comparison asks for them: {metrics}", {{"metrics", names.join(", ")}}));
    }
}

void MainWindow::add_listed_variants() {
    // The comparison being opened, once the reference and its videos are
    // read: its variants (made from a read video) and resolution tests (of
    // the read reference) added, and the rows put in the file's order, so
    // that saving it again writes the same file. Videos added meanwhile
    // come after them; they also make this wait for their reading, and a
    // run started meanwhile (with them unticked) for its end, as rows are
    // not added during a run.
    if (!opening_list_ || !rows_.reference() || reading_reference() || reading_videos() || run_active_) {
        return;
    }
    OpeningList opening = std::move(*opening_list_);
    opening_list_.reset();
    for (const ComparisonEntry& entry : opening.list.entries) {
        if (!entry.media_path) {
            continue;
        }
        if (row_index_of_path(entry.path)) {
            opening.not_added.push_back(entry.path);
            continue;
        }
        if (entry.options.resample_test) {
            add_resample_row(entry, true);
            continue;
        }
        // The row it is a variant of: the one it names, or for the other
        // scale direction its video's.
        const std::filesystem::path& of = entry.cvvdp_display_of     ? *entry.cvvdp_display_of
                                          : entry.film_grain_twin_of ? *entry.film_grain_twin_of
                                                                     : *entry.media_path;
        const std::optional<int> row = row_index_of_path(of);
        if (!row || !rows_[static_cast<std::size_t>(*row)]->video_info) {
            opening.not_added.push_back(entry.path);  // its video could not be read, or was removed
            continue;
        }
        const int added = add_companion_row(*row, entry);
        if (const ComparedRange range = entry.options.compared_range(); !range.whole()) {
            rows_[static_cast<std::size_t>(added)]->given_range = range;  // the file's own, as its video's
        }
    }
    videos_->reorder(listed_order(
        opening.list, [this](const std::filesystem::path& path) { return row_index_of_path(path); },
        static_cast<int>(rows_.size())));
    if (opening.not_added.empty()) {
        return;
    }
    // Said once what called this is done: as a run ends, the run let go and
    // its end said, which waited for the answer. The frame rates are asked
    // first: the read's end posts their question too (on_lane_probed), which
    // would open over this.
    QTimer::singleShot(0, this, [this, names = names_of(opening.not_added)] {
        ask_new_frame_rates();
        if (closing_) {
            return;
        }
        dialogs_.inform(app::tr("Opened without some videos"),
                        app::tr("Not added, as their video could not be read or is listed twice:") + "\n" + names);
    });
}

}  // namespace vml::app
