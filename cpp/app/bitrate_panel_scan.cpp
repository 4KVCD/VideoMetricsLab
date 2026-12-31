// Bitrate Viewer background FFprobe scanning, batch/file management, queue,
// progress reporting, and raw frame-rate prompts.
#include "bitrate_panel.h"
#include "bitrate_panel_parts.h"

#include <QDragEnterEvent>
#include <QDropEvent>
#include <QLabel>
#include <QMimeData>
#include <QProgressBar>
#include <QPushButton>
#include <QScopedValueRollback>
#include <QTableWidget>
#include <QTableWidgetItem>
#include <QTimer>
#include <QUrl>

#include <algorithm>
#include <exception>
#include <set>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "formatting.h"
#include "frame_controls.h"
#include "frame_types.h"
#include "i18n.h"
#include "label_widgets.h"
#include "vml/analysis_request.h"
#include "vml/app_log.h"
#include "vml/media_probe.h"
#include "vml/file_fingerprint.h"
#include "vml/platform/system.h"
#include "window_helpers.h"

namespace vml::app {

using namespace bitrate_parts;

namespace {

const app_log::Logger logger("vml.bitrate");

QString key_of_text(const QString& path) { return path_key(platform::path_from_text(path.toStdString())); }

// Why a file could not be read, as the line under the graph says it.
QString failure_text(const BitrateEntry& entry) {
    return app::tr("Could not analyze {name}: {error}", {{"name", name_of(entry.path)}, {"error", entry.error}});
}

void forget_what_was_read(BitrateEntry& entry) {
    entry.data.reset();
    entry.frame_types.reset();
    entry.plots.clear();
    entry.range_summary.reset();
}

}  // namespace

// -------------------------------------------------------------------- the scan

void BitratePanel::scan(const std::string& ffprobe, const std::vector<BitrateJob>& jobs,
                        const std::filesystem::path& store, BitratePanel* panel, const BackgroundTasks::Post& post,
                        const CancelToken& cancel) {
    const auto report_analyzed = [&post, panel](BitrateAnalyzed analyzed) {
        post([panel, analyzed = std::move(analyzed)] { panel->on_analyzed(analyzed); });
    };
    for (const auto& [path, known] : jobs) {
        if (cancel.cancelled()) {
            return;
        }
        const QString name = qt_text(platform::path_text(path));
        post([panel, name] { panel->on_file_started(name); });
        try {
            // Snapshot file identity before reading so overwrites mid-scan are detected.
            std::string read_as = file_identity(path);
            // Reuse cached bitrate + frame types if available; raw streams always re-read because
            // their timestamps depend on user-supplied frame rate.
            const bool raw = known && known->is_raw_stream();
            const std::string content = store.empty() || raw ? std::string() : sampled_file_hash(path).value_or("");
            std::optional<SavedBitrate> saved = load_saved_bitrate(store, content, path, {read_as});
            if (saved && saved->info.is_raw_stream()) {
                saved.reset();
            }
            const std::string file_name = platform::path_text(path.filename());
            if (saved && saved->frame_types) {
                logger.info("Bitrate of " + file_name + ": as saved, not read again");
                VideoInfo info = known ? *known : saved->info;
                info.path = path;
                report_analyzed({name, std::move(info), std::make_shared<const BitrateData>(std::move(saved->data)),
                               std::make_shared<const std::vector<std::uint8_t>>(std::move(*saved->frame_types)),
                               std::move(read_as)});
                continue;
            }
            // If cached without frame types (e.g. saved by vml-cli), reuse packets and read types only.
            VideoInfo info = known ? *known : saved ? saved->info : media_probe::probe(path, ffprobe, cancel);
            info.path = path;
            if (!known && !saved && info.is_raw_stream()) {
                info = media_probe::raw_stream_as_found(std::move(info), ffprobe, cancel);
            }
            if (cancel.cancelled()) {
                return;
            }
            // Defer raw streams without a known frame rate until the user supplies one.
            if (info.frame_rate_unknown()) {
                post([panel, wanted = BitrateAnalyzed{name, info, nullptr, nullptr, {}}] {
                    panel->on_frame_rate_wanted(wanted);
                });
                continue;
            }
            FrameTypeReader type_reader(info, cancel);
            auto data = saved ? std::make_shared<const BitrateData>(std::move(saved->data))
                              : std::make_shared<const BitrateData>(analyze_video_bitrate(
                                    ffprobe, info, cancel, [&post, panel, &name](long long done, long long total) {
                                        post([panel, name, done, total] { panel->on_progress(name, done, total); });
                                    }));
            std::optional<std::vector<std::uint8_t>> types = type_reader.types_of(*data);
            // Persist cache only if the file was not modified during the read (and types completed if updating).
            const bool unchanged = !cancel.cancelled() && file_identity(path) == read_as;
            if (!content.empty() && !info.is_raw_stream() && unchanged && (!saved || types)) {
                try {
                    save_bitrate(store, content, {info, *data, types});
                } catch (const std::exception&) {
                    // Cache write failed; file will simply be re-read next time.
                }
            }
            if (!cancel.cancelled()) {
                logger.info("Bitrate of " + file_name +
                            (saved ? ": its packets as saved, its frame types read" : ": read"));
                report_analyzed({name, info, std::move(data),
                               std::make_shared<const std::vector<std::uint8_t>>(
                                   std::move(types).value_or(std::vector<std::uint8_t>())),
                               std::move(read_as)});
            }
        } catch (const Cancelled&) {
            return;
        } catch (const std::exception& error) {
            if (!cancel.cancelled()) {
                post([panel, name, error = QString::fromUtf8(error.what())] { panel->on_failed(name, error); });
            }
        }
    }
}


// ------------------------------------------------------------- for the window

void BitratePanel::add_batch(std::span<const std::filesystem::path> paths, std::span<VideoInfo> videos, bool analyze) {
    // Update only changed rows/plots: saved-score lookups frequently re-submit already-listed files.
    std::vector<QString> added;
    std::vector<int> changed_rows;
    bool lines_changed = false;
    const auto add = [&](const std::filesystem::path& path, VideoInfo* info) {
        const QString key = path_key(path);
        if (BitrateEntry* entry = listed(key)) {
            entry->by_hand = entry->by_hand || !analyze;  // a run's file added here too stays as added here
            // Encoded again under the same name: what was read is of another video.
            if (analyze && entry->data && file_identity(path) != entry->read_as) {
                forget_what_was_read(*entry);
                if (!queue_.to_be_read(key)) {
                    entry->state = BitrateState::ready;
                }
                changed_rows.push_back(row_for_key(key));
                lines_changed = true;
            }
            if (info) {
                if (!entry->info || media_info_string(*entry->info) != media_info_string(*info)) {
                    changed_rows.push_back(row_for_key(key));
                }
                entry->info = std::move(*info);  // path can refer to this VideoInfo.
            }
            if (analyze && !entry->data) added.push_back(key);
            return;
        }
        BitrateEntry entry;
        if (const auto aside = set_aside_.find(key); aside != set_aside_.end()) {
            // Back in the list: what was read of it stands while the file is
            // the one read (its colour and line too).
            entry = std::move(aside->second);
            set_aside_.erase(aside);
            // Its look may have changed while it was aside (its slot taken, the palette).
            entry.look = colors_->look_for(entry.look_path);
            entry.reference = false;  // add_and_analyze says again
            if (file_identity(path) != entry.read_as) {
                forget_what_was_read(entry);
                entry.state = BitrateState::ready;
            }
        } else {
            entry.path = path;
            entry.look = colors_->look_for(path);
            entry.look_path = path;
            entry.series = next_series_++;
        }
        entry.by_hand = !analyze;
        if (info) entry.info = std::move(*info);
        const bool read = entry.data != nullptr;
        const int row = static_cast<int>(entries_.size());
        entries_.emplace_back(key, std::move(entry));
        row_index_.insert(key, row);
        changed_rows.push_back(row);
        if (read) {
            update_range_summary(entries_.back().second);  // of the range chosen now
            lines_changed = true;  // its line back
        } else {
            added.push_back(key);  // no line until it is read (on_analyzed)
        }
    };
    for (const auto& path : paths) add(path, nullptr);

    // Single comparisons supply at most two files. Avoid indexing them, including a self-comparison.
    if (videos.size() <= 2) {
        if (videos.size() == 2 && videos[0].path == videos[1].path) {
            add(videos[0].path, &videos[1]);
        } else {
            for (auto& info : videos) add(info.path, &info);
        }
    } else {
        // First exact path in list order, last details. Resolve aliases only after handling repeats.
        std::map<std::filesystem::path, VideoInfo*> latest;
        std::vector<decltype(latest)::iterator> order;
        order.reserve(videos.size());
        for (auto& info : videos) {
            const auto [at, inserted] = latest.insert_or_assign(info.path, &info);
            if (inserted) order.push_back(at);
        }
        for (const auto& at : order) add(at->first, at->second);
    }
    if (!changed_rows.empty()) {
        refresh_table_rows(changed_rows);
    }
    if (lines_changed) {
        refresh_plot();
    }
    if (analyze && !added.empty()) {
        queue_keys(added);
    }
}

void BitratePanel::add_and_analyze(const std::filesystem::path& reference, std::vector<VideoInfo> infos) {
    const bool has_source = std::ranges::find(infos, reference, &VideoInfo::path) != infos.end();
    const auto source = has_source ? path_key(reference) : QString{};
    add_batch({}, infos, true);
    if (!source.isEmpty()) {
        if (auto* entry = listed(source)) entry->reference = true;
    }
}

void BitratePanel::follow_videos(const std::vector<std::filesystem::path>& listed, bool everything) {
    std::set<QString> kept;
    for (const std::filesystem::path& path : listed) {
        kept.insert(path_key(path));
    }
    if (everything) set_aside_.clear();
    std::set<QString> removed;
    for (auto& [key, entry] : entries_) {
        if (!everything && (entry.by_hand || kept.contains(key))) continue;
        removed.insert(key);
        if (!everything && entry.data) {
            entry.state = BitrateState::complete;
            set_aside_.insert_or_assign(key, std::move(entry));
        }
    }
    remove_files(removed);
}

void BitratePanel::index_files() {
    row_index_.clear();
    // Keep the first row for repeated export keys.
    for (int i = static_cast<int>(entries_.size()) - 1; i >= 0; --i) {
        row_index_.insert(entries_[static_cast<std::size_t>(i)].first, i);
    }
}

void BitratePanel::remove_files(const std::set<QString>& keys) {
    if (keys.empty()) return;
    queue_.drop(keys);
    std::erase_if(entries_, [&](const auto& item) { return keys.contains(item.first); });
    index_files();
    if (entries_.empty()) {
        frame_controls->forget_range();  // Clear stale frame range when no videos remain.
        refresh_range_label();
        status_label->set_text(empty_status());  // Reset status so removed files' messages do not linger (KI-35).
    }
    rebuild_table();
    refresh_plot();
}

void BitratePanel::cancel() {
    for (const QString& key : queue_.stop()) {
        if (BitrateEntry* entry = listed(key)) {
            entry->state = BitrateState::stopped;
        }
    }
    if (queue_.reading()) {
        status_label->set_text(app::tr("Stopping bitrate analysis\xE2\x80\xA6"));
    }
    refresh_table_values();
    update_buttons();
}

// ------------------------------------------------------------------ the files

void BitratePanel::dragEnterEvent(QDragEnterEvent* event) {
    const QMimeData* mime = event->mimeData();
    if (mime->hasUrls() && std::ranges::any_of(mime->urls(), &QUrl::isLocalFile)) {
        event->acceptProposedAction();
    }
}

void BitratePanel::dropEvent(QDropEvent* event) {
    std::vector<std::filesystem::path> paths;
    for (const QUrl& url : event->mimeData()->urls()) {
        if (url.isLocalFile()) {
            paths.push_back(platform::path_from_text(url.toLocalFile().toStdString()));
        }
    }
    add_files(paths);
    event->acceptProposedAction();
}

void BitratePanel::on_add_files() {
    const QStringList chosen = dialogs.open_files_at(app::tr("Add videos for bitrate analysis"), QString());
    std::vector<std::filesystem::path> paths;
    for (const QString& path : chosen) {
        paths.push_back(platform::path_from_text(path.toStdString()));
    }
    if (!paths.empty()) {
        add_files(paths);
    }
}

void BitratePanel::on_remove_selected() {
    std::set<QString> keys;
    for (const QModelIndex& index : table->selectionModel()->selectedIndexes()) {
        const auto row = static_cast<std::size_t>(index.row());
        if (row < entries_.size()) keys.insert(entries_[row].first);
    }
    remove_files(keys);
}

void BitratePanel::on_calculate_or_stop() {
    if (queue_.reading()) {
        cancel();
    } else {
        on_analyze_checked();
    }
}

void BitratePanel::on_analyze_checked() {
    // The ticked files, asking first whether to read again those read.
    if (queue_.reading()) {
        return;
    }
    std::vector<QString> keys;
    long long completed = 0;
    for (const auto& [key, entry] : entries_) {
        if (entry.enabled) {
            keys.push_back(key);
            completed += entry.data ? 1 : 0;
        }
    }
    if (completed > 0 &&
        !dialogs.ask_no_default(app::tr("Recalculate bitrate?"),
                     app::ntr("{count} checked video already has bitrate data.\n\nRecalculate it? Choose No to keep "
                              "its data and calculate only files without bitrate data.",
                              "{count} checked videos already have bitrate data.\n\nRecalculate those files? Choose "
                              "No to keep their data and calculate only files without bitrate data.",
                              completed))) {
        std::erase_if(keys, [this](const QString& key) {
            const BitrateEntry* entry = listed(key);
            return entry != nullptr && entry->data;
        });
    }
    if (!keys.empty()) {
        queue_keys(keys);
    }
}

void BitratePanel::queue_keys(const std::vector<QString>& keys, const QString& failed) {
    // Queues files, and starts reading if nothing is being read.
    if (queue_.stopping()) {
        return;
    }
    std::vector<int> queued_rows;
    for (const QString& key : keys) {
        if (BitrateEntry* entry = listed(key); entry != nullptr && queue_.add(key)) {
            entry->state = BitrateState::queued;
            queued_rows.push_back(row_for_key(key));
        }
    }
    refresh_table_rows(queued_rows);  // their status
    start_pending(failed);
}

void BitratePanel::start_pending(const QString& failed) {
    // One scan at a time, of every file queued so far.
    if (queue_.reading()) {
        return;
    }
    const std::vector<QString> keys = queue_.take_waiting();  // all of them listed: one removed is dropped
    std::vector<BitrateJob> jobs;
    for (const QString& key : keys) {
        if (const BitrateEntry* entry = listed(key)) {
            jobs.emplace_back(entry->path, entry->info);
        }
    }
    if (jobs.empty()) {
        update_buttons();
        return;
    }
    // `this` is only handed to the calls posted, which run on the window's
    // thread while the panel is there (tasks_).
    CancelToken cancel = tasks_.run_or_report(
        pool_, TaskPool::When::later,
        [this, ffprobe = host_.ffprobe(), jobs = std::move(jobs), store = host_.store_folder()](
            const BackgroundTasks::Post& post, const CancelToken& cancel) {
            scan(ffprobe, jobs, store, this, post, cancel);
        },
        [this] { on_scan_finished(); },
        [this, keys](const std::string& reason) {
            if (queue_.stopping()) return;
            const auto error = QString::fromStdString(reason);
            for (const auto& key : keys) {
                queue_.failed(key);
                show_failed(key, error);
            }
        });
    queue_.started(keys, std::move(cancel), failed);
    update_buttons();
    progress->setValue(0);
    progress->setVisible(true);
}

const BitrateEntry* BitratePanel::listed(const QString& key) const {
    const int row = row_for_key(key);
    return row < 0 ? nullptr : &entries_[static_cast<std::size_t>(row)].second;
}

BitrateEntry* BitratePanel::listed(const QString& key) {
    const int row = row_for_key(key);
    return row < 0 ? nullptr : &entries_[static_cast<std::size_t>(row)].second;
}

void BitratePanel::refresh_file(const QString& key) {
    // The row may have moved or disappeared during a progress or dialog callback.
    const int row = row_for_key(key);
    if (row < 0) return;
    const QScopedValueRollback<bool> guard(populating_, true);
    set_table_row(row, entries_[static_cast<std::size_t>(row)].second);
}

void BitratePanel::on_file_started(const QString& path) {
    if (queue_.stopping()) {
        return;
    }
    const QString key = key_of_text(path);
    if (BitrateEntry* entry = listed(key)) {
        entry->state = BitrateState::reading;
        status_label->set_text(
            app::tr("Analyzing {name}\xE2\x80\xA6", {{"name", name_of(platform::path_from_text(path.toStdString()))}}));
        progress->setValue(0);
        refresh_file(key);
    }
}

void BitratePanel::on_progress(const QString& path, long long done, long long total) {
    if (queue_.stopping()) {
        return;
    }
    progress->setValue(static_cast<int>(
        std::min(99.0, std::nearbyint(static_cast<double>(done) / static_cast<double>(std::max(1LL, total)) * 100))));
    const QString key = key_of_text(path);
    if (BitrateEntry* entry = listed(key)) {
        entry->state = BitrateState::packets_read;
        entry->packets_read = done;
        // Update only the status cell to avoid rebuilding the whole table every 500 packets.
        if (QTableWidgetItem* status = table->item(row_for_key(key), col_status)) {
            status->setText(status_text(*entry));
        }
    }
}

void BitratePanel::on_analyzed(const BitrateAnalyzed& analyzed) {
    const QString key = key_of_text(analyzed.path);
    queue_.read(key);
    BitrateEntry* entry = listed(key);
    if (entry == nullptr) {
        return;  // removed while it was read
    }
    entry->info = analyzed.info;
    entry->data = analyzed.data;
    entry->frame_types = analyzed.frame_types;
    entry->read_as = analyzed.read_as;
    entry->plots.clear();
    update_range_summary(*entry);
    entry->state = BitrateState::complete;
    progress->setValue(100);
    refresh_file(key);
    refresh_plot();
}

void BitratePanel::on_failed(const QString& path, const QString& error) {
    const QString key = key_of_text(path);
    queue_.failed(key);
    show_failed(key, error);
}

void BitratePanel::show_failed(const QString& key, const QString& error) {
    BitrateEntry* entry = listed(key);
    if (!entry) return;
    entry->state = BitrateState::failed;
    entry->error = error;
    forget_what_was_read(*entry);  // A failed reread invalidates the old figures.
    const auto message = failure_text(*entry);
    refresh_file(key);
    refresh_plot();
    status_label->set_text(message);
}

void BitratePanel::on_frame_rate_wanted(const BitrateAnalyzed& wanted) {
    const QString key = key_of_text(wanted.path);
    if (BitrateEntry* entry = listed(key)) {
        entry->info = wanted.info;
        entry->state = BitrateState::queued;
        refresh_file(key);
        queue_.wants_frame_rate(key);
    }
}

void BitratePanel::ask_frame_rates(QString failed) {
    // Prompt after the scan finishes so modal dialogs don't nest inside scan callbacks.
    // Re-lookup each entry after every prompt in case the list changed meanwhile.
    const std::vector<QString> keys = queue_.take_frame_rates_wanted();
    std::vector<QString> answered;
    std::optional<double> for_the_others;
    for (std::size_t index = 0; index < keys.size(); ++index) {
        std::optional<double> fps = for_the_others;
        if (const BitrateEntry* asked = listed(keys[index]); !fps && asked != nullptr) {
            const std::optional<FrameRateAnswer> answer =
                dialogs.ask_frame_rate(name_of(asked->path), 0, static_cast<int>(keys.size() - index - 1));
            if (answer) {
                fps = answer->fps;
                for_the_others = answer->for_the_others ? fps : std::nullopt;
            }
        }
        BitrateEntry* entry = listed(keys[index]);
        if (entry == nullptr || !entry->info) {
            continue;  // removed while it was asked about
        }
        if (fps) {
            entry->info->set_frame_rate(*fps);
            answered.push_back(keys[index]);
        } else {
            show_failed(keys[index], tr_message(QString::fromStdString(unknown_frame_rate_error(*entry->info))));
            failed = keys[index];
        }
    }
    if (!answered.empty()) {
        queue_keys(answered, failed);
    }
}

void BitratePanel::on_scan_finished() {
    // Cleans up after a scan, and starts the next if files were queued.
    const BitrateQueue::Ended ended = queue_.finish();
    if (ended.stopped) {
        for (const QString& key : ended.unread) {
            if (BitrateEntry* entry = listed(key)) {
                entry->state = BitrateState::stopped;
            }
        }
        refresh_table_values();
    } else if (queue_.frame_rates_wanted()) {
        QTimer::singleShot(0, this, [this, failed = ended.failed] { ask_frame_rates(failed); });
    }
    if (queue_.waiting()) {
        start_pending(ended.failed);
    } else {
        const BitrateEntry* failed = listed(ended.failed);
        status_label->set_text(
            entries_.empty() ? empty_status()  // emptied while it read
            : ended.stopped ? app::tr("Bitrate analysis stopped. Completed bitrate data is kept.")
            // Why a file failed stays on show: "complete" would be said over it.
            : failed != nullptr && failed->state == BitrateState::failed
                ? failure_text(*failed)
                : app::tr("Bitrate analysis complete. Values contain the first video stream only."));
        progress->setVisible(false);
        update_buttons();
    }
}


}  // namespace vml::app
