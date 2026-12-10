#include "export_queue.h"

#include <QTimer>

#include <algorithm>
#include <iterator>
#include <optional>
#include <set>
#include <stdexcept>
#include <utility>

#include "bitrate_panel.h"
#include "i18n.h"
#include "vml/app_log.h"
#include "vml/append.h"
#include "vml/export_csv.h"
#include "vml/platform/system.h"
#include "vml/zip_archive.h"
#include "window_helpers.h"

namespace vml::app {

namespace {

const app_log::Logger logger("vml.graph_export");

// How often a waiting export looks whether its bitrate is read.
constexpr int bundle_poll_ms = 500;

// Says where an export was written where its name was taken.
void log_numbered(const std::filesystem::path& wanted, const std::filesystem::path& written) {
    if (written != wanted) {
        logger.info(platform::path_text(wanted.filename()) + " is taken: exported as " +
                    platform::path_text(written));
    }
}

// The paths as the indicator lists them.
QStringList texts_of(const std::vector<std::filesystem::path>& paths) {
    QStringList texts;
    for (const std::filesystem::path& path : paths) {
        texts.append(text_of(path));
    }
    return texts;
}

// Whether the Bitrate tab is still reading `path` (or is about to).
bool still_reading(const BitratePanel& panel, const std::filesystem::path& path) {
    const std::optional<BitrateState> state = panel.state_of(path);
    return state == BitrateState::queued || state == BitrateState::reading || state == BitrateState::packets_read;
}

// The files whose bitrate an export draws as the Bitrate tab reads it
// (bitrate_files), by path.
std::vector<std::filesystem::path> bitrate_paths(const std::filesystem::path& reference,
                                                const std::vector<BundleVideo>& videos, const SavedBitrates& saved) {
    std::vector<std::filesystem::path> paths;
    for (const VideoInfo& file : bitrate_files(reference, videos, saved)) {
        paths.push_back(file.path);
    }
    return paths;
}

}  // namespace

MakeFiles files_maker(const PrepareFiles& prepare, std::vector<BundleFile> files, std::vector<FrameFiles> frames) {
    if (prepare) {
        return prepare();
    }
    return [files = std::move(files), frames = std::move(frames)] { return MadeFiles{files, frames}; };
}

std::filesystem::path free_path(const std::filesystem::path& out) {
    std::set<std::filesystem::path> reserved;
    const std::filesystem::path free =
        unique_output_names(out.parent_path(), {platform::path_text(out.filename())}, reserved).front();
    log_numbered(out, free);
    return free;
}

QStringList write_loose(const std::filesystem::path& folder, const std::vector<BundleFile>& files) {
    const std::vector<std::filesystem::path> written = write_loose_export(folder, files);
    if (!written.empty()) {
        log_numbered(folder / platform::path_from_text(files.front().first), written.front());
    }
    return texts_of(written);
}

ExportQueue::ExportQueue(Window window) : QObject(window.parent), window_(std::move(window)) {}

bool ExportQueue::saving() const {
    const auto asked_for = [](const PendingBundle& bundle) { return !bundle.automatic; };
    return std::ranges::any_of(pending_, asked_for) ||
           std::ranges::any_of(drawing_, asked_for, [](const Drawing& export_) -> const PendingBundle& {
               return export_.bundle;
           });
}

void ExportQueue::queue(PendingBundle bundle) {
    if (!bundle.automatic) {
        window_.show_saving({});
    }
    // What the Bitrate tab has not read, nor is reading, is read now: a
    // video loaded with saved scores, say, or one encoded again under its
    // name since the tab read it (add_files reads that again). A file it
    // could not read is not tried again. They are read where they are now,
    // the paths the export looks their bitrate up by, not where saved scores
    // say they were.
    const std::vector<VideoInfo> files = bitrate_files(bundle.reference, bundle.videos, bundle.saved_bitrate);
    const bool unread = std::any_of(files.begin(), files.end(), [this](const VideoInfo& file) {
        return window_.bitrate.wants_reading(file.path);
    });
    if (unread) {
        window_.bitrate.add_and_analyze(files);
    }
    pending_.push_back(std::move(bundle));
    write_ready();
    if (!pending_.empty()) {
        poll();
        if (!pending_.back().automatic) {
            window_.show_saving(app::tr("The bitrate graphs are still being built; the graphs will be exported to "
                                        "{path} as soon as they're done.",
                                        {{"path", text_of(pending_.back().destination)}}));
        }
    }
}

bool ExportQueue::when_read(std::vector<std::filesystem::path> files, std::function<void()> then) {
    const bool reading = std::any_of(files.begin(), files.end(), [this](const std::filesystem::path& path) {
        return still_reading(window_.bitrate, path);
    });
    if (!reading) {
        then();
        return false;
    }
    waiting_.emplace_back(std::move(files), std::move(then));
    poll();
    return true;
}

void ExportQueue::poll() {
    if (timer_ == nullptr) {
        timer_ = new QTimer(this);
        timer_->setInterval(bundle_poll_ms);
        connect(timer_, &QTimer::timeout, this, [this] { write_ready(); });
    }
    timer_->start();
}

void ExportQueue::write_ready(bool now) {
    // when_read's exports first, each run as its files are read: what it runs
    // may wait again, or queue a bundle.
    std::vector<std::function<void()>> ready_now;
    for (auto waiting = waiting_.begin(); waiting != waiting_.end();) {
        if (!now && std::any_of(waiting->first.begin(), waiting->first.end(),
                                [this](const auto& path) { return still_reading(window_.bitrate, path); })) {
            ++waiting;
            continue;
        }
        ready_now.push_back(std::move(waiting->second));
        waiting = waiting_.erase(waiting);
    }
    for (const std::function<void()>& then : ready_now) {
        then();
    }
    for (auto bundle = pending_.begin(); bundle != pending_.end();) {
        const std::vector<std::filesystem::path> paths =
            bitrate_paths(bundle->reference, bundle->videos, bundle->saved_bitrate);
        if (!now && std::any_of(paths.begin(), paths.end(), [this](const auto& path) {
                return still_reading(window_.bitrate, path);
            })) {
            ++bundle;
            continue;
        }
        PendingBundle ready = std::move(*bundle);
        bundle = pending_.erase(bundle);
        start(std::move(ready));
    }
    take_turns();
    if (pending_.empty() && waiting_.empty() && timer_ != nullptr) {
        timer_->stop();
    }
}

void ExportQueue::start(PendingBundle bundle) {
    const BundleStyle style = window_.style();
    Drawing drawing;
    // Its results with the bitrate read by now, made as it is written.
    drawing.make = files_maker(bundle.prepare, bundle.extra, bundle.frames);
    drawing.pictures = metric_graphs(bundle.videos, style, bundle.together);
    std::vector<BundleVideo> with_files;
    std::copy_if(bundle.videos.begin(), bundle.videos.end(), std::back_inserter(with_files),
                 [](const BundleVideo& video) { return !video.result->resample_target; });
    append(drawing.pictures, bitrate_graphs(window_.bitrate, bundle.reference, with_files, style, drawing.missing,
                                            bundle.saved_bitrate));
    if (!bundle.automatic) {
        window_.go_on_saving();  // no longer waiting
    }
    drawing.bundle = std::move(bundle);
    drawing_.push_back(std::move(drawing));
    write_drawn();  // one without a graph
}

void ExportQueue::take_turns() {
    if (drawing_.empty() || turn_due_) {
        return;
    }
    turn_due_ = true;
    QTimer::singleShot(0, this, [this] {
        turn_due_ = false;
        draw_one();
        take_turns();
    });
}

void ExportQueue::draw_one() {
    Drawing& first = drawing_.front();
    BundlePicture& next = first.pictures[first.drawn.size()];
    first.drawn.emplace_back(next.name, next.draw());
    write_drawn();
}

void ExportQueue::write_drawn() {
    while (!drawing_.empty() && drawing_.front().done()) {
        Drawing drawn = std::move(drawing_.front());
        drawing_.pop_front();
        write(std::move(drawn));
    }
}

void ExportQueue::write(Drawing drawing) {
    const PendingBundle& ready = drawing.bundle;
    // The graphs go after the files made: the per-frame files' places are in
    // those (made_files). Run once: the graphs moved, not copied.
    auto all_files = [make = std::move(drawing.make), graphs = std::move(drawing.drawn), folders = ready.folders,
                      shared = ready.shared]() mutable {
        for (const auto& [name, bytes] : graphs) {
            if (bytes.empty()) {  // no picture could be made (image_bytes)
                throw std::runtime_error("Could not write " + name);
            }
        }
        auto [files, frames] = make();
        files.insert(files.end(), std::make_move_iterator(graphs.begin()), std::make_move_iterator(graphs.end()));
        return in_video_folders(made_files(std::move(files), frames), folders, shared);
    };
    // An archive of several videos: each one's files in a folder of its
    // own (save_export's folders). One the user asked for says how it
    // went on the indicator; the after-run one only where it fails.
    std::function<QStringList()> write;
    if (ready.loose) {
        write = [all_files = std::move(all_files), out = ready.destination]() mutable {
            return write_loose(out, all_files());
        };
    } else {
        write = [all_files = std::move(all_files), out = ready.destination, numbered = ready.numbered]() mutable {
            const std::filesystem::path written = numbered ? free_path(out) : out;
            write_zip(written, all_files());
            return QStringList{text_of(written)};
        };
    }
    // What the graphs lack is said with the outcome once they are
    // written: beside "Saved", or after a run's export alone and kept
    // until clicked. Said apart, before the write, "Saved" took its place
    // at once.
    const QString names = QStringList(drawing.missing.begin(), drawing.missing.end()).join(", ");
    const QString lacking = drawing.missing.empty()
                                ? QString()
                                : app::tr("Graphs exported to {path}, without a bitrate graph for {names}: their "
                                          "bitrate couldn't be read.",
                                          {{"path", name_of(ready.destination)}, {"names", names}});
    window_.submit(app::tr("export {name}", {{"name", name_of(ready.destination)}}), std::move(write),
                   ready.automatic, ready.note, lacking);
    logger.info("Graphs exported to " + platform::path_text(ready.destination) +
                (drawing.missing.empty() ? std::string() : " without the bitrate of " + names.toStdString()));
}

}  // namespace vml::app
