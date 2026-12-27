#include "export_queue.h"

#include <QScopedValueRollback>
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
#include "vml/output_names.h"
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

}  // namespace

MakeFiles files_maker(PrepareFiles prepare, std::vector<BundleFile> files, std::vector<FrameFiles> frames) {
    if (prepare) {
        return prepare();
    }
    return [files = std::move(files), frames = std::move(frames)]() mutable {
        return MadeFiles{std::move(files), std::move(frames)};
    };
}

std::function<QStringList()> BundleOutput::writer(MakeFiles make, std::vector<BundleFile> graphs) && {
    return [output = std::move(*this), make = std::move(make), graphs = std::move(graphs)]() mutable {
        for (const auto& [name, bytes] : graphs) {
            if (bytes.empty()) {
                throw std::runtime_error("Could not write " + name);
            }
        }
        auto [files, frames] = make();
        // Worst-frame placeholders refer to existing positions. Append graphs after them.
        files.insert(files.end(), std::make_move_iterator(graphs.begin()), std::make_move_iterator(graphs.end()));
        auto placed = in_video_folders(made_files(std::move(files), frames), output.folders, output.shared);
        if (output.loose) {
            return write_loose(output.destination, placed);
        }
        const auto& out = output.destination;
        const auto written = output.numbered ? free_path(out) : out;
        write_zip(written, placed);
        return QStringList{text_of(written)};
    };
}

ExportQueue::ExportQueue(Window window) : QObject(window.parent), window_(std::move(window)) {}

bool ExportQueue::saving() const {
    const auto asked_for = [](const PendingBundle& bundle) { return !bundle.automatic; };
    return std::ranges::any_of(pending_, asked_for, &Waiting<PendingBundle>::action) ||
           std::ranges::any_of(drawing_, asked_for, [](const Drawing& export_) -> const PendingBundle& {
               return export_.bundle;
           });
}

bool ExportQueue::reading(const std::vector<std::filesystem::path>& files) const {
    return !closing_ && std::ranges::any_of(files, [this](const auto& path) {
        return still_reading(window_.bitrate, path);
    });
}

void ExportQueue::queue(PendingBundle bundle) {
    if (!bundle.automatic) window_.show_saving({});
    std::vector<std::filesystem::path> paths;
    if (!closing_) {
        // Keep just the paths needed by the timer, including files a previous export is already reading.
        auto files = bitrate_files(bundle.reference, bundle.videos, bundle.saved_bitrate);
        std::set<std::filesystem::path> seen;
        for (const auto& file : files) {
            if (seen.insert(file.path).second) paths.push_back(file.path);
        }
        if (std::ranges::any_of(paths, [this](const auto& path) { return window_.bitrate.wants_reading(path); })) {
            window_.bitrate.add_and_analyze(bundle.reference, std::move(files));
        }
        if (!bundle.automatic && reading(paths)) {
            window_.show_saving(app::tr("The bitrate graphs are still being built; the graphs will be exported to "
                                        "{path} as soon as they're done.",
                                        {{"path", text_of(bundle.output.destination)}}));
        }
    }
    pending_.push_back({std::move(paths), std::move(bundle)});
    write_ready();
}

bool ExportQueue::when_read(std::vector<std::filesystem::path> files, std::function<void()> then) {
    if (!reading(files)) {
        then();
        return false;
    }
    waiting_.push_back({std::move(files), std::move(then)});
    poll();
    return true;
}

void ExportQueue::poll() {
    if (timer_ == nullptr) {
        timer_ = new QTimer(this);
        timer_->setInterval(bundle_poll_ms);
        connect(timer_, &QTimer::timeout, this, [this] { write_ready(); });
    }
    if (!timer_->isActive()) timer_->start();
}

void ExportQueue::write_ready(bool now) {
    if (now) closing_ = true;  // The window has stopped the bitrate scanner.
    if (checking_) {
        check_again_ = true;
        return;
    }
    const QScopedValueRollback<bool> guard(checking_, true);
    // Detach ready work before calling out. A callback can queue another export.
    const auto ready = [this]<class T>(std::list<Waiting<T>>& requests) {
        std::vector<T> actions;
        for (auto it = requests.begin(); it != requests.end();) {
            if (reading(it->files)) {
                ++it;
            } else {
                actions.push_back(std::move(it->action));
                it = requests.erase(it);
            }
        }
        return actions;
    };
    do {
        check_again_ = false;
        for (auto& then : ready(waiting_)) then();
        for (auto& bundle : ready(pending_)) start(std::move(bundle));
    } while (check_again_);

    take_turns();
    if (!pending_.empty() || !waiting_.empty()) {
        poll();
    } else if (timer_) {
        timer_->stop();
    }
}

void ExportQueue::start(PendingBundle bundle) {
    const BundleStyle style = window_.style();
    Drawing drawing;
    // Its results with the bitrate read by now, made as it is written.
    drawing.make = files_maker(std::move(bundle.prepare), std::move(bundle.extra), std::move(bundle.frames));
    drawing.pictures = metric_graphs(bundle.videos, style, bundle.together);
    std::erase_if(bundle.videos, [](const BundleVideo& video) { return video.result->resample_target.has_value(); });
    append(drawing.pictures, bitrate_graphs(window_.bitrate, bundle.reference, bundle.videos, style, drawing.missing,
                                            std::move(bundle.saved_bitrate)));
    bundle.videos.clear();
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
    PendingBundle& ready = drawing.bundle;
    const QString name = name_of(ready.output.destination);
    const auto destination = platform::path_text(ready.output.destination);
    auto write = std::move(ready.output).writer(std::move(drawing.make), std::move(drawing.drawn));
    // Append missing-bitrate notice to the final save outcome so "Saved" doesn't immediately overwrite it.
    const QString names = QStringList(drawing.missing.begin(), drawing.missing.end()).join(", ");
    const QString lacking = drawing.missing.empty()
                                ? QString()
                                : app::tr("Graphs exported to {path}, without a bitrate graph for {names}: their "
                                          "bitrate couldn't be read.",
                                          {{"path", name}, {"names", names}});
    window_.submit(app::tr("export {name}", {{"name", name}}), std::move(write),
                   ready.automatic, ready.note, lacking);
    logger.info("Queued graph export to " + destination +
                (drawing.missing.empty() ? std::string() : " without the bitrate of " + names.toStdString()));
}

}  // namespace vml::app
