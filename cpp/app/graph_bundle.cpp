#include "graph_bundle.h"

#include <QImage>
#include <QPixmap>

#include <algorithm>
#include <map>
#include <optional>
#include <string>

#include "bitrate_panel.h"
#include "export_indicator.h"
#include "graph_panel.h"
#include "i18n.h"
#include "panel_exports.h"
#include "vml/metrics.h"
#include "vml/platform/system.h"
#include "vml/python_text.h"
#include "vml/write_queue.h"
#include "window_helpers.h"

namespace vml::app {

namespace {

// A pixmap as a PNG file's bytes.
std::string png_bytes(const QPixmap& image) { return image_bytes(image.toImage(), "PNG"); }

// A file name in the archive: `stem` and " - `what`.png", as UTF-8.
std::string png_name(const QString& stem, const QString& what) {
    return file_safe(stem + QStringLiteral(" - ") + what).toStdString() + ".png";
}

// The name every video's files share in an archive of several.
QString all_videos() { return app::tr("All test videos"); }

// The window, as a panel drawn apart from its tab sees it: exports drawn in
// the export's colours; nothing else asked, said, saved or read.
class OffScreenWindow final : public PanelExports, public GraphPanel::Host, public BitratePanel::Host {
public:
    explicit OffScreenWindow(theme::ChartColours colours) : colours_(std::move(colours)) {}

    theme::ChartColours export_colours() const override { return colours_; }
    void report_export(const ExportOutcome& /*outcome*/) override {}
    QuickSaves quick_saves() const override { return {}; }
    void notify_failed(const QString& /*line*/, const QString& /*details*/) override {}

    std::vector<std::string> export_items() const override { return {}; }
    bool video_exportable(const std::string& /*identity*/) const override { return false; }
    std::vector<std::string> row_identities() const override { return {}; }

    std::string ffprobe() const override { return {}; }
    std::filesystem::path store_folder() const override { return {}; }

private:
    theme::ChartColours colours_;
};

}  // namespace

std::vector<QString> bundle_names(const std::vector<BundleVideo>& videos) {
    // Names compared as the file names they become (issue #131): "a?b" and
    // "a_b" name one file, as do "Film" and "film" on Windows, so the second
    // video's files would replace the first's.
    const auto key = [](const QString& name) { return platform::name_as_compared(file_safe(name).toStdString()); };
    std::vector<QString> names;
    std::map<std::string, int> uses;
    for (const BundleVideo& video : videos) {
        names.push_back(video.label.isEmpty() ? text_of(video.path.stem()) : video.label);
        ++uses[key(names.back())];
    }
    // Where several share a name: each with its folder's.
    for (std::size_t i = 0; i < names.size(); ++i) {
        if (uses[key(names[i])] > 1) {
            names[i] += QStringLiteral(" (") + name_of(videos[i].path.parent_path()) + QStringLiteral(")");
        }
    }
    // Where those are shared too: numbered from the second on.
    std::map<std::string, int> seen;
    for (QString& name : names) {
        const int count = ++seen[key(name)];
        if (count > 1) {
            name += QStringLiteral(" ") + QString::number(count);
        }
    }
    return names;
}

std::vector<BundleFile> metric_graph_files(const std::vector<BundleVideo>& videos, const BundleStyle& style,
                                           bool together) {
    std::vector<BundleFile> files;
    if (videos.empty()) {
        return files;
    }
    const std::vector<QString> names = bundle_names(videos);
    // A panel of its own, never shown: a line per video, under an identity
    // of the export's own. It saves nothing: its queue never starts a thread.
    WriteQueue no_writes;
    OffScreenWindow window(style.colours);
    GraphPanel panel(style.colors, no_writes, window, window);
    std::vector<GraphPanel::Run> runs;
    for (std::size_t i = 0; i < videos.size(); ++i) {
        runs.push_back({videos[i].result, names[i], "bundle:" + std::to_string(i)});
    }
    panel.add_runs(runs);
    const std::vector<std::string> keys = panel.scored_metrics();
    for (const std::string& key : keys) {
        const QString metric = qt_text(metric_definition(key).label);
        for (std::size_t i = 0; i < videos.size(); ++i) {
            if (videos[i].result->has_metric(key)) {
                files.emplace_back(png_name(names[i], metric),
                                   png_bytes(panel.render_export_image(key, {runs[i].identity}, style.size)));
            }
        }
    }
    if (together && videos.size() > 1) {
        for (const std::string& key : keys) {
            files.emplace_back(png_name(all_videos(), qt_text(metric_definition(key).label)),
                               png_bytes(panel.render_export_image(key, {}, style.size)));
        }
    }
    return files;
}

SavedBitrates saved_bitrates(std::vector<BundleVideo>& videos, const std::vector<std::filesystem::path>& folders,
                             const std::filesystem::path& reference, const OwnFile& own,
                             const LoadSavedBitrate& load) {
    SavedBitrates saved;
    if (videos.empty() || folders.size() != videos.size()) {
        return saved;
    }
    if (!own(folders.front(), true, reference)) {
        saved[reference] = load(folders.front(), true, reference);
    }
    for (std::size_t i = 0; i < videos.size(); ++i) {
        BundleVideo& video = videos[i];
        if (video.result->resample_target || own(folders[i], false, video.path)) {
            continue;  // a resolution test has no file of its own; the file there is this one's
        }
        // Its path and its folder's name, after a character no file name
        // has: no file is read by it, and none is drawn in its place.
        video.bitrate_key = video.path;
        video.bitrate_key += "|";
        video.bitrate_key += folders[i].filename();
        saved[video.bitrate_key] = load(folders[i], false, video.path);
    }
    return saved;
}

std::vector<VideoInfo> bitrate_files(const std::filesystem::path& reference, const std::vector<BundleVideo>& videos,
                                     const SavedBitrates& saved) {
    std::vector<VideoInfo> files;
    if (videos.empty()) {
        return files;
    }
    const auto add = [&files, &saved](const VideoInfo& info, const std::filesystem::path& path) {
        if (!saved.contains(path)) {
            files.push_back(info);
            files.back().path = path;
        }
    };
    add(videos.front().result->source_info, reference);
    for (const BundleVideo& video : videos) {
        if (!video.result->resample_target) {
            add(video.result->distorted_info, video.bitrate_path());
        }
    }
    return files;
}

std::vector<BundleFile> bitrate_graph_files(const BitratePanel& read, const std::filesystem::path& reference,
                                            const std::vector<BundleVideo>& videos, const BundleStyle& style,
                                            std::vector<QString>& missing, const SavedBitrates& saved) {
    std::vector<BundleFile> files;
    if (videos.empty()) {
        return files;
    }
    const std::vector<QString> names = bundle_names(videos);
    const auto is_read = [&read, &saved](const std::filesystem::path& path) {
        if (const auto found = saved.find(path); found != saved.end()) {
            return found->second.has_value();
        }
        return read.state_of(path) == BitrateState::complete;
    };
    if (!is_read(reference)) {
        missing.push_back(name_of(reference));
    }
    for (const BundleVideo& video : videos) {
        if (!is_read(video.bitrate_path())) {
            missing.push_back(name_of(video.path));
        }
    }
    // Drawn from `paths` (the reference first), in a panel of its own.
    const auto drawn = [&](const std::vector<std::filesystem::path>& paths) -> std::optional<std::string> {
        OffScreenWindow window(style.colours);
        BitratePanel panel(style.colors, read.pool(), window, window);
        panel.adopt_read(read, paths, saved);
        if (std::none_of(paths.begin(), paths.end(), is_read)) {
            return std::nullopt;
        }
        return png_bytes(panel.render_export_image(style.size));
    };
    const QString bitrate = app::tr("Bitrate");
    if (videos.size() > 1) {
        std::vector<std::filesystem::path> all{reference};
        for (const BundleVideo& video : videos) {
            all.push_back(video.bitrate_path());
        }
        if (const std::optional<std::string> png = drawn(all)) {
            files.emplace_back(png_name(all_videos(), bitrate), *png);
        }
    }
    for (std::size_t i = 0; i < videos.size(); ++i) {
        if (!is_read(videos[i].bitrate_path())) {
            continue;  // the reference alone says nothing of this video
        }
        if (const std::optional<std::string> png = drawn({reference, videos[i].bitrate_path()})) {
            files.emplace_back(png_name(names[i], bitrate), *png);
        }
    }
    return files;
}

}  // namespace vml::app
