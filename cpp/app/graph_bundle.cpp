#include "graph_bundle.h"

#include <QPixmap>

#include <algorithm>
#include <map>
#include <string>

#include "bitrate_panel.h"
#include "export_indicator.h"
#include "i18n.h"
#include "metric_graph.h"
#include "metric_order.h"
#include "panel_exports.h"
#include "vml/metrics.h"
#include "vml/platform/system.h"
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

// The window, as a Bitrate Viewer drawn apart from its tab sees it: exports
// drawn in the export's colours; nothing else asked, said, saved or read.
class OffScreenWindow final : public PanelExports, public BitratePanel::Host {
public:
    explicit OffScreenWindow(theme::ChartColours colours) : colours_(std::move(colours)) {}

    theme::ChartColours export_colours() const override { return colours_; }
    void report_export(const ExportOutcome& /*outcome*/) override {}
    QuickSaves quick_saves() const override { return {}; }
    void notify_failed(const QString& /*line*/, const QString& /*details*/) override {}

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

std::vector<BundlePicture> metric_graphs(const std::vector<BundleVideo>& videos, const BundleStyle& style,
                                         bool together) {
    const std::vector<QString> names = bundle_names(videos);
    std::vector<ExportedVideo> exported;
    std::vector<std::size_t> every;
    for (std::size_t i = 0; i < videos.size(); ++i) {
        const ComparisonResult& result = *videos[i].result;
        exported.push_back(
            {videos[i].result, line_label(result, names[i]), style.colors->look_for(color_path(result))});
        every.push_back(i);
    }
    // Kept by the pictures, gone with the last of them.
    const auto graphs =
        std::make_shared<ExportedGraphs>(std::move(exported), style.size, style.colours, style.line_width);
    std::vector<BundlePicture> pictures;
    const auto add = [&](const QString& stem, const MetricDefinition* metric, std::vector<std::size_t> shown) {
        pictures.push_back({png_name(stem, qt_text(metric->label)), [graphs, metric, shown = std::move(shown)] {
                                return png_bytes(graphs->draw(*metric, shown));
                            }});
    };
    std::vector<const MetricDefinition*> scored;
    for (const MetricDefinition* metric : shown_metrics()) {
        const std::size_t before = pictures.size();
        for (const std::size_t i : every) {
            if (videos[i].result->has_metric(std::string(metric->key))) {
                add(names[i], metric, {i});
            }
        }
        if (pictures.size() > before) {
            scored.push_back(metric);
        }
    }
    if (together && videos.size() > 1) {
        for (const MetricDefinition* metric : scored) {
            add(all_videos(), metric, every);
        }
    }
    return pictures;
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

std::vector<BundlePicture> bitrate_graphs(const BitratePanel& read, const std::filesystem::path& reference,
                                          const std::vector<BundleVideo>& videos, const BundleStyle& style,
                                          std::vector<QString>& missing, const SavedBitrates& saved) {
    std::vector<BundlePicture> pictures;
    if (videos.empty()) {
        return pictures;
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
    std::vector<std::filesystem::path> all{reference};
    for (const BundleVideo& video : videos) {
        all.push_back(video.bitrate_path());
        if (!is_read(video.bitrate_path())) {
            missing.push_back(name_of(video.path));
        }
    }
    const auto files = std::make_shared<const BitratePanel::Files>(read.files_to_draw(all, saved));
    // Of `paths` (the reference first), drawn in a panel of its own.
    const QString bitrate = app::tr("Bitrate");
    const auto add = [&](const QString& stem, const std::vector<std::filesystem::path>& paths) {
        if (std::none_of(paths.begin(), paths.end(), is_read)) {
            return;
        }
        pictures.push_back({png_name(stem, bitrate), [files, paths, style, &pool = read.pool()] {
                                OffScreenWindow window(style.colours);
                                BitratePanel panel(style.colors, pool, window, window);
                                panel.chart->set_line_width(style.line_width);
                                panel.show_files(BitratePanel::files_at(*files, paths));
                                return png_bytes(panel.render_export_image(style.size));
                            }});
    };
    if (videos.size() > 1) {
        add(all_videos(), all);
    }
    for (std::size_t i = 0; i < videos.size(); ++i) {
        if (is_read(videos[i].bitrate_path())) {  // else the reference alone says nothing of this video
            add(names[i], {reference, videos[i].bitrate_path()});
        }
    }
    return pictures;
}

}  // namespace vml::app
