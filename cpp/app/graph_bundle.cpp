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

// Encodes a QPixmap as PNG bytes.
std::string png_bytes(const QPixmap& image) { return image_bytes(image.toImage(), "PNG"); }

// Archive filename "<stem> - <what>.png" (sanitized, UTF-8).
std::string png_name(const QString& stem, const QString& what) {
    return file_safe(stem + QStringLiteral(" - ") + what).toStdString() + ".png";
}

// Stem used for combined multi-video graphs in an archive.
QString all_videos() { return app::tr("All test videos"); }

// Minimal stub host for an off-screen BitratePanel used during export:
// supplies only the export chart colors and ignores all UI/IO callbacks.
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
    // Compare using sanitized, platform-normalized filenames (issue #131) so
    // names that map to the same file (e.g. "a?b" vs "a_b", or case-only
    // differences on Windows) do not overwrite each other.
    const auto key = [](const QString& name) { return platform::name_as_compared(file_safe(name).toStdString()); };
    std::vector<QString> names;
    std::map<std::string, int> uses;
    for (const BundleVideo& video : videos) {
        names.push_back(video.label.isEmpty() ? text_of(video.path.stem()) : video.label);
        ++uses[key(names.back())];
    }
    // Disambiguate colliding stems with their parent folder name.
    for (std::size_t i = 0; i < names.size(); ++i) {
        if (uses[key(names[i])] > 1) {
            names[i] += QStringLiteral(" (") + name_of(videos[i].path.parent_path()) + QStringLiteral(")");
        }
    }
    // Reserve every original name before assigning suffixes. Another video may
    // already be called "clip (folder) 2", even if it appears later.
    uses.clear();
    for (const auto& name : names) {
        uses.emplace(key(name), 0);
    }
    if (names.size() > 1) {
        uses[key(all_videos())] = 1;
    }
    for (QString& name : names) {
        int& count = uses.at(key(name));
        if (++count == 1) {
            continue;
        }
        const QString base = name + QStringLiteral(" ");
        for (;; ++count) {
            name = base + QString::number(count);
            if (uses.emplace(key(name), 1).second) {
                break;
            }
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
    // Shared across all picture callbacks and freed once the last finishes.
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
            if (videos[i].result->has_metric(metric->key)) {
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

SavedBitrates saved_bitrates(std::vector<BundleVideo>& videos,
                             const std::filesystem::path& reference, const OwnFile& own,
                             const LoadSavedBitrate& load) {
    SavedBitrates saved;
    if (videos.empty()) return saved;
    const auto& source_folder = videos.front().saved_folder;
    if (source_folder && !own(*source_folder, true, reference)) {
        saved[reference] = load(*source_folder, true, reference);
    }
    for (BundleVideo& video : videos) {
        const auto& folder = video.saved_folder;
        if (!folder || video.result->resample_target || own(*folder, false, video.path)) continue;
        // Synthetic key using '|' (invalid in filenames) so it never collides with a real path.
        video.bitrate_key = video.path;
        video.bitrate_key += "|";
        video.bitrate_key += folder->filename();
        saved[video.bitrate_key] = load(*folder, false, video.path);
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
                                          std::vector<QString>& missing, SavedBitrates saved) {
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
    const bool has_reference = is_read(reference);
    if (!has_reference) missing.push_back(name_of(reference));
    std::vector<std::filesystem::path> all{reference};
    std::vector<std::size_t> available;
    for (std::size_t i = 0; i < videos.size(); ++i) {
        all.push_back(videos[i].bitrate_path());
        if (is_read(all.back())) {
            available.push_back(i);
        } else {
            missing.push_back(name_of(videos[i].path));
        }
    }
    if (available.empty() && (!has_reference || videos.size() == 1)) return pictures;
    const auto files = read.files_to_draw(all, std::move(saved));
    // Renders `paths` (reference first) in a dedicated off-screen BitratePanel.
    const QString bitrate = app::tr("Bitrate");
    const auto add = [&](const QString& stem, std::vector<std::filesystem::path> paths) {
        pictures.push_back({png_name(stem, bitrate), [files, paths = std::move(paths), style, &pool = read.pool()] {
                                OffScreenWindow window(style.colours);
                                BitratePanel panel(style.colors, pool, window, window);
                                panel.chart->set_line_width(style.line_width);
                                panel.show_files(files, paths);
                                return png_bytes(panel.render_export_image(style.size));
                            }});
    };
    if (videos.size() > 1) {
        add(all_videos(), std::move(all));
    }
    for (const std::size_t i : available) {
        add(names[i], {reference, videos[i].bitrate_path()});
    }
    return pictures;
}

}  // namespace vml::app
