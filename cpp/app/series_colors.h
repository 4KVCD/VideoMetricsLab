// Consistent video color and line-style assignments shared across Metric Graphs,
// Bitrate Viewer, Worst Frames, and exported graphs. Slots follow the Videos list
// order (cycling solid -> dashed -> dotted -> dash-dot once the palette wraps);
// the reference is gray. Manual per-path overrides persist in Settings::graph_video_looks.
#pragma once

#include <QColor>
#include <QObject>
#include <QPixmap>
#include <QRectF>
#include <QString>
#include <QStyledItemDelegate>

#include <array>
#include <cstddef>
#include <filesystem>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <vector>

class QMenu;
class QPainter;
class QWidget;

namespace vml::app {

// Palettes indexed by slot: Standard is seaborn "deep" with gray replaced by teal
// (gray is reserved for the reference); Color-blind safe is Okabe-Ito without black.
inline constexpr std::array<const char*, 10> series_palette{"#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B2",
                                                            "#937860", "#DA8BC3", "#1F9E89", "#CCB974", "#64B5CD"};
inline constexpr std::array<const char*, 7> colorblind_palette{"#E69F00", "#56B4E9", "#009E73", "#F0E442",
                                                               "#0072B2", "#D55E00", "#CC79A7"};
inline constexpr const char* reference_color = "#8C8C8C";

// Graph line dash styles.
enum class LineDash { solid, dashed, dotted, dash_dot, long_dash };
inline constexpr std::array<LineDash, 5> line_dashes{LineDash::solid, LineDash::dashed, LineDash::dotted,
                                                     LineDash::dash_dot, LineDash::long_dash};
// Serializes/parses LineDash names for settings.json ("solid", "dashed", "dotted", "dash_dot", "long_dash").
const char* dash_name(LineDash dash);
std::optional<LineDash> dash_named(const std::string& name);
// Returns alternating dash/gap lengths in multiples of pen width (empty for solid).
std::vector<double> dash_pattern(LineDash dash);

// Color and dash style assigned to a video series.
struct VideoLook {
    QColor color;
    LineDash dash = LineDash::solid;
    bool operator==(const VideoLook&) const = default;
};

// Palette selector corresponding to Settings::graph_palette ("standard" or "colorblind").
enum class GraphPalette { standard, colorblind };
GraphPalette graph_palette_named(const std::string& name);
// Computes the color and dash style for 0-based `slot` in `palette`.
VideoLook slot_look(GraphPalette palette, std::size_t slot);

// Renders a color/dash swatch for table legends and exported graph keys (`size` in logical px).
QPixmap look_swatch(const VideoLook& look, int size, qreal ratio = 1.0);
void paint_look_swatch(QPainter& painter, const QRectF& square, const VideoLook& look);

// Manages video color/dash slot assignments and user overrides on the UI thread.
class VideoColors : public QObject {
    Q_OBJECT

public:
    explicit VideoColors(QObject* parent = nullptr);

    // Canonicalized path key (lowercased with backslashes on Windows).
    static QString path_key(const std::filesystem::path& path);
    // Returns the effective look for `path` (manual pick > reference gray > assigned slot).
    VideoLook look_for(const std::filesystem::path& path);
    QColor for_path(const std::filesystem::path& path) { return look_for(path).color; }

    // Synchronizes slots with the Videos list: existing listed videos keep their slots,
    // new ones take the lowest free slots in list order, and removed ones release theirs.
    // Unlisted videos (imports, saved results) yield any slot claimed by a listed video.
    void set_list(const std::optional<std::filesystem::path>& reference,
                  const std::vector<std::filesystem::path>& tests);
    void set_palette(GraphPalette palette);
    GraphPalette palette() const { return palette_; }

    // Persisted manual overrides (JSON array of {"path", "color", "dash"}, newest last, capped at most_picked).
    static constexpr std::size_t most_picked = 300;
    void load_picked(const std::string& json);
    std::string picked_json() const;

    // Sets a manual color and/or dash override (nullopt keeps existing), or clears both.
    void pick(const std::filesystem::path& path, std::optional<QColor> color, std::optional<LineDash> dash);
    void forget_pick(const std::filesystem::path& path);
    bool picked(const std::filesystem::path& path) const { return picked_.contains(path_key(path)); }

    // Populates or displays the swatch context menu (Color..., line styles, Reset to default).
    void fill_menu(QMenu& menu, const std::filesystem::path& path, QWidget* parent);
    void choose(const std::filesystem::path& path, QWidget* parent);

signals:
    // Emitted whenever any video's effective color or dash changes.
    void looks_changed();
    // Emitted when manual picks change and need to be persisted to Settings.
    void picks_changed();

private:
    struct Picked {
        std::optional<QColor> color;
        std::optional<LineDash> dash;
        long long order = 0;  // Monotonic sequence for LRU eviction in trim_picked()
    };
    // Returns the lowest unused slot index (ignoring unlisted videos when `listed_only` is true).
    std::size_t free_slot(bool listed_only = false) const;
    void trim_picked();
    GraphPalette palette_ = GraphPalette::standard;
    std::map<QString, std::size_t> slots_;
    std::set<QString> listed_;  // Path keys currently owned by the Videos list
    QString reference_;
    std::map<QString, Picked> picked_;
    long long next_order_ = 0;
};

// Item delegate that emits clicked(row) only when the user clicks the decoration swatch
// (ignoring clicks on the checkbox or label), using QStyle's decoration rect.
class ColorSwatchDelegate : public QStyledItemDelegate {
    Q_OBJECT

public:
    using QStyledItemDelegate::QStyledItemDelegate;

signals:
    void clicked(int row);

protected:
    bool editorEvent(QEvent* event, QAbstractItemModel* model, const QStyleOptionViewItem& option,
                     const QModelIndex& index) override;
};

}  // namespace vml::app
