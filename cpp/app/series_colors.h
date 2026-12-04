// The videos' looks on the graphs, a colour and a line style each (the
// Python app's vmaf_app/ui/series_colors.py, grown): one per video, the same
// on Metric Graphs, the Bitrate Viewer, Worst Frames and every exported
// graph. A video's look comes from its place in the Videos list (its slot),
// so the same list gives the same looks every session; past the palette's
// colours, the same colours again dashed, then dotted, then dash-dotted. The
// reference is gray. A look picked by hand on a video's square is kept by
// its path (Settings' graph_video_looks) and wins over its slot's.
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

// The palettes' colours, given out by slot. Standard: seaborn's "deep" with
// its gray (which read as "no colour") replaced by a teal; gray is the
// reference's. Color-blind safe: Okabe and Ito's, without its black.
inline constexpr std::array<const char*, 10> series_palette{"#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B2",
                                                            "#937860", "#DA8BC3", "#1F9E89", "#CCB974", "#64B5CD"};
inline constexpr std::array<const char*, 7> colorblind_palette{"#E69F00", "#56B4E9", "#009E73", "#F0E442",
                                                               "#0072B2", "#D55E00", "#CC79A7"};
inline constexpr const char* reference_color = "#8C8C8C";

// A line's style.
enum class LineDash { solid, dashed, dotted, dash_dot, long_dash };
inline constexpr std::array<LineDash, 5> line_dashes{LineDash::solid, LineDash::dashed, LineDash::dotted,
                                                     LineDash::dash_dot, LineDash::long_dash};
// Its name in settings.json ("solid", "dashed", "dotted", "dash_dot", "long_dash"), and back (none: not one).
const char* dash_name(LineDash dash);
std::optional<LineDash> dash_named(const std::string& name);
// The pattern, on and off in turn, in widths of the line (empty: solid).
std::vector<double> dash_pattern(LineDash dash);

// A video's look.
struct VideoLook {
    QColor color;
    LineDash dash = LineDash::solid;
    bool operator==(const VideoLook&) const = default;
};

// Settings' graph_palette: "standard" or "colorblind".
enum class GraphPalette { standard, colorblind };
GraphPalette graph_palette_named(const std::string& name);
// The look of slot `slot` (from 0) in `palette`: its colour, dashed past the
// palette's colours, dotted past twice as many, dash-dotted past three
// times, then solid again.
VideoLook slot_look(GraphPalette palette, std::size_t slot);

// A look as a small picture: a square of its colour for a solid line, its
// dashes drawn in its colour otherwise; for the tables' squares and the
// exported graphs' keys. `size` in pixels of the mouse, at `ratio`.
QPixmap look_swatch(const VideoLook& look, int size, qreal ratio = 1.0);
void paint_look_swatch(QPainter& painter, const QRectF& square, const VideoLook& look);

// The window's video looks, changed on the window's thread only.
class VideoColors : public QObject {
    Q_OBJECT

public:
    explicit VideoColors(QObject* parent = nullptr);

    // A video's key: its full path, in one case on Windows, whose paths are
    // either.
    static QString path_key(const std::filesystem::path& path);
    // The video's look: the one picked for it, else the reference's gray,
    // else its slot's (given the lowest free slot the first time, if the
    // Videos list hasn't given it one).
    VideoLook look_for(const std::filesystem::path& path);
    QColor for_path(const std::filesystem::path& path) { return look_for(path).color; }

    // The Videos list: its reference, and its test videos in order. A video
    // in it keeps its slot while it stays; one new to it takes the lowest
    // free slot, in the list's order; one gone frees its slot. Videos not in
    // the list (a run file imported, a saved result opened, a file added to
    // the Bitrate Viewer by hand, a bundle's saved results) take a slot no
    // listed video holds; one a listed video needs is given up, and the
    // video takes another when next asked.
    void set_list(const std::optional<std::filesystem::path>& reference,
                  const std::vector<std::filesystem::path>& tests);
    void set_palette(GraphPalette palette);
    GraphPalette palette() const { return palette_; }

    // The looks picked by hand, as settings.json keeps them
    // (graph_video_looks): a JSON array of {"path", "color", "dash"}, the
    // newest last, at most most_picked of them.
    static constexpr std::size_t most_picked = 300;
    void load_picked(const std::string& json);
    std::string picked_json() const;

    // Picks a video's colour or line (nothing: keeps the other), or forgets
    // both (back to its slot's).
    void pick(const std::filesystem::path& path, std::optional<QColor> color, std::optional<LineDash> dash);
    void forget_pick(const std::filesystem::path& path);
    bool picked(const std::filesystem::path& path) const { return picked_.contains(path_key(path)); }

    // The menu a video's square opens: Color..., the five lines (its own
    // ticked), and Back to its own. Filled into `menu`, for the tests;
    // choose() shows it at the pointer.
    void fill_menu(QMenu& menu, const std::filesystem::path& path, QWidget* parent);
    void choose(const std::filesystem::path& path, QWidget* parent);

signals:
    // Any video's look changed: the views ask for theirs again.
    void looks_changed();
    // A look picked or forgotten: the settings save picked_json().
    void picks_changed();

private:
    struct Picked {
        std::optional<QColor> color;
        std::optional<LineDash> dash;
        long long order = 0;  // newer picks are larger
    };
    // The lowest slot no listed video holds (and, unless `listed_only`, no
    // other video either).
    std::size_t free_slot(bool listed_only = false) const;
    void trim_picked();
    GraphPalette palette_ = GraphPalette::standard;
    std::map<QString, std::size_t> slots_;
    std::set<QString> listed_;  // the keys whose slot the Videos list gave
    QString reference_;
    std::map<QString, Picked> picked_;
    long long next_order_ = 0;
};

// Draws a table's colour squares, and says when one is clicked (only the
// square, not the tick box or the name). The square's place is the style's
// own, so it follows the style, the display's scale and the scrolling.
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
