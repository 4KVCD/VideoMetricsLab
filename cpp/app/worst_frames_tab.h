// Worst Frames tab (#24): interactive workbench for inspecting worst-frame dips
// and weak segments. Left column: video selector, weak-segment profile/rules
// editor, and hovered/selected frame details. Right column: metric selector
// pills, annotated metric chart, and Worst frames / Weak segments tables.
#pragma once

#include <filesystem>
#include <QColor>
#include <QPixmap>
#include <QString>
#include <QWidget>

#include <array>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "export_indicator.h"
#include "quick_save.h"
#include "dialogs.h"
#include "panel_exports.h"
#include "segment_rules_editor.h"
#include "series_colors.h"
#include "theme.h"
#include "worst_frame_list.h"
#include "vml/metrics.h"
#include "vml/results.h"
#include "vml/segment_presets.h"
#include "vml/segment_profiles.h"
#include "vml/weak_frames.h"

class QBoxLayout;
class QComboBox;
class QLabel;
class QMenu;
class QPushButton;
class QSpinBox;
class QTabBar;
class QTableWidget;
class QToolButton;
class QVBoxLayout;

namespace vml::app {

class InPlaceName;

class ChartWidget;
class ElidedLabel;
class TabPills;

// One scored video entry supplied from Metric Graphs.
struct WeakFramesVideo {
    std::string identity;  // SeriesEntry::identity / Video Compare pair key
    QString label;         // full name for chart title, tooltips, and exports
    std::shared_ptr<const ComparisonResult> result;
    QString shown{};       // shortened display name (falls back to `label` if empty)
    VideoLook look{};      // series color/style from Metric Graphs (or link color if unset)
};

// Preset dip counts offered in the Worst frames dropdown, plus Custom... up to `most_worst_frames`.
inline constexpr std::array<int, 3> worst_frame_counts{10, 25, 50};
inline constexpr int most_worst_frames = 999;

class WorstFramesTab : public QWidget {
    Q_OBJECT

public:
    WorstFramesTab(Dialogs dialogs, PanelExports& exports, QWidget* parent = nullptr);

    // Updates available videos (preserving the current selection if still present).
    void set_videos(std::vector<WeakFramesVideo> videos) { set_videos(std::move(videos), range_); }
    void set_videos(std::vector<WeakFramesVideo> videos, std::optional<std::pair<int, int>> range);
    // Restricts analysis to frames inside `range` (nullopt = entire video).
    void set_range(std::optional<std::pair<int, int>> range);
    // Updates weak-segment profiles from Settings while preserving unsaved edits.
    void set_segment_profiles(std::vector<SegmentProfile> profiles, const std::string& in_use);
    // Sets the number of dips listed (preset or Custom... up to `most_worst_frames`).
    void set_worst_count(int count);

    // Active SegmentRules including any active frame range.
    SegmentRules rules() const;
    // Rules to persist to a profile: excludes frame range and preserves any
    // conditions on metrics absent from the current video (unless replaced by a preset).
    SegmentRules rules_to_save() const;
    const WeakFramesVideo* chosen_video() const;
    // Active metric (not named `metric()` to avoid hiding QPaintDevice::metric()).
    const MetricDefinition* shown_metric() const { return metric_; }
    // Sets the preferred metric key (used when syncing metric selection across tabs).
    void prefer_metric(const std::string& key);
    const std::vector<WeakSegment>& segments() const { return segments_; }
    // Builds a WorstFrameList of the currently displayed dips for Video Compare.
    WorstFrameList shown_list() const;
    // Syncs the remembered table row when Video Compare steps to a stop in this tab's list.
    void keep_worst_frame(const std::string& identity, const std::string& metric, int frame, bool segment = false);

    // Minimum chart height (at 100% scale) so axis ticks remain readable.
    static constexpr int least_graph_height = 160;

    // Widget accessors for unit tests.
    SegmentRulesEditor* editor() const { return editor_; }
    QTableWidget* videos_table() const { return videos_table_; }
    QTableWidget* worst_table() const { return worst_table_; }
    QTableWidget* segments_table() const { return segments_table_; }
    QTabBar* metric_bar() const { return metric_bar_; }
    QComboBox* profile_combo() const { return profile_combo_; }
    QComboBox* count_combo() const { return count_combo_; }
    QToolButton* legend_button() const { return legend_button_; }
    QSpinBox* count_spin() const { return count_spin_; }
    QPushButton* save_button() const { return save_button_; }
    QPushButton* save_new_button() const { return save_new_button_; }
    InPlaceName* profile_name_field() const { return profile_name_; }
    QPushButton* preset_button() const { return preset_button_; }
    QLabel* conditions_note() const { return conditions_note_; }
    ChartWidget* chart() const { return chart_; }
    QLabel* details() const { return details_; }

signals:
    // Emitted when a list row is activated (double-click or Enter) to open in Video Compare.
    void open_requested(const std::string& identity, int frame, const vml::app::WorstFrameList& list);
    // Emitted on Save to profile / Save as new profile (`profile` is "" for Default).
    void rules_saved(const std::string& profile, const vml::SegmentRules& rules);
    void count_changed(int count);
    // Emitted only when the user clicks a metric pill (not on programmatic prefer_metric).
    void metric_chosen(const std::string& key);

protected:
    // Reflows the two tables side-by-side vs. stacked when `work_` resizes.
    bool eventFilter(QObject* watched, QEvent* event) override;
    // Repaints the legend info icon when the theme/palette changes.
    void changeEvent(QEvent* event) override;

private:
    QWidget* build_toolbar();
    // Populates per-card "Save as..." menus when their card has data.
    void fill_worst_menu(QMenu& menu);
    void fill_graph_menu(QMenu& menu);
    void fill_segments_menu(QMenu& menu);
    std::vector<SaveButton*> saves_;  // card save buttons refreshed on state changes
    QWidget* build_conditions();
    QWidget* build_lists();
    struct ListSort;
    // Builds a sortable, Enter/double-click-activatable result table.
    QTableWidget* make_list(std::optional<ListSort>& sort, void (WorstFramesTab::*fill)(const SegmentRules&));
    QWidget* build_details();
    // Updates chart cursor and Details panel on graph hover (snapping to nearby worst dots).
    void hover_at(double time);
    void hover_left();
    void show_details();
    // Formats monospaced readout lines for a single frame or weak segment.
    QString frame_details(int frame) const;
    QString segment_details(const WeakSegment& segment) const;
    void choose_video(int index);
    void choose_metric(const std::string& key);
    void fill_metric_bar();
    void reorder_metrics();
    // Recomputes video summaries, chart, both tables, and condition notes.
    void refresh();
    void refresh_metric(const SegmentRules& current);
    void refresh_worst(const SegmentRules& current);
    void refresh_chart();
    void fill_worst(const SegmentRules& current);
    void fill_segments(const SegmentRules& current);
    void show_condition_counts(const SegmentRules& current);
    void show_saved_state();
    void start_from_profile();
    std::string profile_name() const;
    SegmentProfile* picked_profile();
    bool has_metric(const std::string& key) const;
    void load_preset(const SegmentPreset& preset);
    // Export availability, suggested filenames, and lazy content generators per card.
    bool graph_shown() const;
    bool worst_shown() const;
    bool segments_shown() const;
    QString graph_name() const;
    QString graph_title() const;
    std::function<QPixmap(const QString& title)> graph_picture() const;
    QString worst_stem() const;
    std::string worst_text(const std::string& format) const;
    QString segments_stem() const;
    std::function<std::string()> segments_text(const std::string& format) const;
    void save_graph_as();
    void save_worst_as(const std::string& format);
    void save_segments_as(const std::string& format);
    // Places Worst frames and Weak segments side-by-side if both natural widths fit, else stacked.
    void arrange_lists();
    // Resizes `table` columns to contents, records its natural width, and calls arrange_lists().
    void fit_list(QTableWidget* table, int& width);
    // Fits the Videos table height to its rows (up to 5 rows).
    void fit_videos_height();
    std::optional<int> worst_frame_of_row(int row) const;
    const WorstFrame* selected_worst() const;
    const WeakSegment* selected_segment() const;
    // Resolves the underlying `segments_` index for visual `row` (even when sorted).
    std::optional<std::size_t> segment_of_row(int row) const;
    // Active column sort state (keyed by header label so it survives table refills).
    struct ListSort {
        QString heading;
        Qt::SortOrder order = Qt::AscendingOrder;
    };
    std::optional<ListSort> worst_sort_;
    std::optional<ListSort> segments_sort_;
    void sort_list(QTableWidget* table, std::optional<ListSort>& sort);
    void open_selected();
    // Restores selection and scroll position for `kept_` after tables are refilled.
    void select_kept();

    PanelExports& exports_;
    Dialogs dialogs_;
    std::vector<WeakFramesVideo> videos_;
    // Identifies a video by graph identity and (distorted, source) paths so a
    // re-scored video with a new identity can still be re-selected.
    struct VideoRef {
        std::string identity;
        std::filesystem::path file;
        std::filesystem::path reference;
    };
    static VideoRef ref_of(const WeakFramesVideo& video);
    VideoRef chosen_;  // currently displayed video
    VideoRef wanted_;  // user's explicitly chosen video (restored if it reappears)
    std::vector<std::string> keys_;  // scored metric keys for the chosen video
    const MetricDefinition* metric_ = nullptr;
    std::string preferred_;  // preferred metric key across videos/tabs
    std::optional<std::pair<int, int>> range_;
    int count_ = worst_frame_counts.front();
    std::vector<SegmentProfile> profiles_;
    SegmentRules saved_;
    std::vector<WeakCondition> unshown_;
    bool preset_loaded_ = false;
    std::vector<WeakSegment> segments_;
    std::vector<WorstFrame> worst_;
    // Per-sample chart marker indices (0 = none, 1 = worst dot, 2 = selected worst dot).
    std::vector<std::uint8_t> marks_;
    std::vector<QColor> mark_colors_;
    std::map<int, std::size_t> marked_points_;  // frame -> sample index in `marks_`
    void refresh_mark_colors();
    VideoLook line_look() const;
    void mark_picked(std::optional<int> frame);
    bool building_ = true;
    // Remembers the last selected list row across refreshes and Video Compare round-trips.
    struct Kept {
        std::string identity;
        bool segment = false;
        std::string metric;  // metric key when `segment == false`
        int frame = 0;
    };
    std::optional<Kept> kept_;
    bool filling_ = false;

    QTableWidget* videos_table_ = nullptr;
    QTabBar* metric_bar_ = nullptr;        // hidden backing bar for `metric_pills_`
    TabPills* metric_pills_ = nullptr;
    QComboBox* profile_combo_ = nullptr;
    InPlaceName* profile_name_ = nullptr;  // inline editor over `profile_combo_` for new profile names
    QPushButton* preset_button_ = nullptr;
    QPushButton* save_button_ = nullptr;
    QPushButton* save_new_button_ = nullptr;
    SegmentRulesEditor* editor_ = nullptr;
    QWidget* editor_holder_ = nullptr;
    QLabel* saved_note_ = nullptr;
    QLabel* summary_ = nullptr;
    QLabel* conditions_note_ = nullptr;
    ElidedLabel* video_title_ = nullptr;
    QWidget* inputs_ = nullptr;            // left column (videos, conditions, details)
    QWidget* split_ = nullptr;
    ChartWidget* chart_ = nullptr;
    const MetricDefinition* charted_ = nullptr;  // metric currently plotted on `chart_`
    QBoxLayout* lists_layout_ = nullptr;
    int worst_width_ = 0;                  // cached natural width of `worst_table_`
    int segments_width_ = 0;               // cached natural width of `segments_table_`
    QWidget* worst_card_ = nullptr;
    QWidget* segments_card_ = nullptr;
    QComboBox* count_combo_ = nullptr;
    QSpinBox* count_spin_ = nullptr;       // shown when "Custom..." is selected
    QToolButton* legend_button_ = nullptr; // opens GraphLegend popup
    void open_legend();
    void apply_count(int count);
    QTableWidget* worst_table_ = nullptr;
    QLabel* worst_note_ = nullptr;
    QTableWidget* segments_table_ = nullptr;
    QLabel* empty_note_ = nullptr;
    QWidget* work_ = nullptr;
    QLabel* details_hint_ = nullptr;
    QLabel* details_ = nullptr;            // monospaced frame/segment readout
    std::optional<int> hover_frame_;       // frame under chart cursor, if any
};

}  // namespace vml::app
