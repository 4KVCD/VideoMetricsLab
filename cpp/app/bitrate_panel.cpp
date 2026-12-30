#include "bitrate_panel.h"

#include <QAbstractItemView>
#include <QButtonGroup>
#include <QCheckBox>
#include <QDragEnterEvent>
#include <QDropEvent>
#include <QHBoxLayout>
#include <QHeaderView>
#include <QLabel>
#include <QMenu>
#include <QMimeData>
#include <QPixmap>
#include <QProgressBar>
#include <QPushButton>
#include <QRadioButton>
#include <QScopedValueRollback>
#include <QTableWidget>
#include <QTableWidgetItem>
#include <QTimer>
#include <QUrl>
#include <QVBoxLayout>

#include <algorithm>
#include <array>
#include <cmath>
#include <exception>
#include <set>
#include <span>

#include "chart.h"
#include "export_image.h"
#include "formatting.h"
#include "frame_controls.h"
#include "frame_types.h"
#include "i18n.h"
#include "table_widgets.h"
#include "label_widgets.h"
#include "layout_widgets.h"
#include "resolved_paths.h"
#include "series_colors.h"
#include "theme.h"
#include "vml/analysis_request.h"
#include "vml/app_log.h"
#include "vml/ffprobe.h"
#include "vml/file_fingerprint.h"
#include "vml/frame_times.h"
#include "vml/geometry.h"
#include "vml/platform/system.h"
#include "vml/python_json.h"
#include "vml/time_format.h"
#include "window_helpers.h"

namespace vml::app {

namespace {

const app_log::Logger logger("vml.bitrate");

// Display name for an entry in the table, graph, and legends.
QString entry_name(const BitrateEntry& entry) {
    return entry.label.isEmpty() ? name_of(entry.path) : entry.label;
}

std::optional<BitrateSummary> shown_summary(const BitrateEntry& entry, bool selected) {
    // The frame range's figures while one is chosen (none for a video with
    // none of its frames), else the whole video's.
    return !entry.data                          ? std::nullopt
           : selected                          ? entry.range_summary
                                                : std::optional<BitrateSummary>(entry.data->summary);
}

std::shared_ptr<const BitratePlot> entry_plot(BitrateEntry& entry, BitrateView shown, bool adjust_start) {
    // A file's line for the graph chosen, worked out once.
    if (!entry.data) {
        return nullptr;
    }
    auto& plot = entry.plots[{shown, adjust_start}];
    if (!plot) {
        plot = std::make_shared<const BitratePlot>(shown == BitrateView::frame ? frame_plot(*entry.data, adjust_start)
                                                   : shown == BitrateView::gop ? gop_plot(*entry.data, adjust_start)
                                                                               : second_plot(*entry.data, adjust_start));
    }
    return plot;
}

QString chart_title(const QString& label) {
    return app::tr("{label} vs time", {{"label", app::tr("Video bitrate")}}) + QStringLiteral(" — ") +
                    label;
}

enum Column { col_use, col_file, col_media, col_duration, col_frames, col_average, col_minimum, col_maximum, col_status };

const char* const hover_hint =
    N_("Hover over the plot to inspect values. Scroll to zoom, drag to pan, Shift+drag to select frames, "
       "and double-click to reset.");
const char* const calculate_tooltip = N_("Calculate bitrate for videos with the Use checkbox checked.");

// Marker colours indexed by FrameType (for ChartSeries::mark_colors).
std::span<const QColor> frame_type_colors() {
    static const std::array<QColor, 4> colors{QColor(), QColor(0xE0, 0xA0, 0x00), QColor(0x3B, 0x82, 0xF6),
                                              QColor(0x22, 0xA3, 0x5A)};
    return colors;
}

// Coloured I/P/B legend HTML (letters are standard codec terms and intentionally untranslated).
QString frame_types_legend_text() {
    const std::span<const QColor> colors = frame_type_colors();
    return QStringLiteral("<b style='color:%1'>I</b> <b style='color:%2'>P</b> <b style='color:%3'>B</b>")
        .arg(theme::readable(colors[frame_type_i]).name(), theme::readable(colors[frame_type_p]).name(),
             theme::readable(colors[frame_type_b]).name());
}

// Frame-type suffix appended to hover readout lines.
QString frame_type_suffix(std::uint8_t type) {
    switch (type) {
    case frame_type_i:
        return QStringLiteral(" (I)");
    case frame_type_p:
        return QStringLiteral(" (P)");
    case frame_type_b:
        return QStringLiteral(" (B)");
    default:
        return {};
    }
}

// Case-folded canonical path key for deduplicating entries.
QString path_key(const std::filesystem::path& path) {
    // Cached per path (resolved_paths.h) because this is queried frequently on the GUI thread.
    return qt_text(platform::path_text(resolved_path(path))).toCaseFolded();
}

QString key_of_text(const QString& path) { return path_key(platform::path_from_text(path.toStdString())); }

// Formats bitrate in kb/s, switching to Mb/s at 1000 kb/s.
QString rate_text(double kbps) {
    if (kbps >= 10'000) {
        return app::tr("{rate:.2f} Mb/s", {{"rate", kbps / 1000}});
    }
    if (kbps >= 1000) {
        return app::tr("{rate:.3f} Mb/s", {{"rate", kbps / 1000}});
    }
    return app::tr("{rate:.0f} kb/s", {{"rate", kbps}});
}

QString status_text(const BitrateEntry& entry) {
    switch (entry.state) {
        case BitrateState::ready: return app::tr("Ready to analyze");
        case BitrateState::queued: return app::tr("Queued");
        case BitrateState::reading: return app::tr("Reading video packets\xE2\x80\xA6");
        case BitrateState::packets_read:
            return app::ntr("{count:,} packet", "{count:,} packets", entry.packets_read);
        case BitrateState::complete: return app::tr("Complete");
        case BitrateState::failed: return app::tr("Failed");
        case BitrateState::stopped: return app::tr("Stopped");
    }
    return {};
}

// Why a file could not be read, as the line under the graph says it.
QString failure_text(const BitrateEntry& entry) {
    return app::tr("Could not analyze {name}: {error}", {{"name", name_of(entry.path)}, {"error", entry.error}});
}

// A file's square: its line's colour, and its dashes if it has any.
QPixmap swatch_of(const BitrateEntry& entry, qreal ratio) {
    return look_swatch(entry.look, 12, ratio);
}

void forget_what_was_read(BitrateEntry& entry) {
    entry.data.reset();
    entry.frame_types.reset();
    entry.plots.clear();
    entry.range_summary.reset();
}

// Index of the point in `times` nearest `time` (earlier on tie), or std::nullopt if empty.
std::optional<std::size_t> nearest_point(const std::vector<double>& times, double time) {
    if (times.empty()) {
        return std::nullopt;
    }
    return nearest_index(times, time);
}

// Index of the frame displayed at `time` (clamped to 0 before stream start). `times` must be non-empty.
std::size_t frame_on_screen(const std::vector<double>& times, double time) {
    return last_at_or_before<double>(times, time).value_or(0);
}

// Maps a plot point index to its frame number (direct on frame view; time lookup on stepped views).
std::size_t frame_shown(const std::vector<double>& packet_times, double start, bool frame_graph, std::size_t index,
                        double time) {
    return frame_graph ? index : frame_on_screen(packet_times, time + start);
}

// Collapses identical frame numbers across lines into one number; otherwise lists each line's frame.
QString frames_text(const QStringList& frames) {
    return frames.count(frames.front()) == frames.size() ? frames.front() : frames.join(QStringLiteral(", "));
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
            VideoInfo info = known ? *known : saved ? saved->info : probe_video(path, ffprobe, cancel);
            info.path = path;
            if (!known && !saved && info.is_raw_stream()) {
                info = raw_stream_as_found(std::move(info), ffprobe, cancel);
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

// ------------------------------------------------------------------- the panel

BitratePanel::BitratePanel(VideoColors* colors, TaskPool& pool, PanelExports& exports, Host& host, QWidget* parent)
    : QWidget(parent), colors_(colors), exports_(exports), host_(host), pool_(pool) {
    dialogs = standard_dialogs(this);
    connect(colors_, &VideoColors::looks_changed, this, [this] { on_video_looks_changed(); });
    setAcceptDrops(true);

    auto* root = new QVBoxLayout(this);
    // VML Modern: the files a card (their title, buttons and table), the
    // graph a card (its view, the chart and its readout), the footer a
    // strip (theme::container).
    QBoxLayout* files = nullptr;
    QWidget* files_card = theme::container("card", false, &files);
    files_card->setObjectName("filesCard");
    root->addWidget(files_card);
    add_file_controls(files);
    add_table(files);
    QBoxLayout* graph = nullptr;
    QWidget* graph_card = theme::container("card", false, &graph);
    graph_card->setObjectName("bitrateGraphCard");
    root->addWidget(graph_card, 1);
    add_plot_controls(graph);
    add_chart(graph);
    add_frame_controls(root);
    add_status_row(root);
    update_buttons();
}

// Add files, Remove selected and Calculate bitrate.
void BitratePanel::add_file_controls(QBoxLayout* root) {
    auto* file_controls = new QHBoxLayout;
    auto* title = title_label(app::tr("Files"));  // the card's title
    title->setContentsMargins(0, 0, 10, 0);
    file_controls->addWidget(title);
    add_button = new QPushButton(app::tr("Add files\xE2\x80\xA6"));
    connect(add_button, &QPushButton::clicked, this, [this] { on_add_files(); });
    remove_button = new QPushButton(app::tr("Remove selected"));
    theme::set_role(remove_button, "quiet");  // VML Modern: read as text
    connect(remove_button, &QPushButton::clicked, this, [this] { on_remove_selected(); });
    analyze_button = new QPushButton(app::tr("Calculate bitrate"));
    theme::set_role(analyze_button, "primary");  // the tab's own action (VML Modern)
    analyze_button->setToolTip(app::tr(calculate_tooltip));
    connect(analyze_button, &QPushButton::clicked, this, [this] { on_calculate_or_stop(); });
    file_controls->addWidget(add_button);
    file_controls->addWidget(remove_button);
    file_controls->addWidget(analyze_button);
    file_controls->addStretch(1);
    root->addLayout(file_controls);
}

// The files' table.
void BitratePanel::add_table(QBoxLayout* root) {
    table = new QTableWidget(0, 9);
    // Tab leaves the table for the next control; the arrows move between its cells.
    table->setTabKeyNavigation(false);
    table->setAccessibleName(app::tr("Files"));
    not_exported(table);  // the files to read: their data is the graph card's save
    auto* swatches = new ColorSwatchDelegate(table);
    connect(swatches, &ColorSwatchDelegate::clicked, this, [this](int row) { choose_video_color(row); });
    table->setItemDelegateForColumn(col_use, swatches);
    table->setHorizontalHeaderLabels({app::tr("Use"), app::tr("Video file"), app::tr("Media info"),
                                      app::tr("Duration"), app::tr("Frames"), app::tr("Average"), app::tr("Minimum"),
                                      app::tr("Maximum"), app::tr("Status")});
    table->setSelectionBehavior(QAbstractItemView::SelectRows);
    table->setSelectionMode(QAbstractItemView::ExtendedSelection);
    make_read_only(table);
    QHeaderView* header = table->horizontalHeader();
    header->setHighlightSections(false);  // a selected row would turn every heading bold
    header->setSectionResizeMode(col_file, QHeaderView::Stretch);
    for (int column = 0; column < table->columnCount(); ++column) {
        if (column != col_file) {
            header->setSectionResizeMode(column, QHeaderView::ResizeToContents);
        }
    }
    table->setMaximumHeight(theme::scaled(230));
    connect(table, &QTableWidget::itemChanged, this, [this](QTableWidgetItem* item) { on_table_item_changed(item); });
    root->addWidget(table);
}

// The plot's view, its start and Reset zoom.
void BitratePanel::add_plot_controls(QBoxLayout* root) {
    // Allow plot controls to wrap on narrow windows while keeping Reset zoom and Save graph right-aligned.
    auto* row = new WrapRow;
    FlowLayout* choices = row->flow();
    choices->setContentsMargins(0, 0, 0, 0);
    auto* view_choice = new QHBoxLayout;
    view_choice->addWidget(new QLabel(app::tr("Plot view:")));
    auto* views = new QButtonGroup(this);
    frame_radio = new QRadioButton(app::tr("Frame based"));
    frame_radio->setToolTip(
        app::tr("Plots the exact encoded size of each individual video frame (useful for spotting I/P/B frame "
                "spikes)."));
    second_radio = new QRadioButton(app::tr("Second based"));
    second_radio->setToolTip(
        app::tr("Plots average video bitrate per 1-second window (the standard view for comparing encoding bitrate "
                "over time)."));
    gop_radio = new QRadioButton(app::tr("GOP based"));
    gop_radio->setToolTip(app::tr("Plots average bitrate per Group of Pictures (from one keyframe to the next)."));
    second_radio->setChecked(true);
    int id = 0;
    for (QRadioButton* button : {frame_radio, second_radio, gop_radio}) {
        views->addButton(button, id++);
        view_choice->addWidget(button);
    }
    choices->addLayout(view_choice);
    // Reset zoom on view switch (via idToggled, which also covers screen-reader toggle actions)
    // and on re-clicking the already-selected view radio (tracked via idPressed + idClicked).
    const auto show_view_again = [this] {
        refresh_plot();
        chart->reset_view();
    };
    connect(views, &QButtonGroup::idPressed, this,
            [this, views](int id) { view_ticked_when_pressed_ = views->button(id)->isChecked(); });
    connect(views, &QButtonGroup::idToggled, this, [show_view_again](int /*id*/, bool ticked) {
        if (ticked) {
            show_view_again();
        }
    });
    connect(views, &QButtonGroup::idClicked, this, [this, show_view_again](int /*id*/) {
        if (view_ticked_when_pressed_) {
            show_view_again();
        }
    });
    adjust_start_checkbox = new QCheckBox(app::tr("Adjust stream start time to zero"));
    adjust_start_checkbox->setToolTip(
        app::tr("Shifts each video's timeline so its first frame starts at 0:00, aligning files whose containers "
                "have non-zero start timestamps."));
    adjust_start_checkbox->setChecked(true);
    connect(adjust_start_checkbox, &QCheckBox::toggled, this, [this](bool /*checked*/) {
        refresh_plot();
        chart->reset_view();
    });
    choices->addWidget(adjust_start_checkbox);
    // Usable while two lines are drawn (refresh_difference); not saved, as
    // Metric Graphs' box.
    difference_box = new QCheckBox(app::tr("Difference"));
    difference_box->setEnabled(false);
    connect(difference_box, &QCheckBox::toggled, this, [this](bool /*on*/) {
        refresh_difference();
        on_hover_left();
    });
    choices->addWidget(difference_box);
    // Not saved, as the Difference box.
    frame_types_box = new QCheckBox(app::tr("Frame types"));
    frame_types_box->setToolTip(app::tr("Marks each frame of the Frame based graph with its type: I, P or B."));
    frame_types_legend = new QLabel(frame_types_legend_text());
    connect(frame_types_box, &QCheckBox::toggled, this, [this](bool on) {
        show_frame_types_box();
        // The chart's DrawnLine owns the same frame types even while the marks are hidden.
        for (const DrawnPlot& drawn : current_plots_) {
            if (on && drawn.frame_types) {
                chart->set_series_marks(drawn.series, *drawn.frame_types, frame_type_colors());
            } else {
                chart->set_series_marks(drawn.series, {}, {});
            }
        }
        chart->clear_key_cursor();
        on_hover_left();
    });
    connect(frame_radio, &QRadioButton::toggled, this, [this](bool /*on*/) { show_frame_types_box(); });
    auto* frame_types = new QHBoxLayout;
    frame_types->addWidget(frame_types_box);
    frame_types->addWidget(frame_types_legend);
    choices->addLayout(frame_types);
    // Keep horizontal spacing consistent between control groups and within nested layouts.
    const int spacing = root->spacing() >= 0 ? root->spacing() : control_spacing(this, Qt::Horizontal);
    choices->setSpacing(18 + 2 * spacing);
    view_choice->setSpacing(spacing);
    frame_types->setSpacing(spacing);
    show_frame_types_box();
    auto* view_buttons = new QHBoxLayout;
    view_buttons->setSpacing(spacing);
    reset_zoom_button = new QPushButton(app::tr("Reset zoom"));
    view_buttons->addWidget(reset_zoom_button);
    // The card's save button, in its top-right corner (issues #224, #261):
    // the graph alone; the bitrate data is its Save as... menu's.
    graph_save = new SaveButton(app::tr("Save graph"), SaveKind::picture);
    graph_save->why_not = [this] { return chart->has_data() ? QString() : nothing_shown_text(); };
    graph_save->describe = [] {
        return quick_save_tooltip(app::tr("the graph as PNG"), {});
    };
    graph_save->save = [this] { exports_.save_picture(png_name(), render_export_image()); };
    graph_save->save_as = [this](QMenu& menu) { fill_graph_menu(menu); };
    view_buttons->addWidget(graph_save);
    choices->add_end(view_buttons);
    root->addWidget(row);
}

// The chart, and its readout under it.
void BitratePanel::add_chart(QBoxLayout* root) {
    chart = new ChartWidget(app::tr("Video bitrate (kb/s)"));
    connect(reset_zoom_button, &QPushButton::clicked, chart, &ChartWidget::reset_view);
    connect(chart, &ChartWidget::hovered, this, [this](double time, double /*value*/) { on_hovered(time); });
    connect(chart, &ChartWidget::left, this, [this] { on_hover_left(); });
    chart->set_range_selection(true);  // Shift+drag selects frames (on_range_dragged)
    // The lowest second and the highest drawn inside the frame, not on it,
    // with room, as BD-rate's axes and this chart's band have (the band's 5 %).
    chart->set_value_margin(0.05);
    connect(chart, &ChartWidget::range_dragged, this,
            [this](double start, double now, bool finished) { on_range_dragged(start, now, finished); });
    root->addWidget(chart, 1);

    // Reserve readout line height (updated in refresh_plot) so hovering doesn't resize the chart.
    hover_label = new ReadoutLabel(app::tr(hover_hint));
    root->addWidget(hover_label);
}

// The footer, as Metric Graphs' is: Go to frame and the frame range, what
// the table's figures are of, and Export at the right end.
void BitratePanel::add_frame_controls(QVBoxLayout* root) {
    // A toolbar of its own, in groups a line apart, as Metric Graphs' is.
    QBoxLayout* row = nullptr;
    QWidget* bar = theme::container("toolbar", true, &row);
    frame_controls = new FrameControls;
    // Go to time and the range in times, as on Metric Graphs: the time of
    // the first line's frames, as the readout's time is (on_frame_requested).
    frame_controls->set_timeline(FrameControls::Timeline{
        [this](int frame) { return time_of_frame(frame); },
        [this](double seconds, bool at_or_after) { return frame_at_time(seconds, at_or_after); }});
    connect(frame_controls, &FrameControls::frame_requested, this, [this](int frame) { on_frame_requested(frame); });
    connect(frame_controls, &FrameControls::range_changed, this, [this](bool finished) { on_range_changed(finished); });
    row->addWidget(frame_controls);
    row->addWidget(theme::separator());
    range_label = new QLabel;
    row->addWidget(range_label);
    row->addStretch(1);
    graph_save->offer_on(chart);
    root->addWidget(bar);
}

// What the views show, and the files' reading in progress.
// The status line of a tab with no files: as it opens, and once emptied.
namespace {
QString empty_status() {
    return app::tr("Frame view shows encoded video-frame size; second and GOP views show video-only bitrate.");
}
}  // namespace

void BitratePanel::add_status_row(QVBoxLayout* root) {
    auto* status_row = new QHBoxLayout;
    status_label = new ElidedLabel;
    status_label->set_text(empty_status());
    progress = new QProgressBar;
    progress->setRange(0, 100);
    progress->setValue(0);
    progress->setMaximumWidth(theme::scaled(220));
    // Hide when idle while retaining layout space so the chart doesn't jump.
    QSizePolicy keep_room = progress->sizePolicy();
    keep_room.setRetainSizeWhenHidden(true);
    progress->setSizePolicy(keep_room);
    progress->setVisible(false);
    status_row->addWidget(status_label, 1);
    status_row->addWidget(progress);
    root->addLayout(status_row);
}

BitratePanel::~BitratePanel() = default;  // tasks_ goes first: a scan's calls are dropped, and it is cancelled

void BitratePanel::changeEvent(QEvent* event) {
    QWidget::changeEvent(event);
    if ((event->type() == QEvent::PaletteChange || event->type() == QEvent::StyleChange) &&
        frame_types_legend != nullptr) {
        frame_types_legend->setText(frame_types_legend_text());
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
        frame_controls->forget_range();  // a range of frames of no video
        refresh_range_label();
        status_label->set_text(empty_status());  // not what was said of files no longer listed (KI-35)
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

// ------------------------------------------------------------------ the table

void BitratePanel::rebuild_table() {
    refresh_table_values();
    update_buttons();
}

void BitratePanel::refresh_table_rows(const std::vector<int>& rows) {
    // As rebuild_table, for these rows alone: those added at the end, or
    // whose text changed.
    populating_ = true;
    table->setRowCount(static_cast<int>(entries_.size()));
    for (const int row : rows) {
        set_table_row(row, entries_[static_cast<std::size_t>(row)].second);
    }
    populating_ = false;
    update_buttons();
}

void BitratePanel::refresh_table_values() {
    populating_ = true;
    table->setRowCount(static_cast<int>(entries_.size()));
    for (std::size_t row = 0; row < entries_.size(); ++row) {
        set_table_row(static_cast<int>(row), entries_[row].second);
    }
    populating_ = false;
}

QTableWidgetItem* BitratePanel::cell(int row, int column) {
    // Put into the table the first time only: Qt refuses setItem for an item
    // the table already holds, with a warning each time.
    QTableWidgetItem* item = table->item(row, column);
    if (item == nullptr) {
        item = new QTableWidgetItem;
        table->setItem(row, column, item);
    }
    return item;
}

void BitratePanel::set_table_row(int row, const BitrateEntry& entry) {
    QTableWidgetItem* use = cell(row, col_use);
    use->setFlags(Qt::ItemIsEnabled | Qt::ItemIsSelectable | Qt::ItemIsUserCheckable);
    use->setCheckState(entry.enabled ? Qt::Checked : Qt::Unchecked);
    use->setData(Qt::DecorationRole, swatch_of(entry, devicePixelRatioF()));
    use->setToolTip(app::tr("Click the square to change this video's color or line, on every graph."));
    QStringList values{entry_name(entry),
                       entry.info ? media_info_string(*entry.info) : QString(),
                       entry.data ? qt_text(format_hms(entry.data->duration(), 2)) : QString(),
                       entry.data ? python_format("{count:,}", {{"count", entry.data->frame_count()}}) : QString(),
                       QString(),
                       QString(),
                       QString(),
                       status_text(entry)};
    if (const std::optional<BitrateSummary> summary = shown_summary(entry, range_chosen())) {
        values[4] = rate_text(summary->average_kbps);
        values[5] = rate_text(summary->minimum_kbps);
        values[6] = rate_text(summary->maximum_kbps);
    }
    for (int column = col_file; column <= col_status; ++column) {
        cell(row, column)->setText(values[column - col_file]);
    }
    cell(row, col_file)->setToolTip(qt_text(platform::path_text(entry.path)));
    // Why the file failed, on its own row: kept with the file, so that a row
    // that moves up as another is removed shows its own.
    cell(row, col_status)->setToolTip(entry.state == BitrateState::failed ? entry.error : QString());
}

void BitratePanel::on_table_item_changed(QTableWidgetItem* item) {
    // A Use box ticked: the file's line shown or hidden.
    if (populating_ || item->column() != col_use) {
        return;
    }
    if (item->row() >= 0 && item->row() < static_cast<int>(entries_.size())) {
        entries_[static_cast<std::size_t>(item->row())].second.enabled = item->checkState() == Qt::Checked;
        refresh_plot();
    }
}

void BitratePanel::choose_video_color(int row) {
    if (row >= 0 && row < static_cast<int>(entries_.size())) {
        colors_->choose(entries_[static_cast<std::size_t>(row)].second.look_path, this);
    }
}

void BitratePanel::on_video_looks_changed() {
    // The squares and lines whose look changed repainted; packets, graphs
    // and zoom kept. Each asked by the path it was first given its look by.
    populating_ = true;
    for (std::size_t row = 0; row < entries_.size(); ++row) {
        BitrateEntry& entry = entries_[row].second;
        const VideoLook look = colors_->look_for(entry.look_path);
        if (look == entry.look) {
            continue;
        }
        entry.look = look;
        cell(static_cast<int>(row), col_use)->setData(Qt::DecorationRole, swatch_of(entry, devicePixelRatioF()));
        chart->set_series_look(entry.series, look);
    }
    populating_ = false;
}

void BitratePanel::update_buttons() {
    const bool running = queue_.reading();
    analyze_button->setText(queue_.stopping() ? app::tr("Stopping\xE2\x80\xA6")
                            : running ? app::tr("Stop")
                                      : app::tr("Calculate bitrate"));
    analyze_button->setToolTip(running ? app::tr("Stop bitrate analysis and keep completed bitrate data.")
                                       : app::tr(calculate_tooltip));
    analyze_button->setEnabled((running || !entries_.empty()) && !queue_.stopping());
    remove_button->setEnabled(!entries_.empty());
    graph_save->refresh();
}

// ------------------------------------------------------------------ the graph

BitrateView BitratePanel::view() const {
    return frame_radio->isChecked() ? BitrateView::frame
           : gop_radio->isChecked() ? BitrateView::gop
                                    : BitrateView::second;
}

void BitratePanel::show_frame_types_box() {
    frame_types_box->setEnabled(frame_radio->isChecked());
    frame_types_legend->setVisible(frame_radio->isChecked() && frame_types_box->isChecked());
}

// Returns whether the chart uses megabits. Only the interactive chart needs hover data.
bool BitratePanel::draw_lines(ChartWidget& chart, Entries& entries, BitrateView shown, bool adjust_start,
                              bool mark_types, std::vector<DrawnPlot>* drawn) {
    std::vector<std::pair<const BitrateEntry*, std::shared_ptr<const BitratePlot>>> plots;
    for (auto& [key, entry] : entries) {
        if (!entry.enabled) {
            continue;
        }
        if (std::shared_ptr<const BitratePlot> plot = entry_plot(entry, shown, adjust_start)) {
            plots.emplace_back(&entry, std::move(plot));
        }
    }
    // Switch y-axis to megabits once any series reaches 1000 kb/s (matching the table's unit switch).
    const bool mega = std::ranges::any_of(plots, [](const auto& item) {
        const std::vector<float>& values = item.second->values;
        return !values.empty() && *std::ranges::max_element(values) >= 1000;
    });
    if (shown == BitrateView::frame) {
        chart.set_y_axis_label(mega ? app::tr("Frame size (Mbit)") : app::tr("Frame size (kbit)"));
    } else {
        if (shown == BitrateView::gop) {
            chart.set_y_axis_label(mega ? app::tr("GOP bitrate (Mb/s)") : app::tr("GOP bitrate (kb/s)"));
        } else {
            chart.set_y_axis_label(mega ? app::tr("Video bitrate (Mb/s)") : app::tr("Video bitrate (kb/s)"));
        }
    }
    for (const auto& [entry, plot] : plots) {
        // Keep backing buffers alive for ChartSeries spans until replaced.
        struct DrawnLine {
            std::shared_ptr<const BitratePlot> plot;
            std::vector<float> mega_values;
            std::shared_ptr<const std::vector<std::uint8_t>> frame_types;
        };
        // Only the frame graph has a point for each frame.
        auto line = std::make_shared<DrawnLine>(
            DrawnLine{plot, {}, shown == BitrateView::frame ? entry->frame_types : nullptr});
        if (mega) {
            line->mega_values = plot->values;
            for (float& value : line->mega_values) {
                value /= 1000;
            }
        }
        const std::vector<float>& values = mega ? line->mega_values : plot->values;
        ChartSeries series{std::span(plot->times), std::span(values), line, entry->look.color, true};
        series.dash = entry->look.dash;
        if (line->frame_types && mark_types) {
            series.marks = *line->frame_types;
            series.mark_colors = frame_type_colors();
        }
        chart.set_series(entry->series, std::move(series));
        if (drawn) {
            const double start = adjust_start ? entry->data->start_time() : 0;
            drawn->push_back({entry_name(*entry), plot, line->frame_types, entry->data, entry->series, start});
        }
    }
    return mega;
}

void BitratePanel::refresh_plot() {
    // Every ticked file's line, for the graph chosen. The zoom is kept, as in Metric Graphs: a line ticked, read or
    // removed leaves the time range in view; another graph or Adjust start resets it.
    chart->clear();
    current_plots_.clear();
    const BitrateView shown = view();
    const bool mega = draw_lines(*chart, entries_, shown, adjust_start_checkbox->isChecked(),
                                 frame_types_box->isChecked(), &current_plots_);
    value_scale_ = mega ? 1000 : 1;
    value_unit_ = shown == BitrateView::frame ? (mega ? app::tr("Mbit") : app::tr("kbit"))
                                              : (mega ? app::tr("Mb/s") : app::tr("kb/s"));
    // Go to frame and the range boxes reach the longest video's last frame.
    long long frames = 0;
    for (const DrawnPlot& drawn : current_plots_) {
        frames = std::max(frames, drawn.data->frame_count());
    }
    frame_controls->set_bounds(0, static_cast<int>(std::max(0LL, frames - 1)));
    // Switch range controls to seconds when plotted videos have differing frame rates.
    bool other_rates = false;
    for (std::size_t i = 1; i < current_plots_.size(); ++i) {
        other_rates = other_rates || other_frame_rates(*current_plots_.front().data, *current_plots_[i].data);
    }
    const bool was_in_seconds = frame_controls->range_in_seconds();
    frame_controls->set_range_in_seconds(
        other_rates, app::tr("These videos have different frame rates, so a frame number is a different moment in "
                             "each: give the range in time, below, or drag across the graph."));
    if (was_in_seconds != other_rates || frame_controls->selected_seconds()) {
        // The range cleared (the whole videos' figures again), or in seconds,
        // whose frames move with Adjust start and the lines drawn.
        on_range_changed(true);
    }
    refresh_highlight();
    refresh_difference();
    on_hover_left();
    update_buttons();
}

void BitratePanel::refresh_difference() {
    // The first line (in the table's order) minus the second, in a band under the graph, while the box is on and
    // exactly two lines are drawn: frame by frame on the frame graph, over time on the stepped ones.
    const bool possible = current_plots_.size() == 2;
    const bool frames = view() == BitrateView::frame;
    difference_box->setEnabled(possible);
    difference_box->setToolTip(
        !possible ? app::tr("Show exactly two videos to draw their difference.")
        : frames  ? app::tr("Plots frame-by-frame size difference (first video minus second) in a separate band below "
                            "the graph.")
                  : app::tr("Plots bitrate difference (first video minus second) in a separate band below the graph."));
    difference_.reset();
    if (possible && difference_box->isChecked()) {
        const DrawnPlot& first = current_plots_[0];
        const DrawnPlot& second = current_plots_[1];
        auto plot = std::make_shared<BitratePlot>(frames ? frame_difference_plot(*first.plot, *second.plot)
                                                         : step_difference_plot(*first.plot, *second.plot));
        for (float& value : plot->values) {
            value /= static_cast<float>(value_scale_);  // in the lines' unit
        }
        difference_ = plot;
        difference_label_ = QStringLiteral("%1 − %2").arg(first.name, second.name);
        // Flat: +- the readout's last decimal (on_hovered)
        chart->set_band(ChartBand{{std::span(plot->times), std::span(plot->values), plot, QColor(), true},
                                  difference_label_, value_scale_ > 1 ? 0.001 : 0.01});
        if (!chart->has_band()) {
            difference_.reset();  // no time in common: no band drawn, nothing to read out
        }
    } else {
        chart->set_band(std::nullopt);
    }
    // The time, then each line, then the difference
    hover_label->reserve_lines(1 + static_cast<int>(current_plots_.size()) + (difference_ ? 1 : 0));
}

void BitratePanel::write_readout(double time, const std::vector<std::optional<ReadoutPoint>>& points,
                                 std::optional<int> asked_frame) {
    // The time and frame, each line's value, then their difference.
    QStringList lines;
    QStringList frames;
    for (std::size_t i = 0; i < current_plots_.size(); ++i) {
        const DrawnPlot& drawn = current_plots_[i];
        if (!points[i]) {
            if (asked_frame) {
                lines.append(app::tr("{series}  frame {frame:>6}   not in this run",
                                     {{"series", drawn.name}, {"frame", *asked_frame}}));
            }
            continue;
        }
        const auto [index, frame] = *points[i];
        frames.append(python_format("{frame:,}", {{"frame", static_cast<long long>(frame)}}));
        QString line = python_format("{name}: {value:,.2f} {unit}",
                                     {{"name", drawn.name},
                                      {"value", static_cast<double>(drawn.plot->values[index]) / value_scale_},
                                      {"unit", value_unit_}});
        if (drawn.frame_types && index < drawn.frame_types->size()) {
            line += frame_type_suffix((*drawn.frame_types)[index]);
        }
        lines.append(line);
    }
    QString heading = app::tr("Time: {time}", {{"time", qt_text(format_hms(time, 3))}});
    if (!frames.isEmpty()) {
        heading += QStringLiteral("   ") + app::tr("Frame {frame}", {{"frame", frames_text(frames)}});
    }
    lines.prepend(heading);
    if (difference_) {
        const auto index = nearest_point(difference_->times, time);
        if (index && std::isfinite(difference_->values[*index])) {
            // In Mb/s to the kilobit: two encodes a few kb/s apart do not read "-0.00"
            lines.append(python_format(value_scale_ > 1 ? "Δ ({names}) = {value:,.3f} {unit}"
                                                        : "Δ ({names}) = {value:,.2f} {unit}",
                                       {{"names", difference_label_},
                                        {"value", static_cast<double>(difference_->values[*index])},
                                        {"unit", value_unit_}}));
        }
    }
    hover_label->set_text(lines.join('\n'));
}

void BitratePanel::on_hovered(double time) {
    // Each line's point nearest the pointer.
    chart->set_cursor_time(time);
    const bool frame_graph = view() == BitrateView::frame;
    std::vector<std::optional<ReadoutPoint>> points;
    for (const auto& [name, plot, frame_types, packets, series, start] : current_plots_) {
        const std::optional<std::size_t> index = nearest_point(plot->times, time);
        points.push_back(index ? std::optional(ReadoutPoint{*index, frame_shown(packets->times, start, frame_graph,
                                                                                *index, time)})
                               : std::nullopt);
    }
    write_readout(time, points, std::nullopt);
}

void BitratePanel::on_frame_requested(int frame) {
    // Each line at its own frame `frame` (videos differ in frame rate and
    // start), the readout's time the first's; a shorter video says it lacks
    // it.
    const bool frame_graph = view() == BitrateView::frame;
    std::vector<std::optional<ReadoutPoint>> points;
    std::optional<double> time;
    for (const auto& [name, plot, frame_types, packets, series, start] : current_plots_) {
        if (frame < 0 || frame >= packets->frame_count() || plot->times.empty()) {
            points.emplace_back();
            continue;
        }
        const auto number = static_cast<std::size_t>(frame);
        const double at = packets->times[number] - start;
        // The frame graph's points are its frames; a stepped graph's step is
        // the one the frame starts in.
        points.push_back(ReadoutPoint{frame_graph ? number : frame_on_screen(plot->times, at), number});
        if (!time) {
            time = at;
        }
    }
    if (!time) {
        hover_label->set_text(app::tr("Frame {frame}: no visible series.", {{"frame", frame}}));
        return;
    }
    chart->bring_into_view(*time);  // a zoomed graph moves to the frame
    chart->set_cursor_time(*time);
    write_readout(*time, points, frame);
}

std::optional<double> BitratePanel::time_of_frame(int frame) const {
    for (const DrawnPlot& drawn : current_plots_) {
        if (frame >= 0 && frame < drawn.data->frame_count()) {
            return drawn.data->times[static_cast<std::size_t>(frame)] - drawn.start;
        }
    }
    return std::nullopt;
}

std::optional<int> BitratePanel::frame_at_time(double seconds, bool at_or_after) const {
    // The first line the time is not past the end of answers, as the first
    // line with the frame does in time_of_frame.
    std::vector<LineTimes> lines;
    for (const DrawnPlot& drawn : current_plots_) {
        lines.push_back({{}, drawn.data->times, drawn.start});
    }
    return vml::frame_at_time(lines, seconds, at_or_after);
}

std::optional<int> BitratePanel::frame_at(double time) const {
    const bool frame_graph = view() == BitrateView::frame;
    for (const auto& [name, plot, frame_types, packets, series, start] : current_plots_) {
        if (const std::optional<std::size_t> index = nearest_point(plot->times, time)) {
            return static_cast<int>(frame_shown(packets->times, start, frame_graph, *index, time));
        }
    }
    return std::nullopt;
}

void BitratePanel::on_range_dragged(double start, double now, bool finished) {
    if (frame_controls->range_in_seconds()) {
        frame_controls->set_dragged_seconds(start, now, finished);  // the graph's seconds, as dragged
        return;
    }
    const std::optional<int> first = frame_at(start);
    const std::optional<int> last = frame_at(now);
    if (first && last) {
        frame_controls->set_dragged_range(*first, *last, finished);
    }
}

void BitratePanel::on_range_changed(bool finished) {
    // Shaded while a drag lasts; the figures, read from every video's
    // packets, once it ends.
    refresh_highlight();
    refresh_range_label();
    if (finished) {
        for (auto& [key, entry] : entries_) {
            update_range_summary(entry);
        }
        refresh_table_values();
    }
}

bool BitratePanel::range_chosen() const {
    return frame_controls->selected_frames() || frame_controls->selected_seconds();
}

void BitratePanel::update_range_summary(BitrateEntry& entry) const {
    std::optional<std::pair<long long, long long>> frames;
    if (const std::optional<std::pair<int, int>> chosen = frame_controls->selected_frames()) {
        frames = *chosen;
    } else if (const std::optional<std::pair<double, double>> seconds = frame_controls->selected_seconds();
               seconds && entry.data) {
        // Its own frames in those seconds, on the graph's time (Adjust start).
        const double start = adjust_start_checkbox->isChecked() ? entry.data->start_time() : 0;
        frames = frames_between(*entry.data, seconds->first + start, seconds->second + start);
    }
    entry.range_summary =
        frames && entry.data ? frames_summary(*entry.data, frames->first, frames->second) : std::nullopt;
}

void BitratePanel::refresh_highlight() {
    std::optional<std::pair<double, double>> seconds = frame_controls->selected_seconds();
    if (const std::optional<std::pair<int, int>> frames = frame_controls->selected_frames()) {
        // Resolve start/end timestamps from the first line containing each frame so ranges extending
        // past a shorter video still highlight up to the longer video's end.
        const DrawnPlot* longest = nullptr;  // where no line has the last frame
        const DrawnPlot* at_first = nullptr;
        const DrawnPlot* at_last = nullptr;
        for (const DrawnPlot& drawn : current_plots_) {
            const long long count = drawn.data->frame_count();
            if (count > 0 && (!longest || count > longest->data->frame_count())) {
                longest = &drawn;
            }
            if (!at_first && frames->first < count) {
                at_first = &drawn;
            }
            if (!at_last && frames->second < count) {
                at_last = &drawn;
            }
        }
        if (at_first && frames->second >= 0) {
            const DrawnPlot& ending = at_last ? *at_last : *longest;
            const std::vector<double>& times = ending.data->times;
            const auto last =
                static_cast<std::size_t>(std::min<long long>(frames->second, ending.data->frame_count() - 1));
            const auto first = static_cast<std::size_t>(std::max(0, frames->first));
            const double start = at_first->data->times[first] - at_first->start;
            double end = times[last] + ending.data->durations[last] - ending.start;
            if (end <= start && last + 1 < times.size()) {
                end = times[last + 1] - ending.start;  // frames without a duration: up to the next one
            }
            seconds = std::pair(start, end);
        }
    }
    chart->set_highlight(seconds);
}

void BitratePanel::refresh_range_label() {
    const std::optional<std::pair<int, int>> frames = frame_controls->selected_frames();
    const std::optional<std::pair<double, double>> seconds = frame_controls->selected_seconds();
    range_label->setText(frames    ? app::tr("Statistics of frames {first} to {last}.",
                                             {{"first", frames->first}, {"last", frames->second}})
                         : seconds ? app::tr("Statistics for {start} to {end} (matching each video's frames).",
                                             {{"start", FrameControls::time_text(seconds->first)},
                                              {"end", FrameControls::time_text(seconds->second)}})
                                   : QString());
}

void BitratePanel::on_hover_left() {
    chart->set_cursor_time(std::nullopt);
    hover_label->set_hint(app::tr(hover_hint));
}

QString BitratePanel::export_title() const {
    // The graph chosen (the axis gives only the unit), then the range the
    // table's figures are of.
    const QRadioButton* view = frame_radio->isChecked() ? frame_radio : gop_radio->isChecked() ? gop_radio : second_radio;
    QString title = chart_title(view->text());
    if (const std::optional<std::pair<int, int>> frames = frame_controls->selected_frames()) {
        title += app::tr(" — frames {first} to {last}", {{"first", frames->first}, {"last", frames->second}});
    } else if (const std::optional<std::pair<double, double>> seconds = frame_controls->selected_seconds()) {
        title += app::tr(" — {start} to {end}", {{"start", FrameControls::time_text(seconds->first)},
                                                 {"end", FrameControls::time_text(seconds->second)}});
    }
    return title;
}

ExportTable BitratePanel::export_table(const Entries& entries, bool selected) {
    // The lines drawn (refresh_plot's), in the table's order, with its
    // columns' figures.
    ExportTable exported{{app::tr("Series"), app::tr("Duration"), app::tr("Frames"), app::tr("Average"),
                          app::tr("Minimum"), app::tr("Maximum")},
                         {}};
    for (const auto& [key, entry] : entries) {
        if (!entry.enabled || !entry.data) {
            continue;
        }
        const std::optional<BitrateSummary> summary = shown_summary(entry, selected);
        const QString name = entry_name(entry);
        exported.second.emplace_back(
            entry.reference ? app::tr("{name} (the reference)", {{"name", name}}) : name,
            entry.look,
            std::vector<QString>{qt_text(format_hms(entry.data->duration(), 2)),
                                 python_format("{count:,}", {{"count", entry.data->frame_count()}}),
                                 summary ? rate_text(summary->average_kbps) : QString(),
                                 summary ? rate_text(summary->minimum_kbps) : QString(),
                                 summary ? rate_text(summary->maximum_kbps) : QString()});
    }
    return exported;
}

std::function<QPixmap(const QString& title)> BitratePanel::graph_picture() const {
    // As Metric Graphs' image: the bare chart's lines say nothing once the
    // file leaves the app. The frame types' dots are keyed after the title,
    // as beside their box: the table keys only the lines.
    std::vector<ExportKey> keys;
    if (frame_radio->isChecked() && frame_types_box->isChecked()) {
        const std::span<const QColor> colors = frame_type_colors();
        keys = {{QStringLiteral("I"), colors[frame_type_i]},
                {QStringLiteral("P"), colors[frame_type_p]},
                {QStringLiteral("B"), colors[frame_type_b]}};
    }
    const theme::ChartColours colours = exports_.export_colours();
    return [graph = chart->render(colours), table = export_table(entries_, range_chosen()),
            font = font(), colours, keys](const QString& title) {
        return export_image(graph, title, table, font, colours, keys);
    };
}

QPixmap BitratePanel::render_export_image() { return graph_picture()(export_title()); }

std::optional<BitrateState> BitratePanel::state_of(const std::filesystem::path& path) const {
    const BitrateEntry* entry = listed(path_key(path));
    return entry == nullptr ? std::nullopt : std::optional(entry->data ? BitrateState::complete : entry->state);
}

std::shared_ptr<const BitrateData> BitratePanel::data_of(const std::filesystem::path& path) const {
    const BitrateEntry* entry = listed(path_key(path));
    return entry == nullptr ? nullptr : entry->data;
}

bool BitratePanel::wants_reading(const std::filesystem::path& path) const {
    const BitrateEntry* entry = listed(path_key(path));
    if (entry != nullptr && entry->data) {
        return file_identity(path) != entry->read_as;
    }
    return entry == nullptr || entry->state == BitrateState::ready || entry->state == BitrateState::stopped;
}

BitratePanel::DrawFiles BitratePanel::files_to_draw(
    const std::vector<std::filesystem::path>& paths,
    std::map<std::filesystem::path, std::optional<SavedBitrate>> saved) const {
    DrawFiles files;
    bool first = true;
    for (const std::filesystem::path& path : paths) {
        const QString key = path_key(path);
        const bool reference = std::exchange(first, false);
        if (files.contains(key)) {
            continue;
        }
        BitrateEntry entry;
        if (const auto as_saved = saved.find(path); as_saved != saved.end()) {
            if (!as_saved->second) {
                continue;
            }
            SavedBitrate& bitrate = *as_saved->second;
            // Named by its file's path, not the export's key for it; but
            // coloured by the key: an older comparison of the file now at
            // that path, drawn beside it, is a line of its own.
            entry.path = bitrate.info.path.empty() ? path : bitrate.info.path;
            entry.look = colors_->look_for(path);
            entry.look_path = path;
            entry.info = std::move(bitrate.info);
            entry.data = std::make_shared<const BitrateData>(std::move(bitrate.data));
            entry.frame_types = std::make_shared<const std::vector<std::uint8_t>>(
                std::move(bitrate.frame_types).value_or(std::vector<std::uint8_t>()));
        } else {
            const BitrateEntry* read = listed(key);
            if (read == nullptr || !read->data) {
                continue;
            }
            entry.path = read->path;
            entry.look = read->look;
            entry.look_path = read->look_path;
            entry.info = read->info;
            entry.data = read->data;
            entry.frame_types = read->frame_types;
            entry.read_as = read->read_as;
        }
        entry.reference = reference;
        entry.state = BitrateState::complete;
        files.insert(key, std::move(entry));
    }
    return files;
}

BitratePanel::Entries BitratePanel::ordered_files(const DrawFiles& files, const std::vector<std::filesystem::path>& paths) {
    Entries entries;
    std::set<QString> seen;
    std::map<QString, int> uses;
    for (const auto& path : paths) {
        const QString key = path_key(path);
        const auto found = files.constFind(key);
        if (found == files.cend() || !seen.insert(key).second) continue;
        auto& entry = entries.emplace_back(key, *found).second;
        entry.series = static_cast<int>(entries.size() - 1);
        // Different saved versions of the same filename get distinct labels.
        const QString name = name_of(entry.path);
        if (const int use = ++uses[name]; use > 1) {
            entry.label = name + QStringLiteral(" (%1)").arg(use);
        }
    }
    return entries;
}

QPixmap BitratePanel::render_files(const DrawFiles& files, const std::vector<std::filesystem::path>& paths,
                                   const theme::ChartColours& colours, QSize size, double line_width) {
    Entries entries = ordered_files(files, paths);
    ChartWidget graph(app::tr("Video bitrate (kb/s)"));
    graph.resize(size);
    graph.set_value_margin(0.05);
    graph.set_line_width(line_width);
    draw_lines(graph, entries, BitrateView::second, true, false);
    return export_image(graph.render(colours), chart_title(app::tr("Second based")), export_table(entries, false),
                        graph.font(), colours);
}

QString BitratePanel::png_name() const {
    // Named as Metric Graphs' export: after the one test video shown, or
    // else after the reference (the first file shown when none is one).
    const BitrateEntry* first = nullptr;
    const BitrateEntry* reference = nullptr;
    const BitrateEntry* test = nullptr;
    int tests = 0;
    for (const auto& [key, entry] : entries_) {
        if (!entry.enabled || !entry.data) {
            continue;
        }
        first = first ? first : &entry;
        if (entry.reference) {
            reference = reference ? reference : &entry;
        } else {
            test = test ? test : &entry;
            ++tests;
        }
    }
    const BitrateEntry* named = tests == 1 ? test : reference ? reference : first;
    return named ? suggested_file_name(text_of(named->path.stem()) + "_bitrate", ".png")
                 : QStringLiteral("bitrate_plot.png");
}

void BitratePanel::on_export_png() {
    if (!chart->has_data()) {
        return;  // its items are offered only with a graph drawn
    }
    exports_.save_graph_as(dialogs, app::tr("Export bitrate plot"), png_name(), export_title(), graph_picture());
}

std::vector<QuickFile> BitratePanel::data_files_of(const std::vector<std::string>& formats) const {
    // Each file drawn, named after its file as the command line names them:
    // <name>_bitrate.json; <name>_bitrate_frames.csv, _seconds and _gops.
    std::vector<QuickFile> files;
    const bool adjust_start = adjust_start_checkbox->isChecked();
    for (const auto& [key, entry] : entries_) {
        if (!entry.enabled || !entry.data) {
            continue;
        }
        const QString stem = text_of(entry.path.stem()) + QStringLiteral("_bitrate");
        const std::shared_ptr<const BitrateData> figures = entry.data;
        const std::optional<VideoInfo> info = entry.info;
        for (const std::string& format : formats) {
            if (format == "json") {
                files.push_back({suggested_file_name(stem, ".json"), [figures, info, adjust_start,
                                                                      path = entry.path](const QString& out) {
                                     nlohmann::ordered_json document{{"path", platform::path_text(path)}};
                                     if (info) {
                                         document["codec"] = info->codec_name;
                                         document["width"] = info->width;
                                         document["height"] = info->height;
                                         document["fps"] = info->fps;
                                     }
                                     document["adjust_start"] = adjust_start;
                                     document.update(figures_json(*figures, adjust_start));
                                     return write_export_file(out, python_json_dumps(document) + "\n");
                                 }});
                continue;
            }
            const std::pair<const char*, std::string (*)(const BitrateData&, bool)> tables[] = {
                {"_frames", &frames_csv}, {"_seconds", &seconds_csv}, {"_gops", &gops_csv}};
            for (const auto& [suffix, write_table] : tables) {
                files.push_back({suggested_file_name(stem + QString::fromUtf8(suffix), ".csv"),
                                 [figures, adjust_start, write_table](const QString& out) {
                                     return write_export_file(out, write_table(*figures, adjust_start));
                                 }});
            }
        }
    }
    return files;
}

void BitratePanel::on_export_data(const std::string& format) {
    // The files drawn at the click, whatever is read while the folder is chosen.
    std::vector<QuickFile> files = data_files_of({format});
    const QuickSaves saves = exports_.quick_saves();
    const QString folder = dialogs.choose_folder(app::tr("Export bitrate data to"), saves.export_folder());
    if (!folder.isEmpty()) {
        saves.save(folder, std::move(files), exports_.reporter());
    }
}

void BitratePanel::fill_graph_menu(QMenu& menu) {
    if (!chart->has_data()) {
        return;
    }
    connect(menu.addAction(app::tr("Graph as PNG...")), &QAction::triggered, this, [this] { on_export_png(); });
    connect(menu.addAction(app::tr("Bitrate data as JSON...")), &QAction::triggered, this,
            [this] { on_export_data("json"); });
    connect(menu.addAction(app::tr("Bitrate data as CSV...")), &QAction::triggered, this,
            [this] { on_export_data("csv"); });
}

}  // namespace vml::app
