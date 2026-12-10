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
#include <QStyle>
#include <QTableWidget>
#include <QTableWidgetItem>
#include <QTimer>
#include <QUrl>
#include <QVBoxLayout>

#include <algorithm>
#include <array>
#include <cmath>
#include <exception>
#include <span>

#include "chart.h"
#include "export_image.h"
#include "formatting.h"
#include "frame_controls.h"
#include "frame_types.h"
#include "i18n.h"
#include "layout_widgets.h"
#include "resolved_paths.h"
#include "series_colors.h"
#include "theme.h"
#include "vml/analysis_request.h"
#include "vml/app_log.h"
#include "vml/ffprobe.h"
#include "vml/file_fingerprint.h"
#include "vml/geometry.h"
#include "vml/platform/system.h"
#include "vml/python_json.h"
#include "vml/time_format.h"
#include "window_helpers.h"

namespace vml::app {

namespace {

const app_log::Logger logger("vml.bitrate");

// A file's name as the table, the graphs and their legends show it.
QString entry_name(const BitrateEntry& entry) {
    return entry.label.isEmpty() ? name_of(entry.path) : entry.label;
}

enum Column { col_use, col_file, col_media, col_duration, col_frames, col_average, col_minimum, col_maximum, col_status };

const char* const hover_hint =
    N_("Hover over the plot to inspect values. Scroll to zoom, drag to pan, Shift+drag to select frames, "
       "and double-click to reset.");
const char* const calculate_tooltip = N_("Calculate bitrate for videos with the Use checkbox checked.");

// The dots' colours, by FrameType (ChartSeries::mark_colors).
std::span<const QColor> frame_type_colors() {
    static const std::array<QColor, 4> colors{QColor(), QColor(0xE0, 0xA0, 0x00), QColor(0x3B, 0x82, 0xF6),
                                              QColor(0x22, 0xA3, 0x5A)};
    return colors;
}

// I, P and B in their dots' colours. Letters that are not translated.
QString frame_types_legend_text() {
    const std::span<const QColor> colors = frame_type_colors();
    return QStringLiteral("<b style='color:%1'>I</b> <b style='color:%2'>P</b> <b style='color:%3'>B</b>")
        .arg(colors[frame_type_i].name(), colors[frame_type_p].name(), colors[frame_type_b].name());
}

// A frame's type, as the readout adds it to the frame's line.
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

// A file's key in the list: its full path, in one case.
QString path_key(const std::filesystem::path& path) {
    // Resolved once per path (resolved_paths.h): asked on the window's
    // thread for every row a bitrate or a colour reaches.
    return qt_text(platform::path_text(resolved_path(path))).toCaseFolded();
}

// A bitrate as shown: in kb/s, or Mb/s from 1000 kb/s.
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

// A file's square: its line's colour, and its dashes if it has any.
QPixmap swatch_of(const BitrateEntry& entry, qreal ratio) {
    return look_swatch({.color = entry.color, .dash = entry.dash}, 12, ratio);
}

void forget_what_was_read(BitrateEntry& entry) {
    entry.data.reset();
    entry.frame_types.reset();
    entry.plots.clear();
    entry.range_summary.reset();
}

// The point of a line nearest `time`, the earlier one when they tie; none
// for a line without points.
std::optional<std::size_t> nearest_point(const std::vector<double>& times, double time) {
    if (times.empty()) {
        return std::nullopt;
    }
    auto index = static_cast<std::size_t>(std::lower_bound(times.begin(), times.end(), time) - times.begin());
    index = std::min(times.size() - 1, index);
    if (index > 0 && std::abs(times[index - 1] - time) <= std::abs(times[index] - time)) {
        --index;
    }
    return index;
}

// The frame on screen at `time`: the last to start by then, the first before
// the video begins. `times` has at least one.
std::size_t frame_on_screen(const std::vector<double>& times, double time) {
    const auto after = std::upper_bound(times.begin(), times.end(), time);
    return after == times.begin() ? 0 : static_cast<std::size_t>(after - times.begin()) - 1;
}

// The frame a drawn line's point `index` shows at `time`: the frame graph's
// points are its frames; on a stepped graph, the frame on screen then.
std::size_t frame_shown(const std::vector<double>& packet_times, double start, bool frame_graph, std::size_t index,
                        double time) {
    return frame_graph ? index : frame_on_screen(packet_times, time + start);
}

// The readout's frame: one number while the lines agree, else each line's in
// their order, as videos differ in frame rate and start. `frames` has at least one.
QString frames_text(const QStringList& frames) {
    return frames.count(frames.front()) == frames.size() ? frames.front() : frames.join(QStringLiteral(", "));
}

}  // namespace

// -------------------------------------------------------------------- the scan

void BitratePanel::scan(const std::string& ffprobe, const std::vector<BitrateJob>& jobs,
                        const std::filesystem::path& store, BitratePanel* panel, const BackgroundTasks::Post& post,
                        const CancelToken& cancel) {
    const auto tell_analyzed = [&post, panel](BitrateAnalyzed analyzed) {
        post([panel, analyzed = std::move(analyzed)] { panel->on_analyzed(analyzed); });
    };
    for (const auto& [path, known] : jobs) {
        if (cancel.cancelled()) {
            return;
        }
        const QString name = qt_text(platform::path_text(path));
        post([panel, name] { panel->on_file_started(name); });
        try {
            // Taken first: a file written to during the read counts as changed.
            std::string read_as = file_identity(path);
            // Read before (bitrate_store.h), its frame types too: not read
            // again. A raw stream's times are counted from the rate it is
            // given, which can change: it is always read.
            const bool raw = known && known->is_raw_stream();
            const std::string content = store.empty() || raw ? std::string() : sampled_file_hash(path).value_or("");
            std::optional<SavedBitrate> saved = load_saved_bitrate(store, content, path, {read_as});
            if (saved && saved->info.is_raw_stream()) {
                saved.reset();
            }
            // Said in the log, by the file's name: whether the file was read.
            const std::string file_name = platform::path_text(path.filename());
            if (saved && saved->frame_types) {
                logger.info("Bitrate of " + file_name + ": as saved, not read again");
                VideoInfo info = known ? *known : saved->info;
                info.path = path;
                tell_analyzed({name, std::move(info), std::make_shared<const BitrateData>(std::move(saved->data)),
                               std::make_shared<const std::vector<std::uint8_t>>(std::move(*saved->frame_types)),
                               std::move(read_as)});
                continue;
            }
            // Saved without its frame types (their reading did not get to the
            // file's end, or vml-cli saved it): its packets are taken, and
            // only the types read.
            VideoInfo info = known ? *known : saved ? saved->info : probe_video(path, ffprobe, cancel);
            info.path = path;
            if (!known && !saved && info.is_raw_stream()) {
                info = raw_stream_as_found(std::move(info), ffprobe, cancel);
            }
            if (cancel.cancelled()) {
                return;
            }
            // Its seconds and rates cannot be worked out until someone says its rate.
            if (info.frame_rate_unknown()) {
                post([panel, wanted = BitrateAnalyzed{name, info, nullptr, nullptr, {}}] {
                    panel->on_frame_rate_wanted(wanted);
                });
                continue;
            }
            FrameTypeReader type_reader(info, cancel);
            // Here, off the window's thread: the summary walks every packet.
            auto data = saved ? std::make_shared<const BitrateData>(std::move(saved->data))
                              : std::make_shared<const BitrateData>(analyze_video_bitrate(
                                    ffprobe, info, cancel, [&post, panel, &name](long long done, long long total) {
                                        post([panel, name, done, total] { panel->on_progress(name, done, total); });
                                    }));
            std::optional<std::vector<std::uint8_t>> types = type_reader.types_of(*data);
            // Saved as read: the types only where read to the file's end (a
            // read cut short would leave them out for good), and nothing of a
            // file replaced while it was read, whose hash is the old file's.
            const bool unchanged = !cancel.cancelled() && file_identity(path) == read_as;
            if (!content.empty() && !info.is_raw_stream() && unchanged && (!saved || types)) {
                try {
                    save_bitrate(store, content, {info, *data, types});
                } catch (const std::exception&) {
                    // Not saved: read again next time.
                }
            }
            if (!cancel.cancelled()) {
                logger.info("Bitrate of " + file_name +
                            (saved ? ": its packets as saved, its frame types read" : ": read"));
                tell_analyzed({name, info, std::move(data),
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
    auto* title = new QLabel(app::tr("Files"));  // the card's title
    theme::set_role(title, "title");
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
    table->setEditTriggers(QAbstractItemView::NoEditTriggers);
    table->verticalHeader()->setVisible(false);
    QHeaderView* header = table->horizontalHeader();
    header->setHighlightSections(false);  // a selected row would turn every heading bold
    header->setSectionResizeMode(col_file, QHeaderView::Stretch);
    for (int column = 0; column < table->columnCount(); ++column) {
        if (column != col_file) {
            header->setSectionResizeMode(column, QHeaderView::ResizeToContents);
        }
    }
    table->setMaximumHeight(230);
    connect(table, &QTableWidget::itemChanged, this, [this](QTableWidgetItem* item) { on_table_item_changed(item); });
    root->addWidget(table);
}

// The plot's view, its start and Reset zoom.
void BitratePanel::add_plot_controls(QBoxLayout* root) {
    // The graph's choices go on to another line where the window is too
    // narrow for them on one (a longer language, a larger text size): on
    // one, they made the tab wider than the window at its least width,
    // cutting off its right side. Reset zoom and Save graph stay at the
    // right end, and Save graph gives up its words before anything wraps,
    // as it did on one line.
    auto* row = new WrapRow;
    FlowLayout* choices = row->flow();
    choices->setContentsMargins(0, 0, 0, 0);  // a row of the card's, as the box layout it was
    auto* view_choice = new QHBoxLayout;
    view_choice->addWidget(new QLabel(app::tr("Plot view:")));
    auto* views = new QButtonGroup(this);
    frame_radio = new QRadioButton(app::tr("Frame based"));
    second_radio = new QRadioButton(app::tr("Second based"));
    gop_radio = new QRadioButton(app::tr("GOP based"));
    second_radio->setChecked(true);
    int id = 0;
    for (QRadioButton* button : {frame_radio, second_radio, gop_radio}) {
        views->addButton(button, id++);
        view_choice->addWidget(button);
    }
    choices->addLayout(view_choice);
    // Another graph, or times shifted: all of it shown again. Chosen however
    // it is chosen (toggled): a click, the arrows, or a screen reader's
    // toggle action (VoiceOver's AXPress, Narrator's Toggle), which emits no
    // clicked. A click on the view already shown changes nothing, and shows
    // all of it again too: told apart by whether it was ticked as it was
    // pressed (every click, the arrows' too, is pressed first).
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
    connect(frame_types_box, &QCheckBox::toggled, this, [this](bool /*on*/) {
        show_frame_types_box();
        refresh_plot();
    });
    connect(frame_radio, &QRadioButton::toggled, this, [this](bool /*on*/) { show_frame_types_box(); });
    auto* frame_types = new QHBoxLayout;
    frame_types->addWidget(frame_types_box);
    frame_types->addWidget(frame_types_legend);
    choices->addLayout(frame_types);
    // The groups as far apart as they were on one line: 18 pixels between
    // the row's spacing on either side (the spacing it took from `root`). A
    // group's own controls that spacing apart (a box layout in another
    // would take the outer one's).
    const int spacing = root->spacing() >= 0 ? root->spacing()
                                             : style()->pixelMetric(QStyle::PM_LayoutHorizontalSpacing, nullptr, this);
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
    graph_save->save = [this] { save_graph(); };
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

    // The readout, rewritten at each move of the pointer (ReadoutLabel),
    // with room for every line's value (refresh_plot): sized to the hint,
    // the graph would shrink as the pointer came over it and grow back as
    // it left, drawn afresh each time.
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
    // A right-click on the graph: the save button's Save as... items.
    chart->setContextMenuPolicy(Qt::CustomContextMenu);
    connect(chart, &QWidget::customContextMenuRequested, this, [this](const QPoint& at) {
        if (chart->has_data()) {
            QMenu menu;
            fill_graph_menu(menu);
            menu.exec(chart->mapToGlobal(at));
        }
    });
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
    status_label = new QLabel(empty_status());
    progress = new QProgressBar;
    progress->setRange(0, 100);
    progress->setValue(0);
    progress->setMaximumWidth(220);
    // Shown only while files are read: left at 100% it would look as if
    // something were still going on. Its room is kept, so that the plot
    // does not move when it comes and goes.
    QSizePolicy keep_room = progress->sizePolicy();
    keep_room.setRetainSizeWhenHidden(true);
    progress->setSizePolicy(keep_room);
    progress->setVisible(false);
    status_row->addWidget(status_label, 1);
    status_row->addWidget(progress);
    root->addLayout(status_row);
}

BitratePanel::~BitratePanel() = default;  // tasks_ goes first: a scan's calls are dropped, and it is cancelled

// ------------------------------------------------------------- for the window

void BitratePanel::add_files(const std::vector<std::filesystem::path>& paths,
                             const std::map<std::filesystem::path, VideoInfo>& infos, bool analyze) {
    // Only what changes is drawn again, the rows and the lines: every
    // saved-scores lookup hands each row's files over again (the window's
    // on_saved_found), files the tab mostly lists already, and the lines of
    // many long films take tens of milliseconds to draw again.
    std::vector<QString> added;
    std::vector<int> changed_rows;
    bool lines_changed = false;
    for (const std::filesystem::path& path : paths) {
        const QString key = path_key(path);
        const auto info = infos.find(path);
        const auto found = std::find_if(entries_.begin(), entries_.end(),
                                        [&key](const auto& item) { return item.first == key; });
        if (found != entries_.end()) {
            BitrateEntry& entry = found->second;
            if (info != infos.end()) {
                if (!entry.info || media_info_string(*entry.info) != media_info_string(info->second)) {
                    changed_rows.push_back(static_cast<int>(found - entries_.begin()));
                }
                entry.info = info->second;
            }
            entry.by_hand = entry.by_hand || !analyze;  // a run's file added here too stays as added here
            // Encoded again under the same name: what was read is of another video.
            if (analyze && entry.data && file_identity(path) != entry.read_as) {
                forget_what_was_read(entry);
                changed_rows.push_back(static_cast<int>(found - entries_.begin()));
                lines_changed = true;
            }
            if (analyze && !entry.data) {
                added.push_back(key);
            }
            continue;
        }
        BitrateEntry entry;
        if (const auto aside = set_aside_.find(key); aside != set_aside_.end()) {
            // Back in the list: what was read of it stands while the file is
            // the one read (its colour and line too).
            entry = std::move(aside->second);
            set_aside_.erase(aside);
            // Its look may have changed while it was aside (its slot taken, the palette).
            const VideoLook look = colors_->look_for(entry.look_path.empty() ? entry.path : entry.look_path);
            entry.color = look.color;
            entry.dash = look.dash;
            entry.reference = false;  // add_and_analyze says again
            if (file_identity(path) != entry.read_as) {
                forget_what_was_read(entry);
                entry.state = BitrateState::ready;
            }
        } else {
            entry.path = path;
            const VideoLook look = colors_->look_for(path);
            entry.color = look.color;
            entry.dash = look.dash;
            entry.look_path = path;
            entry.series = next_series_++;
        }
        entry.by_hand = !analyze;
        if (info != infos.end()) {
            entry.info = info->second;
        }
        const bool read = entry.data != nullptr;
        entries_.emplace_back(key, std::move(entry));
        changed_rows.push_back(static_cast<int>(entries_.size()) - 1);
        if (read) {
            update_range_summary(entries_.back().second);  // of the range chosen now
            lines_changed = true;  // its line back
        } else {
            added.push_back(key);  // no line until it is read (on_analyzed)
        }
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

void BitratePanel::add_and_analyze(const std::vector<VideoInfo>& infos) {
    // Each path once, in the order first given, with its latest details.
    std::vector<std::filesystem::path> paths;
    std::map<std::filesystem::path, VideoInfo> by_path;
    for (const VideoInfo& info : infos) {
        if (!by_path.contains(info.path)) {
            paths.push_back(info.path);
        }
        by_path.insert_or_assign(info.path, info);
    }
    add_files(paths, by_path, true);
    if (!infos.empty()) {
        if (BitrateEntry* reference = entry_of_key(path_key(infos.front().path))) {
            reference->reference = true;
        }
    }
}

void BitratePanel::follow_videos(const std::vector<std::filesystem::path>& listed, bool everything) {
    std::set<QString> kept;
    for (const std::filesystem::path& path : listed) {
        kept.insert(path_key(path));
    }
    const auto leaves = [&](const std::pair<QString, BitrateEntry>& item) {
        return everything || (!item.second.by_hand && !kept.contains(item.first));
    };
    if (everything) {
        set_aside_.clear();  // the tab as it opens: nothing of the session's files kept in memory
    }
    if (std::none_of(entries_.begin(), entries_.end(), leaves)) {
        return;
    }
    for (auto item = entries_.begin(); item != entries_.end();) {
        if (!leaves(*item)) {
            ++item;
            continue;
        }
        std::erase(pending_, item->first);
        if (item->second.data && !everything) {
            BitrateEntry& entry = item->second;
            entry.state = BitrateState::complete;
            set_aside_.insert_or_assign(item->first, std::move(entry));
        }
        item = entries_.erase(item);
    }
    if (entries_.empty()) {
        frame_controls->forget_range();  // a range of frames of no video
        refresh_range_label();
        status_label->setText(empty_status());  // not what was said of files no longer listed (KI-35)
    }
    rebuild_table();
    refresh_plot();
    update_buttons();
}

void BitratePanel::cancel() {
    for (const QString& key : pending_) {
        const auto found = std::find_if(entries_.begin(), entries_.end(),
                                        [&key](const auto& item) { return item.first == key; });
        if (found != entries_.end()) {
            found->second.state = BitrateState::stopped;
        }
    }
    pending_.clear();
    if (scan_) {
        stopping_ = true;
        status_label->setText(app::tr("Stopping bitrate analysis\xE2\x80\xA6"));
        scan_->cancel();
    }
    refresh_table_values();
    update_buttons();
}

// ------------------------------------------------------------------ the files

void BitratePanel::dragEnterEvent(QDragEnterEvent* event) {
    const QMimeData* mime = event->mimeData();
    if (mime->hasUrls() &&
        std::any_of(mime->urls().begin(), mime->urls().end(), [](const QUrl& url) { return url.isLocalFile(); })) {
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
    std::set<int> rows;
    for (const QModelIndex& index : table->selectionModel()->selectedIndexes()) {
        rows.insert(index.row());
    }
    for (auto row = rows.rbegin(); row != rows.rend(); ++row) {
        if (*row >= 0 && *row < static_cast<int>(entries_.size())) {
            const QString key = entries_[static_cast<std::size_t>(*row)].first;
            entries_.erase(entries_.begin() + *row);
            std::erase(pending_, key);
        }
    }
    if (entries_.empty()) {
        frame_controls->forget_range();  // a range of frames of no video
        refresh_range_label();
        status_label->setText(empty_status());  // not what was said of files no longer listed (KI-35)
    }
    rebuild_table();
    refresh_plot();
}

void BitratePanel::on_calculate_or_stop() {
    if (scan_) {
        cancel();
    } else {
        on_analyze_checked();
    }
}

void BitratePanel::on_analyze_checked() {
    // The ticked files, asking first whether to read again those read.
    if (scan_) {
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
            return std::any_of(entries_.begin(), entries_.end(),
                               [&key](const auto& item) { return item.first == key && item.second.data; });
        });
    }
    if (!keys.empty()) {
        queue_keys(keys);
    }
}

void BitratePanel::queue_keys(const std::vector<QString>& keys) {
    // Queues files, and starts reading if nothing is being read.
    if (stopping_) {
        return;
    }
    std::vector<int> queued_rows;
    for (const QString& key : keys) {
        const auto found = std::find_if(entries_.begin(), entries_.end(),
                                        [&key](const auto& item) { return item.first == key; });
        if (found != entries_.end() && !active_keys_.contains(key)) {
            found->second.state = BitrateState::queued;
            queued_rows.push_back(static_cast<int>(found - entries_.begin()));
            if (std::find(pending_.begin(), pending_.end(), key) == pending_.end()) {
                pending_.push_back(key);
            }
        }
    }
    refresh_table_rows(queued_rows);  // their status
    start_pending();
}

void BitratePanel::start_pending() {
    // One scan at a time, of every file queued so far.
    if (scan_) {
        return;
    }
    std::vector<BitrateJob> jobs;
    for (const QString& key : pending_) {
        const auto found = std::find_if(entries_.begin(), entries_.end(),
                                        [&key](const auto& item) { return item.first == key; });
        if (found != entries_.end()) {
            jobs.emplace_back(found->second.path, found->second.info);
        }
    }
    pending_.clear();
    if (jobs.empty()) {
        update_buttons();
        return;
    }
    active_keys_.clear();
    for (const auto& [path, info] : jobs) {
        active_keys_.insert(path_key(path));
    }
    // `this` is only handed to the calls posted, which run on the window's
    // thread while the panel is there (tasks_).
    scan_ = tasks_.run(
        pool_, TaskPool::When::later,
        [this, ffprobe = host_.ffprobe(), jobs = std::move(jobs), store = host_.store_folder()](
            const BackgroundTasks::Post& post, const CancelToken& cancel) {
            scan(ffprobe, jobs, store, this, post, cancel);
        },
        [this] { on_scan_finished(); });
    update_buttons();
    progress->setValue(0);
    progress->setVisible(true);
}

BitrateEntry* BitratePanel::entry_for(const QString& path_text) {
    return entry_of_key(path_key(platform::path_from_text(path_text.toStdString())));
}

BitrateEntry* BitratePanel::entry_of_key(const QString& key) {
    const auto found =
        std::find_if(entries_.begin(), entries_.end(), [&key](const auto& item) { return item.first == key; });
    return found == entries_.end() ? nullptr : &found->second;
}

int BitratePanel::row_for_key(const QString& key) const {
    for (std::size_t row = 0; row < entries_.size(); ++row) {
        if (entries_[row].first == key) {
            return static_cast<int>(row);
        }
    }
    return -1;
}

void BitratePanel::on_file_started(const QString& path) {
    if (stopping_) {
        return;
    }
    if (BitrateEntry* entry = entry_for(path)) {
        entry->state = BitrateState::reading;
        status_label->setText(
            app::tr("Analyzing {name}\xE2\x80\xA6", {{"name", name_of(platform::path_from_text(path.toStdString()))}}));
        progress->setValue(0);
        refresh_table_values();
    }
}

void BitratePanel::on_progress(const QString& path, long long done, long long total) {
    if (stopping_) {
        return;
    }
    progress->setValue(static_cast<int>(
        std::min(99.0, std::nearbyint(static_cast<double>(done) / static_cast<double>(std::max(1LL, total)) * 100))));
    if (BitrateEntry* entry = entry_for(path)) {
        entry->state = BitrateState::packets_read;
        entry->packets_read = done;
        // That cell alone: every row again for each 500 packets would cost
        // the window's thread for nothing.
        const int row = row_for_key(path_key(entry->path));
        if (row >= 0 && table->item(row, col_status) != nullptr) {
            table->item(row, col_status)->setText(status_text(*entry));
        }
    }
}

void BitratePanel::on_analyzed(const BitrateAnalyzed& analyzed) {
    BitrateEntry* entry = entry_for(analyzed.path);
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
    refresh_table_values();
    refresh_plot();
}

void BitratePanel::on_failed(const QString& path, const QString& error) {
    BitrateEntry* entry = entry_for(path);
    if (entry == nullptr) {
        return;
    }
    entry->state = BitrateState::failed;
    entry->error = error;
    forget_what_was_read(*entry);  // read again and failed: the file is no longer what it was
    refresh_table_values();
    refresh_plot();
    status_label->setText(app::tr("Could not analyze {name}: {error}",
                                  {{"name", name_of(entry->path)}, {"error", error}}));
}

void BitratePanel::on_frame_rate_wanted(const BitrateAnalyzed& wanted) {
    if (BitrateEntry* entry = entry_for(wanted.path)) {
        entry->info = wanted.info;
        entry->state = BitrateState::queued;
        refresh_table_values();
        frame_rates_wanted_.push_back(path_key(entry->path));
    }
}

void BitratePanel::ask_frame_rates() {
    // Once the scan has ended: a dialog's own event loop must not wait inside it.
    // The answered files are read in the next one. Everything is found again
    // after each answer, by its key: the list may have changed meanwhile.
    const std::vector<QString> keys = std::exchange(frame_rates_wanted_, {});
    std::vector<QString> answered;
    std::optional<double> for_the_others;
    for (std::size_t index = 0; index < keys.size(); ++index) {
        std::optional<double> fps = for_the_others;
        if (const BitrateEntry* asked = entry_of_key(keys[index]); !fps && asked != nullptr) {
            const std::optional<FrameRateAnswer> answer =
                dialogs.ask_frame_rate(name_of(asked->path), 0, static_cast<int>(keys.size() - index - 1));
            if (answer) {
                fps = answer->fps;
                for_the_others = answer->for_the_others ? fps : std::nullopt;
            }
        }
        BitrateEntry* entry = entry_of_key(keys[index]);
        if (entry == nullptr || !entry->info) {
            continue;  // removed while it was asked about
        }
        if (fps) {
            entry->info->set_frame_rate(*fps);
            answered.push_back(keys[index]);
        } else {
            on_failed(qt_text(platform::path_text(entry->path)),
                      tr_message(QString::fromStdString(frame_rate_unknown_problem(*entry->info))));
        }
    }
    if (!answered.empty()) {
        queue_keys(answered);
    }
}

void BitratePanel::on_scan_finished() {
    // Cleans up after a scan, and starts the next if files were queued.
    const bool stopped = stopping_;
    if (stopped) {
        for (auto& [key, entry] : entries_) {
            if (active_keys_.contains(key) && entry.state != BitrateState::complete &&
                entry.state != BitrateState::failed) {
                entry.state = BitrateState::stopped;
            }
        }
        refresh_table_values();
    }
    // on_failed's reason stays on show: "complete" would be said over it.
    const bool any_failed = std::any_of(entries_.begin(), entries_.end(), [this](const auto& item) {
        return active_keys_.contains(item.first) && item.second.state == BitrateState::failed;
    });
    stopping_ = false;
    scan_.reset();
    active_keys_.clear();
    if (stopped) {
        frame_rates_wanted_.clear();
    } else if (!frame_rates_wanted_.empty()) {
        QTimer::singleShot(0, this, [this] { ask_frame_rates(); });
    }
    if (!pending_.empty()) {
        start_pending();
    } else {
        if (entries_.empty()) {
            status_label->setText(empty_status());  // emptied while it read
        } else if (stopped || !any_failed) {
            status_label->setText(stopped ? app::tr("Bitrate analysis stopped. Completed bitrate data is kept.")
                                          : app::tr("Bitrate analysis complete. Values contain the first video "
                                                    "stream only."));
        }
        progress->setVisible(false);
        update_buttons();
    }
}

// ------------------------------------------------------------------ the table

void BitratePanel::rebuild_table() {
    populating_ = true;
    table->setRowCount(static_cast<int>(entries_.size()));
    for (std::size_t row = 0; row < entries_.size(); ++row) {
        set_table_row(static_cast<int>(row), entries_[row].second);
    }
    populating_ = false;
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
    if (const std::optional<BitrateSummary> summary = shown_summary(entry)) {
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

std::optional<BitrateSummary> BitratePanel::shown_summary(const BitrateEntry& entry) const {
    // The frame range's figures while one is chosen (none for a video with
    // none of its frames), else the whole video's.
    return !entry.data                          ? std::nullopt
           : range_chosen()                    ? entry.range_summary
                                                : std::optional<BitrateSummary>(entry.data->summary);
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
        const BitrateEntry& entry = entries_[static_cast<std::size_t>(row)].second;
        colors_->choose(entry.look_path.empty() ? entry.path : entry.look_path, this);
    }
}

void BitratePanel::on_video_looks_changed() {
    // The squares and lines whose look changed repainted; packets, graphs
    // and zoom kept. Each asked by the path it was first given its look by.
    populating_ = true;
    for (std::size_t row = 0; row < entries_.size(); ++row) {
        BitrateEntry& entry = entries_[row].second;
        const VideoLook look = colors_->look_for(entry.look_path.empty() ? entry.path : entry.look_path);
        if (look.color == entry.color && look.dash == entry.dash) {
            continue;
        }
        entry.color = look.color;
        entry.dash = look.dash;
        cell(static_cast<int>(row), col_use)->setData(Qt::DecorationRole, swatch_of(entry, devicePixelRatioF()));
        chart->set_series_look(entry.series, look);
    }
    populating_ = false;
}

void BitratePanel::update_buttons() {
    const bool running = scan_.has_value();
    analyze_button->setText(stopping_ ? app::tr("Stopping\xE2\x80\xA6")
                            : running ? app::tr("Stop")
                                      : app::tr("Calculate bitrate"));
    analyze_button->setToolTip(running ? app::tr("Stop bitrate analysis and keep completed bitrate data.")
                                       : app::tr(calculate_tooltip));
    analyze_button->setEnabled((running || !entries_.empty()) && !stopping_);
    remove_button->setEnabled(!entries_.empty());
    graph_save->refresh();
}

// ------------------------------------------------------------------ the graph

std::string BitratePanel::view_name() const {
    if (frame_radio->isChecked()) {
        return "frame";
    }
    if (gop_radio->isChecked()) {
        return "gop";
    }
    return "second";
}

std::shared_ptr<const BitratePlot> BitratePanel::entry_plot(BitrateEntry& entry) const {
    // A file's line for the graph chosen, worked out once.
    if (!entry.data) {
        return nullptr;
    }
    const std::pair<std::string, bool> key{view_name(), adjust_start_checkbox->isChecked()};
    auto& plot = entry.plots[key];
    if (!plot) {
        plot = std::make_shared<const BitratePlot>(key.first == "frame"   ? frame_plot(*entry.data, key.second)
                                                   : key.first == "gop" ? gop_plot(*entry.data, key.second)
                                                                        : second_plot(*entry.data, key.second));
    }
    return plot;
}

void BitratePanel::show_frame_types_box() {
    frame_types_box->setEnabled(frame_radio->isChecked());
    frame_types_legend->setVisible(frame_radio->isChecked() && frame_types_box->isChecked());
}

void BitratePanel::refresh_plot() {
    // Every ticked file's line, for the graph chosen. The zoom is kept, as in Metric Graphs: a line ticked, read or
    // removed leaves the time range in view; another graph or Adjust start resets it.
    chart->clear();
    current_plots_.clear();
    std::vector<std::pair<const BitrateEntry*, std::shared_ptr<const BitratePlot>>> plots;
    for (auto& [key, entry] : entries_) {
        if (!entry.enabled) {
            continue;
        }
        if (std::shared_ptr<const BitratePlot> plot = entry_plot(entry)) {
            plots.emplace_back(&entry, std::move(plot));
        }
    }
    // In megabits once a line reaches 1000 kb/s, where the table also
    // switches to Mb/s: in kb/s, a 4K film's busiest second puts 250000 on
    // the axis.
    const bool mega = std::ranges::any_of(plots, [](const auto& item) {
        const std::vector<float>& values = item.second->values;
        return !values.empty() && *std::ranges::max_element(values) >= 1000;
    });
    value_scale_ = mega ? 1000 : 1;
    const std::string view = view_name();
    if (view == "frame") {
        chart->set_y_axis_label(mega ? app::tr("Frame size (Mbit)") : app::tr("Frame size (kbit)"));
        value_unit_ = mega ? app::tr("Mbit") : app::tr("kbit");
    } else {
        if (view == "gop") {
            chart->set_y_axis_label(mega ? app::tr("GOP bitrate (Mb/s)") : app::tr("GOP bitrate (kb/s)"));
        } else {
            chart->set_y_axis_label(mega ? app::tr("Video bitrate (Mb/s)") : app::tr("Video bitrate (kb/s)"));
        }
        value_unit_ = mega ? app::tr("Mb/s") : app::tr("kb/s");
    }
    for (const auto& [entry, plot] : plots) {
        // What the line's spans point into, kept alive by the graph: the
        // plot, the line in megabits, and the frames' types.
        struct DrawnLine {
            std::shared_ptr<const BitratePlot> plot;
            std::vector<float> mega_values;
            std::shared_ptr<const std::vector<std::uint8_t>> frame_types;
        };
        // Only the frame graph has a point for each frame.
        auto line = std::make_shared<DrawnLine>(DrawnLine{plot, {}, view == "frame" ? entry->frame_types : nullptr});
        if (mega) {
            line->mega_values = plot->values;
            for (float& value : line->mega_values) {
                value /= 1000;
            }
        }
        const std::vector<float>& values = mega ? line->mega_values : plot->values;
        ChartSeries series{std::span(plot->times), std::span(values), line, entry->color, true};
        series.dash = entry->dash;
        if (line->frame_types && frame_types_box->isChecked()) {
            series.marks = *line->frame_types;
            series.mark_colors = frame_type_colors();
        }
        chart->set_series(entry->series, std::move(series));
        const double start = adjust_start_checkbox->isChecked() ? entry->data->start_time() : 0;
        current_plots_.push_back({entry_name(*entry), plot, line->frame_types, entry->data, start});
    }
    // Go to frame and the range boxes reach the longest video's last frame.
    long long frames = 0;
    for (const DrawnPlot& drawn : current_plots_) {
        frames = std::max(frames, drawn.data->frame_count());
    }
    frame_controls->set_bounds(0, static_cast<int>(std::max(0LL, frames - 1)));
    // Videos of other frame rates: a frame number is a moment of its own in
    // each, so the range is in seconds.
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
    const bool frames = view_name() == "frame";
    difference_box->setEnabled(possible);
    difference_box->setToolTip(
        !possible ? app::tr("Show exactly two videos to draw their difference.")
        : frames  ? app::tr("Draws the first video's frame sizes minus the second's, frame by frame, in a band under "
                            "the graph with its own scale.")
                  : app::tr("Draws the first video's bitrate minus the second's at each moment, in a band under the "
                            "graph with its own scale."));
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
    const bool frame_graph = view_name() == "frame";
    std::vector<std::optional<ReadoutPoint>> points;
    for (const auto& [name, plot, frame_types, packets, start] : current_plots_) {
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
    const bool frame_graph = view_name() == "frame";
    std::vector<std::optional<ReadoutPoint>> points;
    std::optional<double> time;
    for (const auto& [name, plot, frame_types, packets, start] : current_plots_) {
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
    // A time typed to the millisecond is a frame's within half of one, as
    // the boxes show it (FrameControls::Timeline).
    constexpr double half_a_millisecond = 0.0005;
    // The first line the time is not past the end of answers, as the first
    // line with the frame does in time_of_frame: the frame boxes reach the
    // longest line's last frame. Issue #140: the first line alone answered,
    // so a time past its end went to its last frame, or cleared the range.
    std::optional<int> last;  // past every line's end: the latest last frame
    for (const DrawnPlot& drawn : current_plots_) {
        const std::vector<double>& times = drawn.data->times;  // in presentation order
        if (times.empty()) {
            continue;
        }
        const double at = seconds + drawn.start;
        if (at - half_a_millisecond > times.back()) {
            last = std::max(last.value_or(0), static_cast<int>(times.size()) - 1);
            continue;
        }
        if (at_or_after) {
            const auto found = std::lower_bound(times.begin(), times.end(), at - half_a_millisecond);
            return static_cast<int>(found - times.begin());
        }
        const auto found = std::upper_bound(times.begin(), times.end(), at + half_a_millisecond);
        return found == times.begin() ? std::nullopt : std::optional(static_cast<int>(found - times.begin()) - 1);
    }
    return at_or_after ? std::nullopt : last;
}

std::optional<int> BitratePanel::frame_at(double time) const {
    const bool frame_graph = view_name() == "frame";
    for (const auto& [name, plot, frame_types, packets, start] : current_plots_) {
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
        // Each end from the first line with that frame, as time_of_frame
        // has it: a range past a shorter first video's end reaches the
        // longer one's frames (it stopped at the shorter one's last frame).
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
                         : seconds ? app::tr("Statistics of {start} to {end}, each video's own frames.",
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
    QString title = app::tr("{label} vs time", {{"label", app::tr("Video bitrate")}}) + QStringLiteral(" — ") +
                    view->text();
    if (const std::optional<std::pair<int, int>> frames = frame_controls->selected_frames()) {
        title += app::tr(" — frames {first} to {last}", {{"first", frames->first}, {"last", frames->second}});
    } else if (const std::optional<std::pair<double, double>> seconds = frame_controls->selected_seconds()) {
        title += app::tr(" — {start} to {end}", {{"start", FrameControls::time_text(seconds->first)},
                                                 {"end", FrameControls::time_text(seconds->second)}});
    }
    return title;
}

ExportTable BitratePanel::export_table() const {
    // The lines drawn (refresh_plot's), in the table's order, with its
    // columns' figures.
    ExportTable exported{{app::tr("Series"), app::tr("Duration"), app::tr("Frames"), app::tr("Average"),
                          app::tr("Minimum"), app::tr("Maximum")},
                         {}};
    for (const auto& [key, entry] : entries_) {
        if (!entry.enabled || !entry.data) {
            continue;
        }
        const std::optional<BitrateSummary> summary = shown_summary(entry);
        const QString name = entry_name(entry);
        exported.second.emplace_back(
            entry.reference ? app::tr("{name} (the reference)", {{"name", name}}) : name,
            VideoLook{.color = entry.color, .dash = entry.dash},
            std::vector<QString>{qt_text(format_hms(entry.data->duration(), 2)),
                                 python_format("{count:,}", {{"count", entry.data->frame_count()}}),
                                 summary ? rate_text(summary->average_kbps) : QString(),
                                 summary ? rate_text(summary->minimum_kbps) : QString(),
                                 summary ? rate_text(summary->maximum_kbps) : QString()});
    }
    return exported;
}

QPixmap BitratePanel::render_export_image(const QString& title) {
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
    return export_image(*chart, title.isEmpty() ? export_title() : title, export_table(), font(),
                        exports_.export_colours(), keys);
}

QPixmap BitratePanel::render_export_image(QSize size) {
    const QSize own = chart->size();
    chart->resize(size);
    QPixmap image = render_export_image();
    chart->resize(own);
    return image;
}

std::optional<BitrateState> BitratePanel::state_of(const std::filesystem::path& path) const {
    const QString key = path_key(path);
    for (const auto& [listed, entry] : entries_) {
        if (listed == key) {
            return entry.data ? BitrateState::complete : entry.state;
        }
    }
    return std::nullopt;
}

std::shared_ptr<const BitrateData> BitratePanel::data_of(const std::filesystem::path& path) const {
    const QString key = path_key(path);
    for (const auto& [listed, entry] : entries_) {
        if (listed == key) {
            return entry.data;
        }
    }
    return nullptr;
}

bool BitratePanel::wants_reading(const std::filesystem::path& path) const {
    const QString key = path_key(path);
    for (const auto& [listed, entry] : entries_) {
        if (listed == key) {
            if (entry.data) {
                return file_identity(path) != entry.read_as;
            }
            return entry.state == BitrateState::ready || entry.state == BitrateState::stopped;
        }
    }
    return true;
}

void BitratePanel::adopt_read(const BitratePanel& from, const std::vector<std::filesystem::path>& paths,
                              const std::map<std::filesystem::path, std::optional<SavedBitrate>>& saved) {
    bool first = true;
    for (const std::filesystem::path& path : paths) {
        const QString key = path_key(path);
        const bool reference = std::exchange(first, false);
        if (std::any_of(entries_.begin(), entries_.end(), [&key](const auto& item) { return item.first == key; })) {
            continue;
        }
        BitrateEntry entry;
        if (const auto as_saved = saved.find(path); as_saved != saved.end()) {
            if (!as_saved->second) {
                continue;
            }
            const SavedBitrate& bitrate = *as_saved->second;
            // Named by its file's path, not the export's key for it; but
            // coloured by the key: an older comparison of the file now at
            // that path, drawn beside it, is a line of its own.
            entry.path = bitrate.info.path.empty() ? path : bitrate.info.path;
            const VideoLook look = colors_->look_for(path);
            entry.color = look.color;
            entry.dash = look.dash;
            entry.look_path = path;
            entry.info = bitrate.info;
            entry.data = std::make_shared<const BitrateData>(bitrate.data);
            entry.frame_types = std::make_shared<const std::vector<std::uint8_t>>(
                bitrate.frame_types.value_or(std::vector<std::uint8_t>()));
        } else {
            const auto found = std::find_if(from.entries_.begin(), from.entries_.end(),
                                            [&key](const auto& item) { return item.first == key; });
            if (found == from.entries_.end() || !found->second.data) {
                continue;
            }
            entry.path = found->second.path;
            entry.color = found->second.color;
            entry.dash = found->second.dash;
            entry.look_path = found->second.look_path;
            entry.info = found->second.info;
            entry.data = found->second.data;
            entry.frame_types = found->second.frame_types;
            entry.read_as = found->second.read_as;
        }
        entry.series = next_series_++;
        entry.reference = reference;
        entry.state = BitrateState::complete;
        entries_.emplace_back(key, std::move(entry));
    }
    // Two of one file name (saved comparisons of an encode and of another
    // over it): the second and on numbered, as the export's files are.
    std::map<QString, int> uses;
    for (auto& [key, entry] : entries_) {
        const QString name = name_of(entry.path);
        if (const int use = ++uses[name]; use > 1) {
            entry.label = name + QStringLiteral(" (%1)").arg(use);
        }
    }
    rebuild_table();
    refresh_plot();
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
    const std::optional<QString> title = ask_graph_title(dialogs, app::tr("Export bitrate plot"), export_title());
    if (!title) {
        return;
    }
    const QString path = dialogs.save_file(app::tr("Export bitrate plot"), png_name(), app::tr("PNG image (*.png)"));
    report_to(exports_.reporter(), save_as(path, [this, &title](const QString& out) {
                  return write_image_file(out, render_export_image(*title).toImage());
              }));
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

void BitratePanel::save_graph() {
    if (!chart->has_data()) {
        return;
    }
    std::vector<QuickFile> files{image_file(png_name(), [this] { return render_export_image(); })};
    exports_.quick_saves().save_in_export_folder(std::move(files), exports_.reporter());
}

void BitratePanel::on_export_data(const std::string& format) {
    const QString folder =
        dialogs.choose_folder(app::tr("Export bitrate data to"), exports_.quick_saves().export_folder());
    if (!folder.isEmpty()) {
        exports_.quick_saves().save(folder, data_files_of({format}), exports_.reporter());
    }
}

void BitratePanel::fill_graph_menu(QMenu& menu) {
    connect(menu.addAction(app::tr("Graph as PNG...")), &QAction::triggered, this, [this] { on_export_png(); });
    connect(menu.addAction(app::tr("Bitrate data as JSON...")), &QAction::triggered, this,
            [this] { on_export_data("json"); });
    connect(menu.addAction(app::tr("Bitrate data as CSV...")), &QAction::triggered, this,
            [this] { on_export_data("csv"); });
}

}  // namespace vml::app
