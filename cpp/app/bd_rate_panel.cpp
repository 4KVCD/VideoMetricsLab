#include "bd_rate_panel.h"

#include <QAbstractItemView>
#include <QClipboard>
#include <QComboBox>
#include <QDialog>
#include <QFile>
#include <QFileInfo>
#include <QGroupBox>
#include <QGuiApplication>
#include <QHBoxLayout>
#include <QHeaderView>
#include <QLabel>
#include <QMenu>
#include <QLineEdit>
#include <QListWidget>
#include <QPoint>
#include <QPushButton>
#include <QSignalBlocker>
#include <QSizePolicy>
#include <QStyle>
#include <QTableWidget>
#include <QTableWidgetItem>
#include <QVBoxLayout>

#include <algorithm>
#include <cmath>
#include <exception>
#include <map>
#include <set>

#include "app_dialog.h"
#include "i18n.h"
#include "metric_order.h"
#include "popup_panel.h"
#include "rate_curve_chart.h"
#include "text_panel.h"
#include "theme.h"
#include "vml/append.h"
#include "vml/bd_rate.h"
#include "vml/bd_rate_report.h"
#include "vml/metrics.h"
#include "vml/platform/system.h"
#include "vml/python_json.h"
#include "widgets.h"
#include "window_helpers.h"

namespace vml::app {

namespace {

// Points on a drawn curve: enough for it to look smooth at any width.
constexpr int curve_samples = 96;
// The results table shows this many rows before it scrolls.
constexpr int visible_result_rows = 20;

const char* const add_videos_tooltip =
    N_("Add videos scored in this session. Each one's sequence is its reference's file name, and its bitrate is "
       "the video's own.");
// Add videos' tooltip while it is greyed: nothing is scored in the session.
const char* const nothing_scored_tooltip = N_("Score videos on the Videos tab first.");
const char* const import_tooltip =
    N_("Add encodes from a CSV file with a row per encode (columns sequence, kbps, and a column per metric key: "
       "vmaf, psnr, ssim...), or from a JSON file: results as Export results or the command line's --json write "
       "them, or a run file (.metrics.json). The command line's bdrate reads the same files.");

// The metric keys, in the order shown (shown_metrics): the results' columns.
std::vector<std::string> all_metric_keys() {
    std::vector<std::string> keys;
    for (const MetricDefinition* metric : shown_metrics()) {
        keys.emplace_back(metric->key);
    }
    return keys;
}

// A BD-rate as a cell shows it: "−26.6%", "+0.4%", "n/a".
QString percent_cell_text(const std::optional<double>& value) {
    if (!value) {
        return app::tr("n/a");
    }
    QString text = qt_text(bd_rate_percent_text(value));
    if (text.startsWith(QLatin1Char('-'))) {
        text[0] = QChar(0x2212);  // the minus sign, as the window shows negatives
    }
    return text;
}

// A results cell: its text, its colour (green for bitrate saved, red for
// bitrate lost, faint for none) and why it has none.
QTableWidgetItem* percent_item(const std::optional<double>& value, const QString& why) {
    auto* item = new QTableWidgetItem(percent_cell_text(value));
    item->setTextAlignment(Qt::AlignRight | Qt::AlignVCenter);
    if (!value) {
        theme::foreground(item, theme::color("faint"));
        item->setToolTip(why);
    } else if (*value <= -0.05) {  // shown as -0.1% or less
        theme::foreground(item, theme::color("good"));
    } else if (*value >= 0.05) {
        theme::foreground(item, theme::color("failed"));
    }
    return item;
}

QTableWidgetItem* text_item(const QString& text) {
    auto* item = new QTableWidgetItem(text);
    item->setTextAlignment(Qt::AlignLeft | Qt::AlignVCenter);
    return item;
}

// The real chooser for BdRatePanel::choose_videos: a tick list in a panel
// under the button (issue #239), Add adding the videos ticked. Esc or a
// click outside closes it, adding none.
void choose_in_panel(QWidget* anchor, const QStringList& items,
                     const std::function<void(const std::vector<int>&)>& add) {
    auto* panel = new PopupPanel(anchor->window());
    panel->setObjectName(QStringLiteral("addScoredVideos"));
    panel->setAttribute(Qt::WA_DeleteOnClose);
    panel->setAccessibleName(app::tr("Add scored videos"));
    auto* layout = new QVBoxLayout(panel);
    auto* heading = new QLabel(app::tr("Add scored videos"));
    theme::set_role(heading, "title");
    layout->addWidget(heading);
    layout->addWidget(new QLabel(app::tr("Tick the videos to add.")));
    auto* list = new QListWidget;
    for (const QString& text : items) {
        auto* item = new QListWidgetItem(text, list);
        item->setFlags(item->flags() | Qt::ItemIsUserCheckable);
        item->setCheckState(Qt::Unchecked);
        item->setToolTip(text);  // the whole line where it is cut short
    }
    // As wide as its longest line, within the window; a longer line is cut
    // in its middle, not scrolled: a scroll bar under a list sized to its
    // rows covered the last row (with one video, the only one).
    list->setHorizontalScrollBarPolicy(Qt::ScrollBarAlwaysOff);
    list->setTextElideMode(Qt::ElideMiddle);
    const int rows = std::clamp(static_cast<int>(items.size()), 1, 12);
    const int bar = static_cast<int>(items.size()) > rows ? list->style()->pixelMetric(QStyle::PM_ScrollBarExtent) : 0;
    const int widest = list->sizeHintForColumn(0) + 2 * list->frameWidth() + bar + 4;
    const int room = anchor->window()->width() - theme::scaled(48);
    list->setFixedWidth(std::clamp(widest, std::min(theme::scaled(560), room), std::max(room, 1)));
    // As tall as its videos, up to a dozen: no empty rows below a few.
    list->setFixedHeight(list->sizeHintForRow(0) * rows + 2 * list->frameWidth() + 4);
    layout->addWidget(list);
    auto* buttons = new QHBoxLayout;
    buttons->addStretch(1);
    auto* add_button = new QPushButton(app::tr("Add"));
    theme::set_role(add_button, "primary");
    add_button->setEnabled(false);  // until one is ticked
    buttons->addWidget(add_button);
    layout->addLayout(buttons);
    const auto ticked = [list] {
        std::vector<int> chosen;
        for (int row = 0; row < list->count(); ++row) {
            if (list->item(row)->checkState() == Qt::Checked) {
                chosen.push_back(row);
            }
        }
        return chosen;
    };
    QObject::connect(list, &QListWidget::itemChanged, add_button,
                     [add_button, ticked] { add_button->setEnabled(!ticked().empty()); });
    QObject::connect(add_button, &QPushButton::clicked, panel, [panel, ticked, add] {
        const std::vector<int> chosen = ticked();
        panel->close();
        add(chosen);
    });
    panel->open_under(anchor, true);  // the button is at its card's left
    list->setFocus();
}

// A side's one-encode table for a scored video.
RateTable table_of(RateTable::Encode encode) {
    RateTable table;
    table.columns = {"sequence", "kbps"};
    for (const std::string& key : all_metric_keys()) {
        const auto score = encode.scores.find(key);
        if (score != encode.scores.end() && score->second) {
            table.metric_keys.push_back(key);
            table.columns.push_back(key);
        }
    }
    table.encodes.push_back(std::move(encode));
    return table;
}

// The take a scored video is (BdRatePanel::Side::video_takes): the file it
// decodes, which for a row standing in for another's file (its path made
// up) is that file, and its reference.
std::pair<std::filesystem::path, std::filesystem::path> take_of(const ComparisonResult& result) {
    return {result.distorted_info.path.empty() ? result.distorted : result.distorted_info.path, result.source};
}

}  // namespace

// Where a scored video's encodes are kept in a side's sources.
QString video_source_key(const GraphPanel::Run& run) {
    return QStringLiteral("video:") +
           (run.identity.empty() ? qt_text(platform::path_text(run.result->distorted)) : qt_text(run.identity));
}

BdRatePanel::BdRatePanel(std::function<std::vector<GraphPanel::Run>()> runs, PanelExports& exports, QWidget* parent)
    : QWidget(parent), runs_(std::move(runs)), exports_(exports) {
    dialogs = standard_dialogs(this);
    choose_videos = choose_in_panel;
    copy_text = [](const QString& text) { QGuiApplication::clipboard()->setText(text); };

    auto* root = new QVBoxLayout(this);
    auto* sides = new QHBoxLayout;
    sides->addWidget(build_side(anchor, app::tr("Anchor")), 1);
    sides->addWidget(build_side(test, app::tr("Test")), 1);
    root->addLayout(sides);
    add_options_row(root);
    add_results(root);
    add_chart(root);
    root->addStretch(1);
    refresh_add_videos(runs_());
    // The columns, the chart's metric list and the results in the metrics'
    // new order, the chart keeping its metric.
    connect(&metric_order_signal(), &MetricOrderSignal::changed, this, [this] {
        label_metric_columns();
        fill_metric_combo();
        recalculate();
    });
    recalculate();
}

// A side's box: its name, its sequences, and its buttons.
QGroupBox* BdRatePanel::build_side(Side& side, const QString& title) {
    side.box = new QGroupBox(title);
    auto* layout = new QVBoxLayout(side.box);
    auto* name_row = new QHBoxLayout;
    name_row->addWidget(new QLabel(app::tr("Name:")));
    side.name_edit = new QLineEdit;
    side.name_edit->setPlaceholderText(title);
    connect(side.name_edit, &QLineEdit::textChanged, this, [this] { on_name_changed(); });
    name_row->addWidget(side.name_edit, 1);
    side.count_label = new QLabel;
    name_row->addWidget(side.count_label);
    layout->addLayout(name_row);

    side.sequences = new QTableWidget(0, 3);
    // Tab leaves the table for the next control; the arrows move between its cells.
    side.sequences->setTabKeyNavigation(false);
    not_exported(side.sequences);  // the encodes compared, not data to save: the table's is the BD-rates
    side.sequences->setHorizontalHeaderLabels({app::tr("Sequence"), app::tr("Encodes"), app::tr("Metrics scored")});
    side.sequences->setEditTriggers(QAbstractItemView::NoEditTriggers);
    side.sequences->setSelectionMode(QAbstractItemView::NoSelection);
    side.sequences->verticalHeader()->setVisible(false);
    side.sequences->horizontalHeader()->setSectionResizeMode(0, QHeaderView::Stretch);
    side.sequences->horizontalHeader()->setSectionResizeMode(1, QHeaderView::ResizeToContents);
    side.sequences->horizontalHeader()->setSectionResizeMode(2, QHeaderView::ResizeToContents);
    side.sequences->setMaximumHeight(160);
    layout->addWidget(side.sequences);
    // While it has no sequences, the table says why and how to fill it
    // (issue #239's "Can't start yet": in place of a dialog at Add videos),
    // centred in its rows' room, under its heading.
    side.empty_note = new QWidget;
    side.empty_note->setObjectName("bdRateNothingScored");
    side.empty_note->setAttribute(Qt::WA_TransparentForMouseEvents);
    auto* note_layout = new QVBoxLayout(side.empty_note);
    note_layout->addStretch(1);
    auto* empty_heading = new QLabel(app::tr("Nothing scored yet"));
    empty_heading->setAlignment(Qt::AlignCenter);
    note_layout->addWidget(empty_heading);
    auto* empty_text = new QLabel(app::tr("Score videos on the Videos tab and they can be added here, or import a "
                                          "CSV or JSON file."));
    empty_text->setWordWrap(true);
    empty_text->setAlignment(Qt::AlignCenter);
    // A few short lines, not one across the card: centred between stretches,
    // as wide as the room up to this (an alignment would give it its size
    // hint's width, and its lines no room below).
    empty_text->setMaximumWidth(theme::scaled(420));
    theme::set_role(empty_text, "hint");
    auto* text_row = new QHBoxLayout;
    text_row->addStretch(0);
    text_row->addWidget(empty_text, 1);
    text_row->addStretch(0);
    note_layout->addLayout(text_row);
    note_layout->addStretch(1);
    auto* viewport_layout = new QVBoxLayout(side.sequences->viewport());
    viewport_layout->setSizeConstraint(QLayout::SetNoConstraint);  // never sizes the table
    viewport_layout->setContentsMargins(0, 0, 0, 0);
    viewport_layout->addWidget(side.empty_note);

    auto* buttons = new QHBoxLayout;
    side.add_videos_button = new QPushButton(app::tr("Add videos\xE2\x80\xA6"));  // its tooltip: refresh_add_videos
    side.import_button = new QPushButton(app::tr("Import CSV/JSON\xE2\x80\xA6"));
    side.import_button->setToolTip(app::tr(import_tooltip));
    side.clear_button = new QPushButton(app::tr("Clear"));
    theme::set_role(side.clear_button, "quiet");  // VML Modern: read as text, a line apart
    // A panel under the button, opened on its press as a menu is.
    PopupPanel::open_on_press(side.add_videos_button, [this, &side] { on_add_videos(side); });
    connect(side.import_button, &QPushButton::clicked, this, [this, &side] { on_import(side); });
    connect(side.clear_button, &QPushButton::clicked, this, [this, &side] { on_clear(side); });
    buttons->addWidget(side.add_videos_button);
    buttons->addWidget(side.import_button);
    buttons->addWidget(theme::separator());
    buttons->addWidget(side.clear_button);
    buttons->addStretch(1);
    layout->addLayout(buttons);
    // Under the buttons, a line of its own (the card is half the tab wide),
    // kept from the start so the card doesn't grow as it comes.
    side.note = new QLabel;
    side.note->setObjectName("bdRateSideNote");
    side.note->setTextFormat(Qt::PlainText);
    side.note->setSizePolicy(QSizePolicy::Ignored, QSizePolicy::Preferred);  // never widens the card
    side.note->setMinimumHeight(side.note->fontMetrics().height());
    theme::set_role(side.note, "hint");
    layout->addWidget(side.note);
    refresh_side_table(side);
    return side.box;
}

// Group by, the warnings, Copy as markdown and Export.
void BdRatePanel::add_options_row(QVBoxLayout* root) {
    // A toolbar of its own.
    QBoxLayout* row = nullptr;
    QWidget* bar = theme::container("toolbar", true, &row);
    bar->setObjectName("options_bar");
    auto* group_label = new QLabel(app::tr("Group by:"));
    row->addWidget(group_label);
    group_combo = new QComboBox;
    group_label->setBuddy(group_combo);  // its name, to a screen reader
    group_combo->setToolTip(app::tr("A mean and median for each value of this column of the anchor's CSV files."));
    connect(group_combo, &QComboBox::currentIndexChanged, this, [this] { recalculate(); });
    row->addWidget(group_combo);
    warnings_button = new QPushButton;
    // A panel under the button, as Add/remove metrics': the warnings to read
    // and copy, gone at a click outside.
    PopupPanel::open_on_press(warnings_button, [this] { on_show_warnings(); });
    row->addWidget(warnings_button);
    row->addStretch(1);
    // Copy as markdown is the clipboard's, not an export: the table's and
    // the chart's saves are their cards' save buttons (add_results, add_chart).
    copy_button = new QPushButton(app::tr("Copy as markdown"));
    connect(copy_button, &QPushButton::clicked, this, [this] { on_copy(); });
    row->addWidget(copy_button);
    root->addWidget(bar);
    refresh_group_choices();
}

// The heading and the table: a column per metric, a row per summary and
// sequence.
void BdRatePanel::add_results(QVBoxLayout* root) {
    // The heading over its table, one card, the heading its title.
    QBoxLayout* layout = nullptr;
    QWidget* card = theme::container("card", false, &layout);
    card->setObjectName("results_card");
    heading_label = new QLabel;
    heading_label->setWordWrap(true);
    theme::set_role(heading_label, "title");
    // The table's save button in the card's top-right corner (issue #224): the
    // table as shown, in Settings' Quick saves formats.
    table_save = new SaveButton(app::tr("Save table"), SaveKind::data);
    table_save->why_not = [this] {
        return !report_                                        ? nothing_shown_text()
               : exports_.quick_saves().data_formats().empty() ? no_format_text()
                                                               : QString();
    };
    table_save->describe = [this] {
        return quick_save_tooltip(app::tr("the BD-rate table"), exports_.quick_saves().data_formats());
    };
    table_save->save = [this] { save_table(); };
    table_save->save_as = [this](QMenu& menu) { fill_table_menu(menu); };
    auto* head = new QHBoxLayout;
    head->addWidget(heading_label, 1);
    head->addWidget(table_save, 0, Qt::AlignTop);
    layout->addLayout(head);
    results = new QTableWidget(0, 1 + static_cast<int>(metrics().size()));
    // Tab leaves the table for the next control; the arrows move between its cells.
    results->setTabKeyNavigation(false);
    results->setAccessibleName(app::tr("Results"));
    // A right-click: the save button's Save as... items.
    results->setContextMenuPolicy(Qt::CustomContextMenu);
    connect(results, &QWidget::customContextMenuRequested, this, [this](const QPoint& at) {
        if (report_) {
            QMenu menu;
            fill_table_menu(menu);
            menu.exec(results->viewport()->mapToGlobal(at));
        }
    });
    label_metric_columns();
    results->setEditTriggers(QAbstractItemView::NoEditTriggers);
    results->setSelectionBehavior(QAbstractItemView::SelectRows);
    results->setSelectionMode(QAbstractItemView::SingleSelection);
    results->verticalHeader()->setVisible(false);
    results->horizontalHeader()->setHighlightSections(false);  // a selected row would turn every heading bold
    results->horizontalHeader()->setSectionResizeMode(0, QHeaderView::Stretch);
    for (int column = 1; column < results->columnCount(); ++column) {
        results->horizontalHeader()->setSectionResizeMode(column, QHeaderView::ResizeToContents);
    }
    connect(results, &QTableWidget::currentCellChanged, this, [this](int row) { on_results_row(row); });
    layout->addWidget(results);
    root->addWidget(card);
}

// The chosen sequence's name, the metric to draw, and the chart.
void BdRatePanel::add_chart(QVBoxLayout* root) {
    // The chosen sequence, its metric and the chart, one card in VML Modern.
    QBoxLayout* layout = nullptr;
    QWidget* card = theme::container("card", false, &layout);
    card->setObjectName("chart_card");
    auto* row = new QHBoxLayout;
    sequence_label = new QLabel;
    QFont bold = sequence_label->font();
    bold.setBold(true);
    sequence_label->setFont(bold);
    row->addWidget(sequence_label);
    metric_combo = new QComboBox;
    metric_combo->setAccessibleName(app::tr("Metric"));
    fill_metric_combo();
    connect(metric_combo, &QComboBox::currentIndexChanged, this, [this] { refresh_chart(); });
    row->addWidget(metric_combo);
    row->addStretch(1);
    // The chart's save button: the chart shown, as PNG.
    chart_save = new SaveButton(app::tr("Save chart"), SaveKind::picture);
    chart_save->why_not = [this] { return chart->plot() ? QString() : nothing_shown_text(); };
    chart_save->describe = [] { return quick_save_tooltip(app::tr("the chart as PNG"), {}); };
    chart_save->save = [this] { save_chart(); };
    chart_save->save_as = [this](QMenu& menu) { fill_chart_menu(menu); };
    row->addWidget(chart_save);
    layout->addLayout(row);
    chart = new RateCurveChart;
    chart->setContextMenuPolicy(Qt::CustomContextMenu);
    connect(chart, &QWidget::customContextMenuRequested, this, [this](const QPoint& at) {
        if (chart->plot()) {
            QMenu menu;
            fill_chart_menu(menu);
            menu.exec(chart->mapToGlobal(at));
        }
    });
    chart->setMinimumHeight(theme::scaled(300));
    layout->addWidget(chart);
    root->addWidget(card);
}

void BdRatePanel::refresh_theme() {
    fill_results();  // its cells' colours are set one by one
    chart->update();
}

// ------------------------------------------------------------- the encodes

void BdRatePanel::on_add_videos(Side& side) {
    const std::vector<GraphPanel::Run> runs = runs_();
    if (runs.empty()) {  // gone since the button was enabled: greyed now, saying why
        refresh_add_videos(runs);
        return;
    }
    QStringList items;
    for (const GraphPanel::Run& run : runs) {
        const ComparisonResult& result = *run.result;
        const QString name = run.label.isEmpty() ? qt_text(platform::path_text(result.distorted.filename())) : run.label;
        // Its bitrate, or why its scores have none (left_out_text's reasons, in short)
        QString rate;
        switch (rate_refusal(result)) {
            case RateRefusal::none:
                rate = app::tr("{rate:.0f} kb/s", {{"rate", static_cast<double>(rate_of_scores(result)) / 1000}});
                break;
            case RateRefusal::range:
                rate = app::tr("scored over part of its length");
                break;
            case RateRefusal::resolution_test:
                rate = app::tr("resolution test");
                break;
            case RateRefusal::no_bitrate:
                rate = app::tr("bitrate unknown");
                break;
        }
        items.append(app::tr("{video} (reference {reference}, {rate})",
                             {{"video", name},
                              {"reference", qt_text(platform::path_text(result.source.filename()))},
                              {"rate", rate}}));
    }
    // The panel opens on the button's press (connected in build_side), and
    // what it adds comes later: the runs are the ones listed.
    choose_videos(side.add_videos_button, items,
                  [this, &side, runs](const std::vector<int>& chosen) { add_chosen_videos(side, runs, chosen); });
}

void BdRatePanel::add_chosen_videos(Side& side, const std::vector<GraphPanel::Run>& runs,
                                    const std::vector<int>& chosen) {
    std::vector<LeftOut> refused;
    for (const int index : chosen) {
        const GraphPanel::Run& run = runs[static_cast<std::size_t>(index)];
        const std::optional<RateTable::Encode> encode = rate_encode(*run.result);
        const QString name = qt_text(platform::path_text(run.result->distorted.filename()));
        if (!encode) {
            refused.push_back({.video = name, .reason = rate_refusal(*run.result)});
            continue;
        }
        const QString key = video_source_key(run);
        // Its file scored another way (a film grain twin, a "Test both" companion, another display's CVVDP)
        // already here: refused, said, rather than a second point at the same bitrate (the command line's
        // bdrate leaves such takes out too). The user picks which take the side has.
        const auto take = take_of(*run.result);
        if (std::ranges::any_of(side.video_takes,
                                [&key, &take](const auto& item) { return item.first != key && item.second == take; })) {
            refused.push_back({.video = name, .another_take = true});
            continue;
        }
        std::erase_if(side.sources, [&key](const auto& source) { return source.first == key; });
        side.sources.emplace_back(key, table_of(*encode));
        side.video_files[key] = run.result->distorted;
        side.video_takes[key] = take;
        side.whole_file_rates.erase(key);
        if (run.result->distorted_info.bit_rate_whole_file) {
            side.whole_file_rates[key] = name;
        }
    }
    show_bitrate_note(side, refused, false);
    side_changed(side);
}

void BdRatePanel::refresh_add_videos(const std::vector<GraphPanel::Run>& runs) {
    for (Side* side : {&anchor, &test}) {
        side->add_videos_button->setEnabled(!runs.empty());
        side->add_videos_button->setToolTip(app::tr(runs.empty() ? nothing_scored_tooltip : add_videos_tooltip));
    }
}

void BdRatePanel::scored_videos_changed() {
    if (isVisible()) {
        refresh_add_videos(runs_());
    }
}

void BdRatePanel::showEvent(QShowEvent* event) {
    QWidget::showEvent(event);
    refresh_add_videos(runs_());
    bring_videos_up_to_date();
}

void BdRatePanel::bring_videos_up_to_date() {
    const auto has_videos = [](const Side& side) {
        return std::ranges::any_of(side.sources,
                                   [](const auto& source) { return source.first.startsWith(QStringLiteral("video:")); });
    };
    if (!has_videos(anchor) && !has_videos(test)) {
        return;
    }
    const std::vector<GraphPanel::Run> runs = runs_();
    for (Side* side : {&anchor, &test}) {
        std::vector<LeftOut> without_rate;
        if (update_videos_of(*side, runs, without_rate)) {
            side_changed(*side);
        }
        if (!without_rate.empty()) {
            show_bitrate_note(*side, without_rate, true);
        }
    }
}

QString BdRatePanel::left_out_text(RateRefusal reason, long long count, bool taken_out) {
    // Each one's literal text, for the catalogs; the singular "not added" is
    // rate_refusal_reason's words in a sentence (the tests hold them to it).
    switch (reason) {
        case RateRefusal::range:
            // A part is rated by its own bitrate (KI-31): left out only where its packets could not be read.
            return taken_out ? ntr("{count} video taken out: it is now scored over part of its length, and that "
                                   "part's bitrate has not been read.",
                                   "{count} videos taken out: they are now scored over part of their length, and "
                                   "those parts' bitrates have not been read.",
                                   count)
                             : ntr("{count} video not added: it was scored over part of its length, and that part's "
                                   "bitrate has not been read.",
                                   "{count} videos not added: they were scored over part of their length, and those "
                                   "parts' bitrates have not been read.",
                                   count);
        case RateRefusal::resolution_test:
            return taken_out ? ntr("{count} video taken out: it is now a resolution test, the reference resized, "
                                   "with no bitrate of its own.",
                                   "{count} videos taken out: they are now resolution tests, the reference resized, "
                                   "with no bitrate of their own.",
                                   count)
                             : ntr("{count} video not added: it is a resolution test, the reference resized, with "
                                   "no bitrate of its own.",
                                   "{count} videos not added: they are resolution tests, the reference resized, with "
                                   "no bitrate of their own.",
                                   count);
        case RateRefusal::no_bitrate:
        case RateRefusal::none:
            break;
    }
    return taken_out ? ntr("{count} video taken out: its bitrate is no longer known.",
                           "{count} videos taken out: their bitrate is no longer known.", count)
                     : ntr("{count} video not added: its bitrate is not known.",
                           "{count} videos not added: their bitrate is not known.", count);
}

QString BdRatePanel::another_take_text(long long count) {
    return ntr("{count} video not added: the same file is already on this side, scored another way.",
               "{count} videos not added: the same files are already on this side, scored another way.", count);
}

void BdRatePanel::show_bitrate_note(Side& side, const std::vector<LeftOut>& videos, bool taken_out) {
    // Grouped by reason, in RateRefusal's order: the note says the reason
    // where there is one, and the tooltip each reason with its videos'
    // names (the card's one line cuts a long sentence off in a narrow
    // window: half of 1050 px holds about 70 characters).
    // Another take of a file already here (LeftOut::another_take) comes last.
    std::map<std::pair<bool, RateRefusal>, QStringList> groups;
    for (const LeftOut& video : videos) {
        groups[{video.another_take, video.reason}].append(video.video);
    }
    const auto group_text = [taken_out](const std::pair<bool, RateRefusal>& group, long long count) {
        return group.first ? another_take_text(count) : left_out_text(group.second, count, taken_out);
    };
    QStringList tooltip;
    for (const auto& [group, names] : groups) {
        tooltip.append(group_text(group, names.size()) + QLatin1Char('\n') + names.join(QLatin1Char('\n')));
    }
    const auto count = static_cast<long long>(videos.size());
    QString text;
    if (groups.size() == 1) {
        text = group_text(groups.begin()->first, count);
    } else if (groups.size() > 1) {
        text = taken_out ? ntr("{count} video taken out; hover here for why.",
                               "{count} videos taken out; hover here for why.", count)
                         : ntr("{count} video not added; hover here for why.",
                               "{count} videos not added; hover here for why.", count);
    }
    side.note->setText(text);
    side.note->setToolTip(tooltip.join(QStringLiteral("\n\n")));
}

bool BdRatePanel::update_videos_of(Side& side, const std::vector<GraphPanel::Run>& runs,
                                   std::vector<LeftOut>& without_rate) {
    bool changed = false;
    // A video scored again: its line has another identity. Where its old one
    // is no longer listed and one line alone, not added, is of its file and
    // reference, the video follows that line; otherwise it stays as it was
    // (a video taken out of the session keeps its scores here).
    const auto listed = [&runs](const QString& key) {
        return std::ranges::any_of(runs, [&key](const GraphPanel::Run& run) { return video_source_key(run) == key; });
    };
    const auto added = [&side](const QString& key) {
        return std::ranges::any_of(side.sources, [&key](const auto& source) { return source.first == key; });
    };
    for (auto& [key, table] : side.sources) {
        const auto file = side.video_files.find(key);
        if (file == side.video_files.end() || listed(key) || table.encodes.empty()) {
            continue;
        }
        const GraphPanel::Run* follows = nullptr;
        int lines = 0;
        for (const GraphPanel::Run& run : runs) {
            if (run.result->distorted == file->second &&
                platform::path_text(run.result->source) == table.encodes.front().reference &&
                !added(video_source_key(run))) {
                follows = &run;
                ++lines;
            }
        }
        if (lines != 1) {
            continue;
        }
        const QString now = video_source_key(*follows);
        side.video_files.erase(file);
        side.video_files[now] = follows->result->distorted;
        side.video_takes.erase(key);
        side.video_takes[now] = take_of(*follows->result);
        if (const auto whole = side.whole_file_rates.find(key); whole != side.whole_file_rates.end()) {
            side.whole_file_rates[now] = whole->second;
            side.whole_file_rates.erase(key);
        }
        key = now;  // brought up to date below
    }
    for (const GraphPanel::Run& run : runs) {
        const QString key = video_source_key(run);
        const auto source =
            std::ranges::find_if(side.sources, [&key](const auto& item) { return item.first == key; });
        if (source == side.sources.end()) {
            continue;
        }
        const std::optional<RateTable::Encode> encode = rate_encode(*run.result);
        const QString name = qt_text(platform::path_text(run.result->distorted.filename()));
        if (!encode) {
            side.sources.erase(source);
            side.whole_file_rates.erase(key);
            side.video_files.erase(key);
            side.video_takes.erase(key);
            without_rate.push_back({.video = name, .reason = rate_refusal(*run.result)});
            changed = true;
        } else if (source->second.encodes.front() != *encode) {
            source->second = table_of(*encode);
            side.whole_file_rates.erase(key);
            if (run.result->distorted_info.bit_rate_whole_file) {
                side.whole_file_rates[key] = name;
            }
            changed = true;
        }
    }
    return changed;
}

void BdRatePanel::on_import(Side& side) {
    const QString path =
        dialogs.open_file(app::tr("Import encodes"), app::tr("CSV or JSON file (*.csv *.json)"));
    if (!path.isEmpty()) {
        import_file(side, path);
    }
}

void BdRatePanel::import_file(Side& side, const QString& path) {
    QFile file(path);
    const QString failed_line = app::tr("Not imported: {file}", {{"file", QFileInfo(path).fileName()}});
    if (!file.open(QIODevice::ReadOnly)) {
        exports_.notify_failed(failed_line, app::tr("Could not read {path}", {{"path", path}}));
        return;
    }
    const QByteArray bytes = file.readAll();
    RateTable table;
    try {
        table = read_rate_file(std::string_view(bytes.constData(), static_cast<std::size_t>(bytes.size())),
                               QFileInfo(path).fileName().toStdString());
    } catch (const std::exception& error) {
        exports_.notify_failed(failed_line, qt_text(error.what()));
        return;
    }
    const QString key = QStringLiteral("file:") + QFileInfo(path).absoluteFilePath();
    std::erase_if(side.sources, [&key](const auto& source) { return source.first == key; });
    // Its encodes whose bitrate is the whole file's, warned of as a scored
    // video's is: keyed by the file and the encode's place in it.
    std::erase_if(side.whole_file_rates,
                  [&key](const auto& item) { return item.first.startsWith(key + QLatin1Char('\n')); });
    for (std::size_t index = 0; index < table.encodes.size(); ++index) {
        if (const std::string& video = table.encodes[index].whole_file_video; !video.empty()) {
            side.whole_file_rates[key + QLatin1Char('\n') + QString::number(index)] = qt_text(video);
        }
    }
    side.sources.emplace_back(key, std::move(table));
    if (side.name_edit->text().trimmed().isEmpty()) {
        side.name_edit->setText(QFileInfo(path).completeBaseName());
    }
    side_changed(side);
}

void BdRatePanel::on_clear(Side& side) {
    side.sources.clear();
    side.whole_file_rates.clear();
    side.video_files.clear();
    side.video_takes.clear();
    side.name_edit->clear();  // it named what was cleared
    show_bitrate_note(side, {}, false);
    side_changed(side);
}

void BdRatePanel::side_changed(Side& side) {
    refresh_side_table(side);
    refresh_group_choices();
    recalculate();
}

RateTable BdRatePanel::merged(const Side& side) {
    RateTable all;
    std::set<std::string> metric_keys;
    for (const auto& [_, table] : side.sources) {
        metric_keys.insert(table.metric_keys.begin(), table.metric_keys.end());
        for (const std::string& column : table.columns) {
            if (std::ranges::count(all.columns, column) == 0) {
                all.columns.push_back(column);
            }
        }
        append(all.encodes, table.encodes);
    }
    for (const std::string& key : all_metric_keys()) {
        if (metric_keys.contains(key)) {
            all.metric_keys.push_back(key);
        }
    }
    return all;
}

// A row per sequence: its encodes, and the metrics scored at every one.
void BdRatePanel::refresh_side_table(Side& side) {
    std::map<std::string, std::vector<const RateTable::Encode*>> by_name;
    const RateTable all = merged(side);
    for (const RateTable::Encode& encode : all.encodes) {
        by_name[encode.sequence].push_back(&encode);
    }
    side.sequences->setRowCount(static_cast<int>(by_name.size()));
    int row = 0;
    for (const auto& [name, encodes] : by_name) {
        int scored = 0;
        for (const std::string& key : all_metric_keys()) {
            scored += std::ranges::all_of(encodes, [&key](const RateTable::Encode* encode) {
                const auto score = encode->scores.find(key);
                return score != encode->scores.end() && score->second.has_value();
            });
        }
        side.sequences->setItem(row, 0, text_item(qt_text(name)));
        side.sequences->setItem(row, 1, text_item(QString::number(encodes.size())));
        side.sequences->setItem(row, 2, text_item(QString::number(scored)));
        ++row;
    }
    side.count_label->setText(app::tr("Sequences: {sequences}, encodes: {encodes}",
                                      {{"sequences", static_cast<long long>(by_name.size())},
                                       {"encodes", static_cast<long long>(all.encodes.size())}}));
    side.clear_button->setEnabled(!side.sources.empty());
    side.empty_note->setVisible(by_name.empty());
}

// None, then the anchor's text columns; the choice kept while it is there.
void BdRatePanel::refresh_group_choices() {
    const QString chosen = group_combo->currentData().toString();
    const QSignalBlocker blocker(group_combo);
    group_combo->clear();
    group_combo->addItem(app::tr("None"), QString());
    for (const std::string& column : group_columns(merged(anchor))) {
        group_combo->addItem(qt_text(column), qt_text(column));
    }
    group_combo->setCurrentIndex(std::max(0, group_combo->findData(chosen)));
}

QString BdRatePanel::side_name(const Side& side) const {
    const QString name = side.name_edit->text().trimmed();
    return name.isEmpty() ? side.name_edit->placeholderText() : name;
}

// ------------------------------------------------------------- the results

void BdRatePanel::recalculate() {
    report_.reset();
    warnings_.clear();
    const RateTable anchor_table = merged(anchor);
    const RateTable test_table = merged(test);
    if (anchor_table.encodes.empty() || test_table.encodes.empty()) {
        heading_label->setText(app::tr("Add the anchor's encodes and the test's: scored videos, or CSV or JSON "
                                       "files the command line's bdrate reads."));
    } else {
        BdRateOptions options;
        options.metrics = all_metric_keys();
        options.warn_of_metrics_neither_has = false;  // their columns' n/a says it
        options.copies_once = true;                   // one encode's run file added twice: one point
        if (const QString column = group_combo->currentData().toString(); !column.isEmpty()) {
            options.group_by = column.toStdString();
        }
        try {
            BdRateReport report = bd_rate_report(anchor_table, test_table, options);
            for (const std::string& warning : report.warnings) {
                warnings_.append(qt_text(warning));
            }
            if (report.sequences.empty()) {
                heading_label->setText(app::tr("the anchor and the test have no sequence in common"));
            } else {
                report_ = std::move(report);
                show_heading();
            }
        } catch (const std::exception& error) {
            heading_label->setText(qt_text(error.what()));
        }
    }
    for (const Side* side : {&anchor, &test}) {
        for (const auto& [_, video] : side->whole_file_rates) {
            warnings_.append(app::tr("{video}: its bitrate is the whole file's, soundtrack included",
                                     {{"video", video}}));
            if (report_) {
                // In the JSON as the command line writes it: in English.
                report_->warnings.push_back(whole_file_rate_warning(video.toStdString()));
            }
        }
    }
    if (report_) {
        const bool still_there = chosen_sequence_ && std::ranges::any_of(report_->sequences, [this](const auto& one) {
                                     return one.name == *chosen_sequence_;
                                 });
        if (!still_there) {
            chosen_sequence_ = report_->sequences.front().name;
        }
    } else {
        chosen_sequence_.reset();
    }
    warnings_button->setText(app::tr("Warnings: {count}", {{"count", static_cast<long long>(warnings_.size())}}));
    warnings_button->setVisible(!warnings_.isEmpty());
    copy_button->setEnabled(report_.has_value());
    fill_results();
    refresh_chart();
    table_save->refresh();
    chart_save->refresh();
}

// The names are in the heading, the chart's legend and the copied table.
void BdRatePanel::on_name_changed() {
    if (report_) {
        show_heading();
        refresh_chart();
    }
}

void BdRatePanel::show_heading() {
    heading_label->setText(
        app::tr("{test} against {anchor}. Sequences in both: {count}. Negative: less bitrate for the same score.",
                {{"test", side_name(test)},
                 {"anchor", side_name(anchor)},
                 {"count", static_cast<long long>(report_->sequences.size())}}));
}

void BdRatePanel::fit_to_style() { fit_table_height(results, visible_result_rows); }

void BdRatePanel::fill_results() {
    filling_ = true;
    sequence_rows_.clear();
    results->setRowCount(0);
    if (!report_) {
        hide_unscored_columns();
        fit_table_height(results, 0);
        filling_ = false;
        return;
    }
    const BdRateReport& report = *report_;
    const auto add_row = [&](const QString& name, const BdRateRow& row, const BdRateSequence* sequence) {
        const int index = results->rowCount();
        results->insertRow(index);
        QTableWidgetItem* name_item = text_item(name);
        results->setItem(index, 0, name_item);
        for (std::size_t column = 0; column < report.metrics.size(); ++column) {
            const std::string& key = report.metrics[column];
            QString why = app::tr("No sequence has a BD-rate for this metric.");
            if (sequence != nullptr) {
                const auto reason = sequence->why.find(key);
                why = reason == sequence->why.end() ? QString() : app::tr(qt_text(reason->second));
            }
            results->setItem(index, static_cast<int>(column) + 1, percent_item(row.percent.at(key), why));
        }
        if (sequence != nullptr) {
            sequence_rows_[index] = sequence->name;
            name_item->setToolTip(app::tr("Encodes: {anchor} in the anchor, {test} in the test",
                                          {{"anchor", static_cast<long long>(sequence->anchor_encodes)},
                                           {"test", static_cast<long long>(sequence->test_encodes)}}));
            return;
        }
        // A summary row: bold, on the tint Metric Graphs gives its means
        for (int column = 0; column < results->columnCount(); ++column) {
            QTableWidgetItem* item = results->item(index, column);
            QFont font = item->font();
            font.setBold(true);
            item->setFont(font);
            item->setBackground(theme::color("mean_tint"));
        }
    };
    add_row(app::tr("mean"), report.all.mean, nullptr);
    add_row(app::tr("median"), report.all.median, nullptr);
    for (const BdRateSummary& group : report.groups) {
        const QString name = group.group.empty()
                                 ? app::tr("(no {column})", {{"column", qt_text(*report.group_by)}})
                                 : qt_text(group.group);
        add_row(app::tr("{group} mean", {{"group", name}}), group.mean, nullptr);
        add_row(app::tr("{group} median", {{"group", name}}), group.median, nullptr);
    }
    for (const BdRateSequence& sequence : report.sequences) {
        add_row(qt_text(sequence.name), sequence.row, &sequence);
    }
    for (const auto& [row, name] : sequence_rows_) {
        if (chosen_sequence_ && name == *chosen_sequence_) {
            results->setCurrentCell(row, 0);
        }
    }
    hide_unscored_columns();
    fit_table_height(results, visible_result_rows);
    filling_ = false;
}

// The metric columns' headings, in the order shown (all_metric_keys).
void BdRatePanel::label_metric_columns() {
    QStringList labels{QString()};
    for (const MetricDefinition* metric : shown_metrics()) {
        labels.append(qt_text(metric->short_label));
    }
    results->setHorizontalHeaderLabels(labels);
    hide_unscored_columns();
}

// The chart's metrics in the order shown, the one chosen kept.
void BdRatePanel::fill_metric_combo() {
    const QString chosen = metric_combo->currentData().toString();
    const QSignalBlocker quiet(metric_combo);  // refresh_chart once, by the caller
    metric_combo->clear();
    for (const MetricDefinition* metric : shown_metrics()) {
        metric_combo->addItem(qt_text(metric->short_label), qt_text(metric->key));
    }
    metric_combo->setCurrentIndex(std::max(0, metric_combo->findData(chosen)));
}

bool BdRatePanel::has_bd_rate(std::string_view key) const {
    // The mean is over the sequences that have one: n/a only where none has.
    if (!report_) {
        return false;
    }
    const auto found = report_->all.mean.percent.find(std::string(key));
    return found != report_->all.mean.percent.end() && found->second.has_value();
}

bool BdRatePanel::leaves_out_unscored() const {
    const auto scored = [this](const std::string& key) { return has_bd_rate(key); };
    return report_ && std::ranges::any_of(report_->metrics, scored);
}

bool BdRatePanel::hides_column(const MetricDefinition& metric, bool leave_out) const {
    // A column only where a sequence has its BD-rate: encodes are scored for
    // a few metrics, and a column of n/a for each of the others crowds them.
    // Before a report, or with no BD-rate at all, the main metrics' columns
    // stay (their n/a saying why) and only the planes'
    // (MetricDefinition::plane_of) go.
    return (leave_out || metric.is_plane()) && !has_bd_rate(metric.key);
}

void BdRatePanel::hide_unscored_columns() {
    const bool leave_out = leaves_out_unscored();
    const std::vector<const MetricDefinition*>& shown = shown_metrics();
    for (std::size_t index = 0; index < shown.size(); ++index) {
        results->setColumnHidden(static_cast<int>(index) + 1, hides_column(*shown[index], leave_out));
    }
}

void BdRatePanel::on_results_row(int row) {
    if (filling_) {
        return;
    }
    const auto sequence = sequence_rows_.find(row);
    if (sequence == sequence_rows_.end()) {
        return;  // a summary row: the chart keeps its sequence
    }
    chosen_sequence_ = sequence->second;
    refresh_chart();
}

// The chosen sequence's curves for the chosen metric.
void BdRatePanel::refresh_chart() {
    if (!report_ || !chosen_sequence_) {
        sequence_label->clear();
        chart->set_plot(std::nullopt, app::tr("The rate curves of the sequence chosen in the table are drawn here."));
        return;
    }
    const std::string key = metric_combo->currentData().toString().toStdString();
    const MetricDefinition& metric = *find_metric(key);
    const bool lower_is_better = metric.direction == MetricDirection::lower_is_better;
    const auto curve_of = [&](const Side& side) {
        RateCurveChart::Curve curve{side_name(side), {}, {}};
        std::size_t encodes = 0;
        for (const RateTable::Encode& encode : merged(side).encodes) {
            if (encode.sequence != *chosen_sequence_) {
                continue;
            }
            ++encodes;
            // A dot where the encode has a score, and a rate and score that
            // can be drawn (a CSV file may say 0 or inf)
            const auto score = encode.scores.find(key);
            if (score != encode.scores.end() && score->second && std::isfinite(*score->second) &&
                std::isfinite(encode.kbps) && encode.kbps > 0) {
                curve.points.push_back({encode.kbps, *score->second});
            }
        }
        // The curve the BD-rate integrates, only where it took every encode
        if (curve.points.size() == encodes) {
            curve.line = pchip_curve(curve.points, lower_is_better, curve_samples, true);  // as its BD-rate counts them
        }
        return curve;
    };
    const auto sequence = std::ranges::find(report_->sequences, *chosen_sequence_, &BdRateSequence::name);
    const std::optional<double> percent = sequence->row.percent.at(key);
    QString label = qt_text(metric.short_label) + QStringLiteral(": ") + percent_cell_text(percent);
    if (const auto why = sequence->why.find(key); why != sequence->why.end()) {
        label += QStringLiteral(" (") + app::tr(qt_text(why->second)) + QStringLiteral(")");
    }
    sequence_label->setText(qt_text(*chosen_sequence_));
    chart->set_plot(RateCurveChart::Plot{curve_of(anchor), curve_of(test), qt_text(metric.short_label),
                                         lower_is_better, label});
}

// ------------------------------------------------------------- the buttons

QString BdRatePanel::table_stem() const {
    // Named after the two encoders compared, as the heading names them.
    return side_name(test) + QStringLiteral(" vs ") + side_name(anchor) + QStringLiteral(" - BD-rate");
}

std::string BdRatePanel::table_text(const std::string& format) const {
    // As the command line's bdrate writes it, the encoders named as the
    // heading names them.
    if (format == "json") {
        const std::string anchor_name = side_name(anchor).toStdString();
        const std::string test_name = side_name(test).toStdString();
        return python_json_dumps(bd_rate_json(*report_, anchor_name, test_name, anchor_name, test_name)) + "\n";
    }
    return bd_rate_csv(*report_);
}

QString BdRatePanel::chart_name() const {
    return suggested_file_name(table_stem() + QStringLiteral(" ") + metric_combo->currentText(), ".png");
}

void BdRatePanel::on_export(const std::string& format) {
    if (!report_) {
        return;
    }
    const bool json = format == "json";
    const QString path = dialogs.save_file(app::tr("Export BD-rates"),
                                           suggested_file_name(table_stem(), json ? ".json" : ".csv"),
                                           json ? app::tr("JSON file (*.json)") : app::tr("CSV file (*.csv)"));
    const std::string text = path.isEmpty() ? std::string() : table_text(format);
    report_to(exports_.reporter(), save_as(path, [&text](const QString& out) { return write_export_file(out, text); }));
}

void BdRatePanel::on_export_chart() {
    if (!chart->plot()) {
        return;
    }
    const QString path = dialogs.save_file(app::tr("Export graph"), chart_name(), app::tr("PNG image (*.png)"));
    report_to(exports_.reporter(),
              save_as(path, [this](const QString& out) {
                  return write_image_file(out, chart->render(exports_.export_colours()).toImage());
              }));
}

void BdRatePanel::save_table() {
    if (report_) {
        exports_.quick_saves().save_in_export_folder(
            data_files(table_stem(), exports_.quick_saves().data_formats(),
                       [this](const std::string& format) { return table_text(format); }),
            exports_.reporter());
    }
}

void BdRatePanel::save_chart() {
    if (chart->plot()) {
        // In Settings' Exported graphs colours, as the other tabs' graphs.
        exports_.quick_saves().save_in_export_folder(
            {image_file(chart_name(), [this] { return chart->render(exports_.export_colours()); })},
            exports_.reporter());
    }
}

void BdRatePanel::fill_table_menu(QMenu& menu) {
    // JSON first, as Settings lists the formats.
    connect(menu.addAction(app::tr("Table as JSON...")), &QAction::triggered, this, [this] { on_export("json"); });
    connect(menu.addAction(app::tr("Table as CSV...")), &QAction::triggered, this, [this] { on_export("csv"); });
}

void BdRatePanel::fill_chart_menu(QMenu& menu) {
    connect(menu.addAction(app::tr("Chart as PNG...")), &QAction::triggered, this, [this] { on_export_chart(); });
}

void BdRatePanel::on_copy() {
    if (!report_) {
        return;
    }
    // The columns the table shows (hide_unscored_columns); the saved CSV and
    // JSON keep every metric, as the command line's bdrate writes them.
    BdRateReport shown = *report_;
    const bool leave_out = leaves_out_unscored();
    std::erase_if(shown.metrics,
                  [this, leave_out](const std::string& key) { return hides_column(*find_metric(key), leave_out); });
    copy_text(qt_text(bd_rate_table(shown, side_name(anchor).toStdString(), side_name(test).toStdString())));
}

void BdRatePanel::on_show_warnings() {
    if (warnings_panel_ == nullptr) {
        warnings_panel_ = new TextPanel(app::tr("BD-rate warnings"), this);
        // Wide enough that a warning reads as a line, not a column of words.
        warnings_panel_->setMinimumWidth(warnings_panel_->fontMetrics().averageCharWidth() * 60);
    }
    warnings_panel_->set_text(warnings_.join(QLatin1Char('\n')));
    warnings_panel_->open_under(warnings_button);
    // Its left edge on the button's: the button is at the tab's left, and
    // lined up by their right edges the panel hung off the window's.
    warnings_panel_->move(warnings_button->mapToGlobal(QPoint(0, 0)).x(), warnings_panel_->y());
}

}  // namespace vml::app
