#include "saved_audit_dialog.h"

#include <QCoreApplication>
#include <QFontMetrics>
#include <QDateTime>
#include <QHBoxLayout>
#include <QLocale>
#include <QHeaderView>
#include <QLabel>
#include <QMenu>
#include <QPushButton>
#include <QTabWidget>
#include <QTableWidget>
#include <QTimer>
#include <QVBoxLayout>
#include <QtConcurrent/QtConcurrentRun>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <optional>
#include <utility>

#include "dialogs.h"
#include "i18n.h"
#include "stay_open_menu.h"
#include "table_widgets.h"
#include "theme.h"
#include "window_helpers.h"
#include "vml/metrics.h"
#include "vml/number_format.h"
#include "vml/python_json.h"
#include "vml/time_format.h"

namespace vml::app {

namespace {

// Table item that sorts numerically by Qt::UserRole when set, falling back to text comparison.
class SortedItem : public QTableWidgetItem {
public:
    explicit SortedItem(const QString& text) : QTableWidgetItem(text) {}
    bool operator<(const QTableWidgetItem& other) const override {
        const QVariant mine = data(Qt::UserRole);
        const QVariant theirs = other.data(Qt::UserRole);
        if (mine.isValid() && theirs.isValid()) {
            return mine.toDouble() < theirs.toDouble();
        }
        if (mine.isValid() != theirs.isValid()) {
            return theirs.isValid();  // Sort empty cells before numeric ones
        }
        return QTableWidgetItem::operator<(other);
    }
};

// Formats a timestamp in the local short format used by Saved Results.
QString local_time_text(std::chrono::system_clock::time_point when) {
    const auto seconds = std::chrono::duration_cast<std::chrono::seconds>(when.time_since_epoch()).count();
    return QLocale().toString(QDateTime::fromSecsSinceEpoch(seconds), QLocale::ShortFormat);
}

QTableWidgetItem* cell(const QString& text, std::optional<double> sort_key = std::nullopt) {
    auto* item = new SortedItem(text);
    if (sort_key) {
        item->setData(Qt::UserRole, *sort_key);
    }
    return item;
}

QString metric_names(const std::vector<std::string>& keys) {
    QStringList names;
    for (const std::string& key : keys) {
        const MetricDefinition* metric = find_metric(key);
        names << (metric != nullptr ? qt_text(metric->short_label) : qt_text(key));
    }
    return names.join(QStringLiteral(", "));
}

QString file_name(const std::filesystem::path& path) { return text_of(path.filename()); }

QString file_state(AuditFile file) {
    return file == AuditFile::here ? app::tr("Here") : file == AuditFile::stale ? app::tr("Stale") : app::tr("Gone");
}

QString estimate_shown(const AuditEstimate& estimate) {
    if (estimate.nothing()) {
        return {};
    }
    if (!estimate.seconds) {
        return app::tr("Unknown");
    }
    const QString time = qt_text(format_hms(std::ceil(*estimate.seconds)));  // Round sub-second estimates up to 1s
    return estimate.unknown.empty()
               ? time
               : app::tr("{time} + unknown ({metrics})", {{"time", time}, {"metrics", metric_names(estimate.unknown)}});
}

std::optional<double> estimate_key(const AuditEstimate& estimate) {
    if (estimate.nothing()) {
        return std::nullopt;
    }
    return estimate.seconds.value_or(0.0) + (estimate.unknown.empty() ? 0.0 : 1e12);  // Sort estimates with unknown parts last
}

QTableWidget* make_table(const QString& name) {
    auto* table = new QTableWidget;
    table->setAccessibleName(name);
    table->verticalHeader()->hide();
    table->setSelectionBehavior(QAbstractItemView::SelectRows);
    table->setEditTriggers(QAbstractItemView::NoEditTriggers);
    table->setWordWrap(false);
    table->horizontalHeader()->setSectionResizeMode(QHeaderView::Interactive);
    // Preserve initial list order (newest first) until the user clicks a column header.
    table->horizontalHeader()->setSortIndicator(-1, Qt::AscendingOrder);
    quick_clicks_count(table->horizontalHeader());
    table->setMinimumSize(theme::scaled(860), theme::scaled(320));
    return table;
}

// Filename stem for the exported report ("Health Report", "Report Card", or "Reports").
QString report_stem(AuditReport report) {
    return report == AuditReport::health ? app::tr("Health Report")
           : report == AuditReport::card ? app::tr("Report Card")
                                         : app::tr("Reports");
}

// Serializes `report` in `format` ("json" or "csv").
std::string report_text(const SavedAudit& audit, AuditReport report, const std::string& format) {
    return format == "json" ? python_json_dumps(saved_audit_json(audit, report)) + "\n"
                            : saved_audit_csv(audit, report);
}

// Fits columns to contents while capping each column at one third of the table width.
void fit_columns(QTableWidget* table) {
    table->resizeColumnsToContents();
    const int widest = std::max(theme::scaled(120), table->width() / 3);
    for (int column = 0; column < table->columnCount(); ++column) {
        table->setColumnWidth(column, std::min(table->columnWidth(column), widest));
    }
}

}  // namespace

SavedAuditDialog::SavedAuditDialog(QWidget* parent, std::vector<SavedComparison> list, const Settings& settings,
                                   SegmentRules segments, const Dialogs& dialogs, QuickSaves saves,
                                   ExportReport report)
    : AppDialog(parent, app::tr("Reports")),
      list_(std::move(list)),
      settings_(std::make_shared<const Settings>(settings)),
      segments_(std::move(segments)),
      dialogs_(dialogs),
      saves_(std::move(saves)),
      report_(std::move(report)),
      wanted_(default_metric_keys(settings)) {
    setObjectName(QStringLiteral("savedAuditDialog"));
    auto* outer = new QVBoxLayout(body());

    auto* top = new QHBoxLayout;
    scan_button_ = new QPushButton(app::tr("Stop"));
    scan_button_->setObjectName(QStringLiteral("savedAuditScan"));
    {
        // Size to the wider of "Stop" and "Scan again" so adjacent controls do not shift on toggle.
        const QFontMetrics metrics(scan_button_->font());
        const int widest =
            std::max(metrics.horizontalAdvance(app::tr("Stop")), metrics.horizontalAdvance(app::tr("Scan again")));
        scan_button_->setMinimumWidth(scan_button_->sizeHint().width() -
                                      metrics.horizontalAdvance(scan_button_->text()) + widest);
    }
    connect(scan_button_, &QPushButton::clicked, this, [this] {
        if (scanning_->isRunning()) {
            cancel_.cancel();
        } else {
            scan();
        }
    });
    top->addWidget(scan_button_);
    status_ = new QLabel;
    status_->setObjectName(QStringLiteral("savedAuditStatus"));
    status_->setSizePolicy(QSizePolicy::Ignored, QSizePolicy::Preferred);  // Prevent long status text from widening the dialog
    top->addWidget(status_, 1);
    wanted_button_ = new QPushButton;
    wanted_button_->setText(app::tr("Wanted metrics"));
    wanted_button_->setToolTip(app::tr("The metrics the Report Card's Missing column is against. At first, the "
                                       "metrics Settings calculate for a new video."));
    wanted_button_->setMenu(new StayOpenMenu(wanted_button_));
    top->addWidget(wanted_button_);
    outer->addLayout(top);

    tabs_ = new QTabWidget;
    health_ = make_table(app::tr("Health Report"));
    health_->setObjectName(QStringLiteral("savedAuditHealth"));
    card_ = make_table(app::tr("Report Card"));
    card_->setObjectName(QStringLiteral("savedAuditCard"));
    tabs_->addTab(report_card(health_, AuditReport::health), app::tr("Health Report"));
    tabs_->addTab(report_card(card_, AuditReport::card), app::tr("Report Card"));
    outer->addWidget(tabs_, 1);

    summary_ = new QLabel;
    summary_->setObjectName(QStringLiteral("savedAuditSummary"));
    summary_->setWordWrap(true);
    outer->addWidget(summary_);
    auto* note = new QLabel(app::tr("Times are estimates from this PC's past runs with its CPU and GPU as they are "
                                    "now. Unknown: a metric not timed yet with them."));
    note->setWordWrap(true);
    theme::set_role(note, "hint");
    outer->addWidget(note);

    auto* buttons = new QHBoxLayout;
    buttons->addStretch(1);
    auto* close = new QPushButton(app::tr("Close"));
    connect(close, &QPushButton::clicked, this, &QDialog::reject);
    buttons->addWidget(close);
    outer->addLayout(buttons);

    // Size to 90% of the parent window to accommodate the Health Report's many columns.
    if (parent != nullptr) {
        resize(parent->window()->size() * 0.9);
    }

    scanning_ = new QFutureWatcher<Scan>(this);
    connect(scanning_, &QFutureWatcher<Scan>::finished, this, [this] {
        Scan scan = scanning_->result();
        audit_ = std::move(scan.audit);
        speeds_ = std::move(scan.speeds);
        machine_ = std::move(scan.machine);
        scanned_ = true;
        show_audit();
    });
    auto* ticker = new QTimer(this);
    ticker->setInterval(100);
    connect(ticker, &QTimer::timeout, this, [this] {
        if (scanning_->isRunning()) {
            const int count = static_cast<int>(list_.size());
            status_->setText(app::tr("Reading saved result {done} of {count}...",
                                     {{"done", std::min(done_->load() + 1, count)}, {"count", count}}));
        }
    });
    ticker->start();
    fill_wanted_menu();
    scan();
}

SavedAuditDialog::~SavedAuditDialog() {
    cancel_.cancel();
    scanning_->waitForFinished();
}

AuditOptions SavedAuditDialog::options() const {
    AuditOptions options;
    options.wanted = wanted_;
    options.rule = saved_score_rule(*settings_);
    options.segments = segments_;
    options.speeds = &speeds_;
    options.machine = machine_;
    options.device_of = [settings = settings_](const std::string& key) { return metric_device(*settings, key); };
    return options;
}

void SavedAuditDialog::scan() {
    cancel_.cancel();
    cancel_ = CancelToken();
    *done_ = 0;
    status_->setText(app::tr("Reading saved result {done} of {count}...",
                             {{"done", std::min(1, static_cast<int>(list_.size()))},
                              {"count", static_cast<int>(list_.size())}}));
    AuditOptions options = this->options();
    options.speeds = nullptr;  // Loaded inside the worker thread
    scanning_->setFuture(QtConcurrent::run([list = list_, settings = settings_, options, cancel = cancel_,
                                            done = done_]() mutable {
        Scan scan;
        scan.speeds = load_speed_history(speed_history_file());
        options.speeds = &scan.speeds;
        options.machine = this_machine({}, {});  // Snapshot current CPU and GPU for estimates
        scan.machine = options.machine;
        // Match the tab's "videos" pick rule, assuming GPU available until probed otherwise.
        VideosWouldUse would_use(*settings, vship_available);
        options.would_use = &would_use;
        scan.audit = audit_saved(
            list, options, [&cancel] { return cancel.cancelled(); }, [&done](int read, int) { *done = read; });
        return scan;
    }));
    update_buttons();
}

void SavedAuditDialog::wait_for_scan() {
    scanning_->waitForFinished();
    QCoreApplication::processEvents();
}

void SavedAuditDialog::set_wanted(const std::vector<std::string>& keys) {
    wanted_ = keys;
    fill_wanted_menu();
    if (scanned_) {
        audit_gaps(audit_, options());
        fill_card();
        show_summary();
    }
}

void SavedAuditDialog::fill_wanted_menu() {
    QMenu* menu = wanted_button_->menu();
    menu->clear();
    connect(menu->addAction(app::tr("Settings' defaults")), &QAction::triggered, this,
            [this] { set_wanted(default_metric_keys(*settings_)); });
    menu->addSeparator();
    for (const MetricDefinition& metric : metrics()) {
        if (metric.is_plane()) {
            continue;
        }
        const std::string key(metric.key);
        QAction* action = menu->addAction(qt_text(metric.label));
        action->setCheckable(true);
        action->setChecked(std::find(wanted_.begin(), wanted_.end(), key) != wanted_.end());
        connect(action, &QAction::toggled, this, [this, key](bool on) {
            std::vector<std::string> keys;
            for (const MetricDefinition& each : metrics()) {  // Preserve canonical metric order
                const std::string other(each.key);
                const bool was = std::find(wanted_.begin(), wanted_.end(), other) != wanted_.end();
                if (other == key ? on : was) {
                    keys.push_back(other);
                }
            }
            wanted_ = std::move(keys);  // No need to rebuild the menu; its checkbox already toggled
            if (scanned_) {
                audit_gaps(audit_, options());
                fill_card();
                show_summary();
            }
        });
    }
}

void SavedAuditDialog::show_audit() {
    fill_health();
    fill_card();
    show_summary();
    const int read = static_cast<int>(audit_.health.size());
    status_->setText(audit_.stopped ? app::tr("Stopped: {done} of {count} saved results read.",
                                              {{"done", read}, {"count", static_cast<int>(list_.size())}})
                                    : QString());
    update_buttons();
}

void SavedAuditDialog::fill_health() {
    const QStringList headings{app::tr("ID"),           app::tr("Test video"),      app::tr("Reference"),
                               app::tr("Saved"),        app::tr("Size"),            app::tr("Format"),
                               app::tr("Older format"), app::tr("Recalculated"),    app::tr("Reference file"),
                               app::tr("Test file"),    app::tr("Lost"),            app::tr("Duplicate of"),
                               app::tr("Scored by"),    app::tr("Implementation"),  app::tr("VMAF model"),
                               app::tr("Device"),       app::tr("Partial"),         app::tr("Time to rescore")};
    health_->setSortingEnabled(false);
    health_->clear();
    health_->setColumnCount(static_cast<int>(headings.size()));
    health_->setHorizontalHeaderLabels(headings);
    health_->setRowCount(static_cast<int>(audit_.health.size()));
    const QString stale_tip = app::tr("Another file is at its path now than the one scored (replaced, or "
                                      "written again, since).");
    const QString lost_tip = app::tr("Both files are gone: relocate them if they moved, or delete this saved result.");
    for (int row = 0; row < static_cast<int>(audit_.health.size()); ++row) {
        const HealthRow& health = audit_.health[static_cast<std::size_t>(row)];
        QStringList duplicates;
        for (const std::string& id : health.duplicates) {
            duplicates << qt_text(id.substr(0, 12));
        }
        QStringList devices;
        for (const std::string& device : health.devices) {
            devices << (device == "gpu" ? QStringLiteral("GPU") : device == "cpu" ? QStringLiteral("CPU")
                                                                                  : qt_text(device));
        }
        QString partial;
        if (health.partial.starts_with("range ")) {
            partial = app::tr("Range {range}", {{"range", qt_text(health.partial.substr(6))}});
        } else if (!health.partial.empty()) {
            partial = app::tr("{done} of {count} frames", {{"done", health.compared_frames},
                                                           {"count", health.reference_frames}});
        }
        const auto saved = std::chrono::duration<double>(health.saved.time_since_epoch()).count();
        std::vector<QTableWidgetItem*> items{
            cell(qt_text(health.id.substr(0, 12))),
            cell(file_name(health.test)),
            cell(file_name(health.reference)),
            cell(local_time_text(health.saved), saved),
            cell(qt_text(file_size_text(health.bytes)), static_cast<double>(health.bytes)),
            cell(QString::number(health.format_version), health.format_version),
            cell(metric_names(health.older_format)),
            cell(metric_names(health.outdated)),
            cell(file_state(health.reference_file)),
            cell(file_state(health.test_file)),
            cell(health.lost() ? app::tr("Yes") : QString()),
            cell(duplicates.join(QStringLiteral(", "))),
            cell(QString()),
            cell(QString()),
            cell(QString()),
            cell(devices.join(QStringLiteral(", "))),
            cell(partial),
            cell(estimate_shown(health.rescore), estimate_key(health.rescore)),
        };
        QStringList builds;
        for (const std::string& build : health.builds) {
            builds << qt_text(build);
        }
        QStringList implementations;
        for (const std::string& implementation : health.implementations) {
            implementations << qt_text(implementation);
        }
        QStringList models;
        for (const std::string& model : health.models) {
            models << qt_text(model);
        }
        items[12]->setText(builds.join(QStringLiteral("; ")));
        items[13]->setText(implementations.join(QStringLiteral("; ")));
        items[14]->setText(models.join(QStringLiteral(", ")));
        items[0]->setToolTip(qt_text(health.id));
        items[1]->setToolTip(text_of(health.test));
        items[2]->setToolTip(text_of(health.reference));
        for (const int column : {8, 9}) {
            const AuditFile state = column == 8 ? health.reference_file : health.test_file;
            if (state != AuditFile::here) {
                items[static_cast<std::size_t>(column)]->setIcon(warning_icon());
                items[static_cast<std::size_t>(column)]->setToolTip(state == AuditFile::stale ? stale_tip
                                                                                               : QString());
            }
        }
        if (health.lost()) {
            items[10]->setToolTip(lost_tip);
        }
        for (int column = 0; column < static_cast<int>(items.size()); ++column) {
            health_->setItem(row, column, items[static_cast<std::size_t>(column)]);
        }
    }
    health_->setSortingEnabled(true);
    fit_columns(health_);
}

void SavedAuditDialog::fill_card() {
    std::vector<std::string> keys;
    for (const CardRow& row : audit_.card) {
        for (const CardScore& score : row.scores) {
            if (std::find(keys.begin(), keys.end(), score.key) == keys.end()) {
                keys.push_back(score.key);
            }
        }
    }
    std::vector<std::string> ordered;
    for (const MetricDefinition& metric : metrics()) {
        if (std::find(keys.begin(), keys.end(), metric.key) != keys.end()) {
            ordered.emplace_back(metric.key);
        }
    }
    QStringList headings{app::tr("ID"), app::tr("Test video"), app::tr("Reference"), app::tr("Scored")};
    for (const std::string& key : ordered) {
        headings << qt_text(metric_definition(key).short_label);
    }
    headings << app::tr("VMAF worst 1%") << app::tr("Weak segments") << app::tr("Range") << app::tr("Missing")
             << app::tr("Time to fill");
    const int sort_column = card_->horizontalHeader()->sortIndicatorSection();
    const Qt::SortOrder sort_order = card_->horizontalHeader()->sortIndicatorOrder();
    card_->setSortingEnabled(false);
    card_->clear();
    card_->setColumnCount(static_cast<int>(headings.size()));
    card_->setHorizontalHeaderLabels(headings);
    card_->setRowCount(static_cast<int>(audit_.card.size()));
    for (int row = 0; row < static_cast<int>(audit_.card.size()); ++row) {
        const CardRow& card = audit_.card[static_cast<std::size_t>(row)];
        std::vector<QTableWidgetItem*> items{cell(qt_text(card.id.substr(0, 12))), cell(file_name(card.test)),
                                             cell(file_name(card.reference))};
        items[0]->setToolTip(qt_text(card.id));
        items[1]->setToolTip(text_of(card.test));
        items[2]->setToolTip(text_of(card.reference));
        if (card.scored) {
            items.push_back(cell(local_time_text(*card.scored),
                                 std::chrono::duration<double>(card.scored->time_since_epoch()).count()));
        } else {
            items.push_back(cell(QString()));
        }
        std::optional<double> vmaf_worst;
        for (const std::string& key : ordered) {
            const auto found = std::find_if(card.scores.begin(), card.scores.end(),
                                            [&key](const CardScore& score) { return score.key == key; });
            if (found != card.scores.end() && found->score) {
                items.push_back(cell(qt_text(metric_definition(key).format_value(found->score)), *found->score));
            } else {
                items.push_back(cell(QString()));
            }
            if (key == "vmaf" && found != card.scores.end()) {
                vmaf_worst = found->worst_1_percent;
            }
        }
        items.push_back(vmaf_worst ? cell(qt_text(metric_definition("vmaf").format_value(vmaf_worst)), *vmaf_worst)
                                   : cell(QString()));
        QString weak;
        if (card.weak_segments) {
            const QString rules = qt_text(card.weak_rules);
            weak = *card.weak_segments == 0
                       ? app::tr("None ({rules})", {{"rules", rules}})
                       : ntr("{count} segment, {frames} frames ({rules})",
                             "{count} segments, {frames} frames ({rules})", *card.weak_segments,
                             {{"frames", card.weak_frames}, {"rules", rules}});
        }
        items.push_back(card.weak_segments ? cell(weak, static_cast<double>(card.weak_frames)) : cell(weak));
        items.push_back(cell(qt_text(card.range)));
        items.push_back(cell(metric_names(card.missing), static_cast<double>(card.missing.size())));
        items.push_back(cell(estimate_shown(card.fill), estimate_key(card.fill)));
        for (int column = 0; column < static_cast<int>(items.size()); ++column) {
            card_->setItem(row, column, items[static_cast<std::size_t>(column)]);
        }
    }
    card_->setSortingEnabled(true);
    card_->sortByColumn(sort_column, sort_order);  // Restore sort order after rebuilding for new wanted metrics
    fit_columns(card_);
}

void SavedAuditDialog::show_summary() {
    const AuditCounts counts = audit_counts(audit_);
    summary_->setText(ntr("{count} saved result: {older} older format, {outdated} recalculated, {stale} stale, "
                          "{lost} lost, {duplicates} duplicates, {gaps} missing metrics.",
                          "{count} saved results: {older} older format, {outdated} recalculated, {stale} stale, "
                          "{lost} lost, {duplicates} duplicates, {gaps} missing metrics.",
                          counts.comparisons,
                          {{"older", counts.older_format},
                           {"outdated", counts.outdated},
                           {"stale", counts.stale},
                           {"lost", counts.lost},
                           {"duplicates", counts.duplicates},
                           {"gaps", counts.with_gaps}}));
}

void SavedAuditDialog::update_buttons() {
    const bool running = scanning_->isRunning();
    scan_button_->setText(running ? app::tr("Stop") : app::tr("Scan again"));
    health_save_->refresh();
    card_save_->refresh();
}

QWidget* SavedAuditDialog::report_card(QTableWidget* table, AuditReport report) {
    auto* card = new QWidget;
    auto* layout = new QVBoxLayout(card);
    const bool health = report == AuditReport::health;
    auto* save = new SaveButton(health ? app::tr("Save health report") : app::tr("Save report card"), SaveKind::data);
    save->setObjectName(health ? QStringLiteral("savedAuditHealthSave") : QStringLiteral("savedAuditCardSave"));
    save->why_not = [this] {
        return scanning_->isRunning()          ? app::tr("Wait for the scan to end.")
               : saves_.data_formats().empty() ? no_format_text()
                                               : QString();
    };
    save->describe = [this, health] {
        return quick_save_tooltip(health ? app::tr("this health report") : app::tr("this report card"),
                                  saves_.data_formats());
    };
    save->save = [this, report] { quick_save(report); };
    save->save_as = [this, report](QMenu& menu) { fill_save_menu(menu, report); };
    (health ? health_save_ : card_save_) = save;
    auto* head = new QHBoxLayout;
    head->addStretch(1);
    head->addWidget(save);
    layout->addLayout(head);
    // Context menu exposes the same Save As items as the save button dropdown.
    table->setContextMenuPolicy(Qt::CustomContextMenu);
    connect(table, &QWidget::customContextMenuRequested, this, [this, table, report](const QPoint& at) {
        if (scanned_ && !scanning_->isRunning()) {
            QMenu menu;
            fill_save_menu(menu, report);
            menu.exec(table->viewport()->mapToGlobal(at));
        }
    });
    layout->addWidget(table, 1);
    return card;
}

void SavedAuditDialog::fill_save_menu(QMenu& menu, AuditReport report) {
    // Current report first, then both reports; JSON before CSV to match Settings order.
    const bool health = report == AuditReport::health;
    const std::pair<QString, AuditReport> items[] = {
        {health ? app::tr("Health Report as JSON...") : app::tr("Report Card as JSON..."), report},
        {health ? app::tr("Health Report as CSV...") : app::tr("Report Card as CSV..."), report},
        {app::tr("Both reports as JSON..."), AuditReport::both},
        {app::tr("Both reports as CSV..."), AuditReport::both},
    };
    for (int index = 0; index < 4; ++index) {
        if (index == 2) {
            menu.addSeparator();
        }
        const AuditReport which = items[index].second;
        connect(menu.addAction(items[index].first), &QAction::triggered, this,
                [this, which, format = std::string(index % 2 == 0 ? "json" : "csv")] { save_as(which, format); });
    }
}

void SavedAuditDialog::quick_save(AuditReport report) {
    // Snapshot the audit now and serialize off the UI thread (large libraries can be slow).
    const auto audit = std::make_shared<const SavedAudit>(audit_);
    std::vector<QuickFile> files;
    for (const std::string& format : saves_.data_formats()) {
        files.push_back({suggested_file_name(report_stem(report), QStringLiteral(".") + qt_text(format)),
                         [audit, report, format](const QString& path) {
                             return write_export_file(path, report_text(*audit, report, format));
                         }});
    }
    saves_.save_in_export_folder(std::move(files), report_);
}

void SavedAuditDialog::save_as(AuditReport report, const std::string& format) {
    const bool json = format == "json";
    const QString path = dialogs_.save_file(app::tr("Save reports"),
                                            suggested_file_name(report_stem(report), json ? ".json" : ".csv"),
                                            json ? app::tr("JSON file (*.json)") : app::tr("CSV file (*.csv)"));
    if (path.isEmpty()) {
        return;
    }
    // Serialize and write off the UI thread when a background writer is configured.
    std::function<ExportOutcome()> write = [path, audit = std::make_shared<const SavedAudit>(audit_), report,
                                            format] {
        return app::save_as(path, [&](const QString& out) {
            return write_export_file(out, report_text(*audit, report, format));
        });
    };
    const ExportReport done = [done = report_](const ExportOutcome& outcome) { report_to(done, outcome); };
    if (saves_.background) {
        saves_.background(std::move(write), done);
    } else {
        done(write());
    }
}

}  // namespace vml::app
