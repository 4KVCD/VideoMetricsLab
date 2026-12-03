// Saved Results' "Reports...": one read of the saved results (saved_audit.h)
// on a thread of its own, with its progress and Stop, shown as two sortable
// tables: the Health Report (files there, stale or lost; older formats and
// scores that would be calculated again; duplicates; how each was scored;
// the time to score it again) and the Report Card (each metric's score, VMAF's
// worst 1 %, weak segments, the metrics missing against those wanted and the
// time to score them). Each report's card has its save button (Save health
// report, Save report card: the Quick saves' formats), its Save as... that
// report or both as JSON or CSV (docs/ARCHITECTURE.md, "Exports"). The scan
// only reads (the list the tab shows, and each score file once): it may run
// while metrics are calculated, and never holds the index's lock. `vml-cli
// saved audit` gives the same reports.
#pragma once

#include <QFutureWatcher>
#include <QString>

#include <atomic>
#include <memory>
#include <string>
#include <vector>

#include "app_dialog.h"
#include "quick_save.h"
#include "vml/saved_audit.h"
#include "vml/settings.h"
#include "vml/speed_history.h"

class QLabel;
class QPushButton;
class QTabWidget;
class QTableWidget;

namespace vml::app {

struct Dialogs;

class SavedAuditDialog : public AppDialog {
public:
    // `list`: the comparisons Saved Results lists; `settings`: the window's
    // (copied: the rule picking each metric's score, the metrics wanted at
    // first, where each metric would run); `segments`: the weak segment
    // rules the tab uses; `saves` and `report`: the window's quick saves
    // and where a save says how it went (its indicator). The scan starts at once.
    SavedAuditDialog(QWidget* parent, std::vector<SavedComparison> list, const Settings& settings,
                     SegmentRules segments, const Dialogs& dialogs, QuickSaves saves, ExportReport report);
    ~SavedAuditDialog() override;

    // For tests: waits for the scan, and the tables and what they were made from.
    void wait_for_scan();
    const SavedAudit& audit() const { return audit_; }
    QTableWidget* health_table() const { return health_; }
    QTableWidget* card_table() const { return card_; }
    QLabel* summary() const { return summary_; }
    // The save button of the Health Report's card (health) or the Report Card's.
    SaveButton* save_button(AuditReport report) const {
        return report == AuditReport::health ? health_save_ : card_save_;
    }
    // The metrics the Card's Missing is against (the Settings' defaults at first).
    void set_wanted(const std::vector<std::string>& keys);

private:
    struct Scan {
        SavedAudit audit;
        SpeedHistory speeds;
        MachineFacts machine;
    };
    void scan();
    void stop();
    void show_audit();
    void fill_health();
    void fill_card();
    void show_summary();
    void update_buttons();
    void fill_wanted_menu();
    // A report's card: its save button at its top right, over its table.
    QWidget* report_card(QTableWidget* table, AuditReport report);
    // `report` (or both) saved at one click in the quick saves' formats, or as
    // `format` ("json", "csv") with the Save dialog.
    void quick_save(AuditReport report);
    void save_as(AuditReport report, const std::string& format);
    void fill_save_menu(QMenu& menu, AuditReport report);
    AuditOptions options() const;

    std::vector<SavedComparison> list_;
    std::shared_ptr<const Settings> settings_;  // the background scan's too
    SegmentRules segments_;
    const Dialogs& dialogs_;
    QuickSaves saves_;
    ExportReport report_;
    std::vector<std::string> wanted_;
    SpeedHistory speeds_;
    MachineFacts machine_;  // the scan's: what its estimates were made for
    SavedAudit audit_;
    bool scanned_ = false;

    QLabel* status_ = nullptr;
    QPushButton* scan_button_ = nullptr;
    QPushButton* wanted_button_ = nullptr;
    QTabWidget* tabs_ = nullptr;
    QTableWidget* health_ = nullptr;
    QTableWidget* card_ = nullptr;
    QLabel* summary_ = nullptr;
    SaveButton* health_save_ = nullptr;
    SaveButton* card_save_ = nullptr;
    QFutureWatcher<Scan>* scanning_ = nullptr;
    std::shared_ptr<std::atomic<bool>> stopped_;
    std::shared_ptr<std::atomic<int>> done_ = std::make_shared<std::atomic<int>>(0);
};

}  // namespace vml::app
