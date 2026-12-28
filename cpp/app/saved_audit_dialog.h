// "Reports..." dialog for Saved Results: runs a read-only background audit (saved_audit.h)
// and displays two sortable tables — Health Report (file state, older formats, outdated scores,
// duplicates, provenance, rescore ETA) and Report Card (scores, VMAF worst 1%, weak segments,
// missing metrics, fill ETA) — with quick-save and JSON/CSV Save As actions.
// Matches the reports produced by `vml-cli saved audit`.
#pragma once

#include <QFutureWatcher>

#include <atomic>
#include <memory>
#include <string>
#include <vector>

#include "app_dialog.h"
#include "quick_save.h"
#include "vml/cancel.h"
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
    // Starts the background audit immediately on `list` using snapshots of `settings` and `segments`.
    SavedAuditDialog(QWidget* parent, std::vector<SavedComparison> list, const Settings& settings,
                     SegmentRules segments, const Dialogs& dialogs, QuickSaves saves, ExportReport report);
    ~SavedAuditDialog() override;

    // Test accessors: block for the background scan and inspect the audit data and widgets.
    void wait_for_scan();
    const SavedAudit& audit() const { return audit_; }
    QTableWidget* health_table() const { return health_; }
    QTableWidget* card_table() const { return card_; }
    QLabel* summary() const { return summary_; }
    // Returns the SaveButton for the Health Report or Report Card tab.
    SaveButton* save_button(AuditReport report) const {
        return report == AuditReport::health ? health_save_ : card_save_;
    }
    // Sets the target metric list used to compute the Report Card's Missing column.
    void set_wanted(const std::vector<std::string>& keys);

private:
    struct Scan {
        SavedAudit audit;
        SpeedHistory speeds;
        MachineFacts machine;
    };
    void scan();
    void show_audit();
    void fill_health();
    void fill_card();
    void show_summary();
    void update_buttons();
    void fill_wanted_menu();
    void update_gaps();
    // Wraps `table` with a top-right SaveButton for `report`.
    QWidget* report_card(QTableWidget* table, AuditReport report);
    // Quick-saves `report` in configured formats, or prompts Save As for `format` ("json"/"csv").
    void quick_save(AuditReport report);
    void save_as(AuditReport report, const std::string& format);
    void fill_save_menu(QMenu& menu, AuditReport report);
    AuditOptions options() const;

    std::shared_ptr<const std::vector<SavedComparison>> list_;
    std::shared_ptr<const Settings> settings_;  // Shared with the background scan thread
    SegmentRules segments_;
    const Dialogs& dialogs_;
    QuickSaves saves_;
    ExportReport report_;
    std::vector<std::string> wanted_;
    SpeedHistory speeds_;
    MachineFacts machine_;  // Machine snapshot used for time estimates during the last scan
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
    CancelToken cancel_;  // Cancels the in-flight scan
    std::shared_ptr<std::atomic<int>> done_ = std::make_shared<std::atomic<int>>(0);
};

}  // namespace vml::app
