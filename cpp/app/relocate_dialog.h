// "Relocate files..." dialog for Saved Results (GUI equivalent of `vml-cli saved relocate`).
// Previews saved comparisons under an old folder, verifies moved files at the
// new folder match the scored files, and rewrites paths for checked rows.
#pragma once

#include <QFutureWatcher>
#include <QString>
#include <QStringList>

#include <atomic>
#include <filesystem>
#include <functional>
#include <memory>
#include <vector>

#include "app_dialog.h"
#include "vml/saved_relocation.h"

class QComboBox;
class QLabel;
class QLineEdit;
class QPushButton;
class QTableWidget;

namespace vml::app {

class RelocateDialog : public AppDialog {
public:
    // `base`: saved-results directory; `suggested`: missing reference folders;
    // `locked`: returns true if an active run is using a saved folder.
    RelocateDialog(QWidget* parent, std::filesystem::path base, const QStringList& suggested,
                   std::function<bool(const std::filesystem::path&)> locked,
                   std::function<QString(const QString&, const QString&)> choose_folder);
    ~RelocateDialog() override;

    int rewritten() const { return rewritten_; }

    const std::vector<PlannedRelocation>& plan() const { return plan_; }
    std::vector<bool> ticked() const;
    void preview();
    void rewrite();

    // Block closing while `writing_` is active so rewritten_ and Saved Results stay consistent.
    void reject() override;

private:
    void show_plan();
    void update_buttons();
    void stop_preview();

    std::filesystem::path base_;
    std::function<bool(const std::filesystem::path&)> locked_;
    QComboBox* from_ = nullptr;
    QLineEdit* to_ = nullptr;
    QPushButton* preview_button_ = nullptr;
    QLabel* status_ = nullptr;
    QTableWidget* table_ = nullptr;
    QPushButton* rewrite_button_ = nullptr;
    QPushButton* close_button_ = nullptr;
    QFutureWatcher<std::vector<PlannedRelocation>>* planning_ = nullptr;
    QFutureWatcher<std::vector<RelocationResult>>* writing_ = nullptr;
    CancelToken preview_cancel_;
    // Shared atomic progress counters for background preview and rewrite tasks.
    std::shared_ptr<std::atomic<int>> done_ = std::make_shared<std::atomic<int>>(0);
    std::shared_ptr<std::atomic<int>> total_ = std::make_shared<std::atomic<int>>(0);
    std::vector<PlannedRelocation> plan_;
    int rewritten_ = 0;
    int locked_out_ = 0;  // Checked rows skipped because a run locked them before rewrite().
};

}  // namespace vml::app
