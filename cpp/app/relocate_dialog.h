// Saved Results' "Relocate files...": the saved paths of files that moved,
// or are reached another way (a drive that became a share), rewritten from
// one folder to another (saved_relocation.h). A preview first: each saved
// result with a file under the old folder, the file at its new path checked
// to be the one scored; only those found the same can be ticked, and only
// those ticked are rewritten. `vml-cli saved relocate FROM TO` does the same.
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
    // `base`: the saved results' folder. `suggested`: folders to offer as the
    // old one (those whose references are not found, most first). `locked`:
    // whether a run uses a saved result now (left as it is). `choose_folder`:
    // the folder picker (Dialogs').
    RelocateDialog(QWidget* parent, std::filesystem::path base, const QStringList& suggested,
                   std::function<bool(const std::filesystem::path&)> locked,
                   std::function<QString(const QString&, const QString&)> choose_folder);
    ~RelocateDialog() override;

    // How many saved results were rewritten (0 until Rewrite paths).
    int rewritten() const { return rewritten_; }

    // For tests: the plan shown, and which rows are ticked.
    const std::vector<PlannedRelocation>& plan() const { return plan_; }
    std::vector<bool> ticked() const;
    void preview();
    void rewrite();

    // Not while Rewrite paths runs (Close, Escape or the title bar's X):
    // closed then, the dialog would say 0 rewritten, and Saved Results would
    // not refresh to the new paths.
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
    CancelToken preview_cancel_;  // stops the preview, and a whole stream being read for it
    // How far the preview, then the rewriting, is: files checked or results
    // rewritten, of how many (0: not known yet).
    std::shared_ptr<std::atomic<int>> done_ = std::make_shared<std::atomic<int>>(0);
    std::shared_ptr<std::atomic<int>> total_ = std::make_shared<std::atomic<int>>(0);
    std::vector<PlannedRelocation> plan_;
    int rewritten_ = 0;
    int locked_out_ = 0;  // of those ticked, how many a run had taken by Rewrite paths
};

}  // namespace vml::app
