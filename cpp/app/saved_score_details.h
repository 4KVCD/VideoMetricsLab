// Saved Results details popup (opened by the ⓘ button): lists every saved score file
// for the selected comparison with configurable statistics and provenance columns
// (Settings::saved_details_columns), allowing the user to pick which version is active.
#pragma once

#include <QString>

#include <filesystem>
#include <functional>
#include <optional>
#include <string>
#include <vector>

#include "popup_panel.h"
#include "vml/stats.h"

class QLabel;

namespace vml::app {
class SaveButton;
}
class QTableWidget;

namespace vml::app {

// Returns the canonical list of optional column keys shown after Metric and Score
// (statistics, score bands, provenance, and save time).
const std::vector<std::string>& saved_details_column_keys();
// Localized header label and tooltip for a details column key.
QString saved_details_heading(const std::string& key);
QString saved_details_tip(const std::string& key);

// One saved score file row displayed in SavedScoresPanel.
struct SavedScoreRow {
    std::string key;
    std::filesystem::path file;
    QString score;                     // Aggregate score formatted like Metric Graphs
    std::optional<ScoreStats> stats;   // Per-frame/per-second stats (nullopt if unreadable)
    QString saved;                     // Formatted save timestamp
    QString device;                    // "GPU" or "CPU"
    QString made;                      // Implementation name and version
    QString model;                     // VMAF model or CVVDP display preset; empty if none
    QString note;                      // Reason unusable (e.g. "out of date..."); empty if usable
    bool used = false;                 // True for the version used by Open and exports
    int versions = 1;                  // Total saved score files for this metric key
};

class SavedScoresPanel : public PopupPanel {
    Q_OBJECT

public:
    // `title` is the comparison label; `columns` are Settings keys filtered and ordered
    // by saved_details_column_keys().
    SavedScoresPanel(const QString& title, std::vector<SavedScoreRow> rows, const std::vector<std::string>& columns,
                     QWidget* parent = nullptr);

    // Callback invoked when the user clicks an alternate saved version to make it active.
    std::function<void(const std::string& key, const std::filesystem::path& file)> picked;

    // Top-right SaveButton configured by the host (SavedResultsPanel::open_details).
    SaveButton* save_button() const { return save_button_; }

    // Positions the popup below `anchor`, clamped to the available screen geometry, and shows it.
    void show_under(QWidget* anchor);

    // Test accessors.
    QTableWidget* table() const { return table_; }
    const std::vector<SavedScoreRow>& rows() const { return rows_; }

signals:
    // Emitted when the user clicks the "Choose columns..." link to open Settings > Saved Results.
    void settings_requested();

private:
    void pick(int row);
    void show_used();

    std::vector<SavedScoreRow> rows_;
    QTableWidget* table_ = nullptr;
    int used_column_ = -1;  // Index of the "Used" indicator column when any metric has >1 version, else -1
    SaveButton* save_button_ = nullptr;
};

}  // namespace vml::app
