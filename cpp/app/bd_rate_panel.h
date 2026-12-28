// BD-rate tab: compares test vs. anchor encoder bitrates at equal quality (negative = bitrate
// saved, positive = bitrate cost) per sequence and metric, with mean/median summaries and
// rate-distortion curves. Inputs come from session runs or CLI-compatible CSV/JSON files
// (computed via vml/bd_rate_report.h).
#pragma once

#include <QLabel>
#include <QString>
#include <QStringList>
#include <QTableWidget>
#include <QWidget>

#include <filesystem>
#include <functional>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "export_indicator.h"
#include "quick_save.h"
#include "dialogs.h"
#include "graph_panel.h"
#include "vml/bd_rate_report.h"
#include "vml/metrics.h"

class QComboBox;
class QGroupBox;
class QLabel;
class QLineEdit;
class QPushButton;
class QTableWidget;
class QVBoxLayout;

namespace vml::app {

class RateCurveChart;
class TextPanel;

class BdRatePanel : public QWidget {
    Q_OBJECT

public:
    // `runs` supplies the session's scored comparisons when adding videos; `exports` handles saves.
    BdRatePanel(std::function<std::vector<GraphPanel::Run>()> runs, PanelExports& exports, QWidget* parent = nullptr);

    // Reapplies active theme colours to the results table and chart.
    void refresh_theme();
    // Recalculates results table height from current header/row metrics (MainWindow::fit_to_style).
    void fit_to_style();
    // Refreshes added session videos with their latest scores. Removed session rows keep their
    // previously captured scores (users often clear the Videos tab between anchor and test runs).
    void bring_videos_up_to_date();
    // Updates the Add videos button state when session runs change (deferred while tab is hidden).
    void scored_videos_changed();

    // Dialog hooks (overridden in tests).
    Dialogs dialogs;
    // Popup checklist anchored under `anchor` for picking scored videos; invokes `add` with chosen indices.
    using ChooseVideos = std::function<void(QWidget* anchor, const QStringList& items,
                                            std::function<void(const std::vector<int>&)> add)>;
    ChooseVideos choose_videos;
    // Copies text to the clipboard (overridden in tests).
    std::function<void(const QString& text)> copy_text;

    // State and widgets for one side (Anchor or Test).
    struct Side {
        QGroupBox* box = nullptr;
        QLineEdit* name_edit = nullptr;
        QLabel* count_label = nullptr;
        QTableWidget* sequences = nullptr;
        // Overlay shown inside `sequences` when empty ("Nothing scored yet").
        QWidget* empty_note = nullptr;
        QPushButton* add_videos_button = nullptr;
        QPushButton* import_button = nullptr;
        QPushButton* clear_button = nullptr;
        // Single-line note below the buttons listing excluded/removed videos (full list in tooltip).
        QLabel* note = nullptr;
        // Tracks a session video so re-scored runs can be matched and duplicate takes rejected.
        struct ScoredVideo {
            std::filesystem::path file;       // Row path (used to follow re-scored rows)
            std::filesystem::path decoded;    // Underlying decoded file (prevents duplicate takes at one bitrate)
            std::filesystem::path reference;  // Reference video path
        };
        // One input source: a CSV/JSON file ("file:<path>") or a scored video ("video:<id>").
        // Re-adding the same key replaces the existing entry.
        struct Source {
            QString key;
            RateTable table;
            std::optional<ScoredVideo> video;  // std::nullopt for imported files
        };
        std::vector<Source> sources;
    };
    Side anchor;
    Side test;
    QComboBox* group_combo = nullptr;
    QPushButton* warnings_button = nullptr;
    QPushButton* copy_button = nullptr;
    SaveButton* table_save = nullptr;
    SaveButton* chart_save = nullptr;
    QLabel* heading_label = nullptr;
    QTableWidget* results = nullptr;
    QComboBox* metric_combo = nullptr;
    QLabel* sequence_label = nullptr;
    RateCurveChart* chart = nullptr;

    // Imports a CSV or JSON rate file into `side`, reporting errors via `exports_`.
    void import_file(Side& side, const QString& path);
    // Current BD-rate report, or std::nullopt when none can be computed.
    const std::optional<BdRateReport>& report() const { return report_; }
    // Warnings shown by the warnings popup (report warnings plus tab warnings).
    const QStringList& warnings() const { return warnings_; }

    // Records a scored video that was excluded or removed from a side.
    struct LeftOut {
        QString video;  // File name
        RateRefusal reason = RateRefusal::none;
        bool another_take = false;  // True if the same file is already on this side under another take
    };
    // Formats the status note for `count` videos excluded (`!taken_out`) or removed (`taken_out`).
    static QString left_out_text(RateRefusal reason, long long count, bool taken_out);
    // Formats the status note for `count` videos skipped due to `another_take`.
    static QString another_take_text(long long count);

protected:
    void showEvent(QShowEvent* event) override;

private:
    QGroupBox* build_side(Side& side, const QString& title);
    void add_options_row(QVBoxLayout* root);
    void add_results(QVBoxLayout* root);
    void add_chart(QVBoxLayout* root);
    void label_metric_columns();
    void fill_metric_combo();

    void on_add_videos(Side& side);
    void refresh_add_videos(const std::vector<GraphPanel::Run>& runs);
    // Updates `side`'s scored videos from `runs`; returns true if changed and appends videos that lost bitrate.
    bool update_videos_of(Side& side, const std::vector<GraphPanel::Run>& runs, std::vector<LeftOut>& without_rate);
    void on_import(Side& side);
    void on_clear(Side& side);
    void fill_table_menu(QMenu& menu);
    void fill_chart_menu(QMenu& menu);
    void save_table_as(const std::string& format);
    void save_chart_as();
    // Base filename without extension (e.g. "slow vs fast - BD-rate") and serialized JSON/CSV text.
    QString table_stem() const;
    std::string table_text(const std::string& format) const;
    QString chart_name() const;
    void on_copy();
    void on_show_warnings();
    static void show_bitrate_note(Side& side, const std::vector<LeftOut>& videos, bool taken_out);
    void add_chosen_videos(Side& side, const std::vector<GraphPanel::Run>& runs, const std::vector<int>& chosen);
    void refresh_side_table(Side& side, const RateTable& all, const std::vector<std::string>& keys);
    void refresh_group_choices(const RateTable& anchor_table);
    void recalculate(Side* changed = nullptr);
    void on_name_changed();
    void show_heading();
    void fill_results();
    bool has_bd_rate(std::string_view key) const;
    // True once at least one metric has a BD-rate, allowing unscored columns to be hidden.
    bool leaves_out_unscored() const;
    // True if `metric`'s column should be hidden and excluded from markdown copy.
    bool hides_column(const MetricDefinition& metric, bool leave_out) const;
    void hide_unscored_columns();
    void on_results_row(int row);
    void refresh_chart();

    QString side_name(const Side& side) const;
    static RateTable merged(const Side& side);

    std::function<std::vector<GraphPanel::Run>()> runs_;
    PanelExports& exports_;
    std::optional<BdRateReport> report_;
    QStringList warnings_;
    TextPanel* warnings_panel_ = nullptr;  // Created lazily on first click
    std::optional<std::string> chosen_sequence_;
    std::map<int, std::string> sequence_rows_;  // Table row index -> sequence name
    bool filling_ = false;  // Guards selection handler while fill_results() updates the table
};

}  // namespace vml::app
