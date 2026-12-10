// The BD-rate tab: how much bitrate a test encoder saves (negative) or costs
// (positive) against an anchor for the same score, for each sequence and
// each metric that has one, with their mean and median; and one sequence's
// rate curves. Each side's encodes come from scored videos (the session's
// runs, as Metric Graphs lists them) or CSV files in the command line's
// bdrate format; the numbers are the command line's (vml/bd_rate_report.h).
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
    // `runs`: the session's scored comparisons, asked for when videos are
    // added.
    // `exports`: what its exports ask of the window (panel_exports.h).
    BdRatePanel(std::function<std::vector<GraphPanel::Run>()> runs, PanelExports& exports, QWidget* parent = nullptr);

    // The results table's colours again, for the theme now in use.
    void refresh_theme();
    // The results table's height again, from its heading's and rows' heights
    // now (MainWindow::fit_to_style).
    void fit_to_style();
    // The scored videos added take the scores of their lines as they are now:
    // a line scored again has others. A video no longer listed keeps those it
    // had, which are still its: a list is often cleared between the anchor's
    // videos and the test's.
    void bring_videos_up_to_date();
    // The session's scored videos changed (a run finished, a line went):
    // Add videos greyed while there are none (issue #239). Hidden, the
    // panel leaves this for when it is shown.
    void scored_videos_changed();

    // Its questions and messages; the tests answer them.
    Dialogs dialogs;
    // Asks which of `items` (the scored videos) to add, in a panel under
    // `anchor` (the side's Add videos), as Add/remove metrics asks: `add` is
    // given their places in the list once they are chosen, and is not called
    // where none are (the panel closed).
    using ChooseVideos = std::function<void(QWidget* anchor, const QStringList& items,
                                            const std::function<void(const std::vector<int>&)>& add)>;
    ChooseVideos choose_videos;
    // Puts text on the clipboard.
    std::function<void(const QString& text)> copy_text;

    // One encoder: the anchor or the test.
    struct Side {
        QGroupBox* box = nullptr;
        QLineEdit* name_edit = nullptr;
        QLabel* count_label = nullptr;
        QTableWidget* sequences = nullptr;
        // In the sequences table while it has none: "Nothing scored yet",
        // and the ways to fill it (issue #239).
        QWidget* empty_note = nullptr;
        QPushButton* add_videos_button = nullptr;
        QPushButton* import_button = nullptr;
        QPushButton* clear_button = nullptr;
        // Under its buttons: the scored videos last left out or taken out
        // for want of a bitrate that goes with their scores, and why
        // (left_out_text); each reason with its videos' names in its
        // tooltip. Empty when none.
        QLabel* note = nullptr;
        // Its encodes by where they came from: a CSV or JSON file ("file:"
        // and its path) or a scored video ("video:" and its line's identity). Adding
        // one again replaces it.
        std::vector<std::pair<QString, RateTable>> sources;
        // Its scored videos whose bitrate is the whole file's, soundtrack
        // included (VideoInfo::bit_rate_whole_file), by source key.
        std::map<QString, QString> whole_file_rates;
        // Its scored videos' files, by source key: a line scored again has
        // another identity, and the video follows it (update_videos_of).
        std::map<QString, std::filesystem::path> video_files;
        // Its scored videos' takes, by source key: the file each decodes (a
        // film grain twin's, a "Test both" companion's and another display's
        // row's is the video's own) and its reference. A file is one take on
        // a side: two at one bitrate would make its curve wrong.
        std::map<QString, std::pair<std::filesystem::path, std::filesystem::path>> video_takes;
    };
    Side anchor;
    Side test;
    QComboBox* group_combo = nullptr;
    QPushButton* warnings_button = nullptr;
    QPushButton* copy_button = nullptr;
    // The save buttons of the table's card and the chart's (issue #224).
    SaveButton* table_save = nullptr;
    SaveButton* chart_save = nullptr;
    QLabel* heading_label = nullptr;
    QTableWidget* results = nullptr;
    QComboBox* metric_combo = nullptr;
    QLabel* sequence_label = nullptr;
    RateCurveChart* chart = nullptr;

    // Adds a CSV or JSON file's encodes to `side` (read_rate_file); says
    // why not where it cannot.
    void import_file(Side& side, const QString& path);
    // The report shown; none while there is none to show.
    const std::optional<BdRateReport>& report() const { return report_; }
    // The warnings the warnings button lists: the report's and the tab's own.
    const QStringList& warnings() const { return warnings_; }

    // A scored video left out of a side, or taken out of it, and why.
    struct LeftOut {
        QString video;  // its file name
        RateRefusal reason = RateRefusal::none;
        // Not added: its file is on the side already, scored another way
        // (Side::video_takes); `reason` none.
        bool another_take = false;
    };
    // The note's sentence for `count` videos left out (or `taken_out`) for
    // `reason`: rate_refusal_reason's words, as the command line says them.
    static QString left_out_text(RateRefusal reason, long long count, bool taken_out);
    // The same for `count` videos not added as LeftOut::another_take.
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
    // Both sides' Add videos enabled where `runs` has a video, greyed with
    // why where not.
    void refresh_add_videos(const std::vector<GraphPanel::Run>& runs);
    // bring_videos_up_to_date for a side: whether anything changed, and the
    // videos whose scores no longer have a bitrate, which leave.
    bool update_videos_of(Side& side, const std::vector<GraphPanel::Run>& runs, std::vector<LeftOut>& without_rate);
    void on_import(Side& side);
    void on_clear(Side& side);
    // The table as JSON or CSV, the chart as PNG: where the user says
    // (Save as...), or in the export folder at one click.
    void on_export(const std::string& format);
    void on_export_chart();
    void save_table();
    void save_chart();
    void fill_table_menu(QMenu& menu);
    void fill_chart_menu(QMenu& menu);
    // The table's file name, without extension ("slow vs fast - BD-rate"),
    // and the text of its file in `format` ("json" or "csv").
    QString table_stem() const;
    std::string table_text(const std::string& format) const;
    QString chart_name() const;
    void on_copy();
    void on_show_warnings();
    // `side`'s note: `videos` left out or taken out (`taken_out`), or none.
    static void show_bitrate_note(Side& side, const std::vector<LeftOut>& videos, bool taken_out);
    // Add videos' second half: the chosen of `runs` into `side`.
    void add_chosen_videos(Side& side, const std::vector<GraphPanel::Run>& runs, const std::vector<int>& chosen);
    // A side's sources changed: its table, the group choices and the report.
    void side_changed(Side& side);
    void refresh_side_table(Side& side);
    void refresh_group_choices();
    // The report worked out again and shown.
    void recalculate();
    void on_name_changed();
    void show_heading();  // of the report shown
    void fill_results();
    // Whether a sequence of the report shown has a BD-rate for `key`.
    bool has_bd_rate(std::string_view key) const;
    // Whether the metrics no sequence has a BD-rate for are left out of the
    // table and its copy: once some metric has one (with none, the main
    // columns stay, their n/a saying why).
    bool leaves_out_unscored() const;
    // Whether `metric`'s column is hidden, and left out of the copy: no
    // sequence has its BD-rate and `leave_out` (leaves_out_unscored), or it
    // is a plane's.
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
    TextPanel* warnings_panel_ = nullptr;  // the warnings button's, made when first opened
    // The sequence the chart shows, by name; none for no sequence row chosen.
    std::optional<std::string> chosen_sequence_;
    // The rows of the results table that are sequences, by row: their names.
    std::map<int, std::string> sequence_rows_;
    bool filling_ = false;  // while fill_results sets the table's selection
};

}  // namespace vml::app
