// Settings > Storage page: export folder, exported graph colors, export item/format
// defaults, quick saves, after-run auto-exports, extra video scans, and log actions.
#include "dialogs.h"
#include "settings_panel.h"

#include <QApplication>
#include <QCheckBox>
#include <QClipboard>
#include <QColor>
#include <QComboBox>
#include <QDateTime>
#include <QFormLayout>
#include <QGroupBox>
#include <QHBoxLayout>
#include <QIcon>
#include <QLabel>
#include <QLineEdit>
#include <QPainter>
#include <QPixmap>
#include <QPushButton>
#include <QSignalBlocker>
#include <QStyle>
#include <QVBoxLayout>

#include <exception>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "app_dialog.h"
#include "i18n.h"
#include "results_export.h"
#include "setting_controls.h"
#include "settings_panel_parts.h"
#include "theme.h"
#include "vml/app_log.h"
#include "vml/platform/system.h"
#include "window_helpers.h"

namespace vml::app {

namespace {

const app_log::Logger logger("vml.settings_panel");

}  // namespace

using settings_parts::open_folder;
using settings_parts::text_of;

QGroupBox* SettingsPanel::build_storage_box() {
    auto* storage_box = new QGroupBox(app::tr("Storage"));
    auto* storage_form = new QFormLayout(storage_box);
    export_edit = new QLineEdit(export_folder_in_use(settings_.export_dir));  // Resolved active export folder
    const FolderRow exports =
        folder_row(export_edit, app::tr("blank = Documents"), app::tr("Where should exports be written?"));
    storage_form->addRow(app::tr("Export folder:"), exports.row);

    // Color theme and optional background/text overrides for exported PNG graphs.
    const QString colors_tip =
        app::tr("Colors used for exported PNG graphs (Metric Graphs, Bitrate Viewer, Worst Frames, and BD-rate). "
                "Custom Background or Text colors override the selected theme; use Reset color in the picker to "
                "revert. Line styles follow Settings > Appearance > Graphs.");
    export_graph_theme = combo(&Settings::export_graph_theme,
                               {{app::tr("Same as the window"), "window"}, {app::tr("Light"), "light"},
                                {app::tr("Dark"), "dark"}});
    export_graph_theme->setSizeAdjustPolicy(QComboBox::AdjustToContents);
    export_graph_theme->setSizePolicy(QSizePolicy::Fixed, QSizePolicy::Fixed);
    export_graph_theme->setToolTip(colors_tip);
    export_background_button = new QPushButton;
    export_background_button->setToolTip(colors_tip);
    connect(export_background_button, &QPushButton::clicked, this, [this] {
        choose_export_color(export_background_button, app::tr("Exported graphs' background"));
    });
    export_text_button = new QPushButton;
    export_text_button->setToolTip(colors_tip);
    connect(export_text_button, &QPushButton::clicked, this,
            [this] { choose_export_color(export_text_button, app::tr("Exported graphs' text")); });
    auto* export_colors_row = new QHBoxLayout;
    export_colors_row->addWidget(export_graph_theme);
    export_colors_row->addWidget(export_background_button);
    export_colors_row->addWidget(export_text_button);
    export_colors_row->addStretch(1);
    storage_form->addRow(app::tr("Exported graphs:"), export_colors_row);
    show_export_colors();

    storage_form->addRow(app::tr("Exports include:"), build_export_choices());
    storage_form->addRow(app::tr("Quick saves:"), build_quick_save_choices());
    storage_form->addRow(app::tr("After each run:"), build_after_run_export());

    // Session log folder, Open, Copy log, and Export log controls.
    log_label = new QLabel(text_of(app_log::log_dir()));
    log_label->setTextInteractionFlags(Qt::TextSelectableByMouse);
    log_label->setToolTip(
        app::tr("Records setup details, run steps, and full error messages for each session. "
                "Include these files when reporting a bug."));
    auto* open_logs = new QPushButton(app::tr("Open"));
    connect(open_logs, &QPushButton::clicked, this, [] { open_folder(app_log::log_dir()); });
    auto* export_log_button = new QPushButton(app::tr("Export log"));
    export_log_button->setToolTip(
        app::tr("Saves all log files into a single ZIP archive for bug reports."));
    connect(export_log_button, &QPushButton::clicked, this, [this] { on_export_log(); });
    auto* copy_log_button = new QPushButton(app::tr("Copy log"));
    copy_log_button->setToolTip(app::tr("Copies the most recent scoring session log to the clipboard."));
    connect(copy_log_button, &QPushButton::clicked, this, [this] { on_copy_log(); });
    auto* log_row = new QHBoxLayout;
    log_row->addWidget(log_label, 1);
    log_row->addWidget(open_logs);
    log_row->addWidget(copy_log_button);
    log_row->addWidget(export_log_button);
    storage_form->addRow(app::tr("Log files:"), log_row);
    return storage_box;
}

QGroupBox* SettingsPanel::build_reading_videos_box() {
    // Options that perform extra video reads beyond normal scoring, each paired with a
    // muted explanation of its benefit and time/storage cost.
    auto* box = new QGroupBox(app::tr("Extra video scans"));
    auto* layout = new QVBoxLayout(box);
    layout->addWidget(muted_note(app::tr("These options read additional data from video files beyond normal scoring. "
                                         "For long films or network drives, this can take several minutes.")));
    // Helper to pair a checkbox with an indented muted description (optionally nested under a parent option).
    const int text_indent = style()->pixelMetric(QStyle::PM_IndicatorWidth, nullptr, this) +
                            style()->pixelMetric(QStyle::PM_CheckBoxLabelSpacing, nullptr, this);
    const auto add_choice = [this, layout, text_indent](QCheckBox* check, bool Settings::*setting, const QString& tip,
                                                        const QString& line, bool indent) {
        // Convert to rich text so Qt wraps long tooltips.
        check->setToolTip(Qt::convertFromPlainText(tip, Qt::WhiteSpaceNormal));
        bind(check, setting);
        auto* muted = new QLabel(line);
        muted->setWordWrap(true);
        // Top-align wrapped text rather than centering vertically.
        muted->setAlignment(Qt::AlignLeft | Qt::AlignTop);
        // Dim the description along with its checkbox when disabled.
        theme::style(muted, "QLabel {{ color: {muted}; }} QLabel:disabled {{ color: {dimmed}; }}");
        muted->setContentsMargins(text_indent, 0, 0, 0);
        auto* column = new QVBoxLayout;
        column->setContentsMargins(indent ? text_indent : 0, 0, 0, 0);
        column->setSpacing(2);
        column->addWidget(check);
        column->addWidget(muted);
        layout->addSpacing(6);
        layout->addLayout(column);
        return muted;
    };

    check_frame_counts = new QCheckBox(app::tr("Confirm \"may be out of sync\" warnings by counting frames"));
    add_choice(check_frame_counts, &Settings::check_frame_counts,
               app::tr("If an encoder drops or duplicates frames, every frame after that point is compared against "
                       "the wrong reference frame, invalidating later scores.\n\n"
                       "VideoMetricsLab checks frame counts stored in MP4 and mkvmerge MKV headers, but files created "
                       "by FFmpeg or HandBrake usually omit them.\n\n"
                       "When enabled, files without stored frame counts are scanned from start to finish after scoring "
                       "to confirm whether they are out of sync or a false alarm. This can add several minutes per "
                       "film over a network drive. Takes effect on the next run."),
               app::tr("Verifies \"may be out of sync\" warnings by scanning the video from start to finish after "
                       "scoring when the container does not store a frame count (such as FFmpeg or HandBrake files). "
                       "Takes seconds for short clips, or a few minutes for a full film (longer over a network). "
                       "Uses no extra disk space."),
               false);

    align_by_content = new QCheckBox(app::tr("Align test videos to the reference by content"));
    add_choice(align_by_content, &Settings::align_by_content,
               app::tr("When a test video has a different duration from the reference, VideoMetricsLab searches the "
                       "reference for matching frames. If the videos match from the start or at a constant offset, "
                       "the overlapping portion is scored automatically. Otherwise, the video is skipped and the "
                       "reason (such as dropped frames or no match) is shown.\n\n"
                       "Alignment runs once per pair and is cached with saved results. Raw streams (.264, .265) "
                       "cannot be aligned yet. When disabled, mismatched videos require a manual range."),
               app::tr("Automatically finds the matching portion when a test video is shorter or longer than the "
                       "reference (e.g., a trimmed encode or different release). Samples a few short segments per "
                       "pair (a few seconds, ~3 KB cached). Videos that cannot be seeked directly require the option "
                       "below."),
               false);

    align_whole_video = new QCheckBox(app::tr("Allow full-file decode for alignment"));
    QLabel* whole_line = add_choice(
        align_whole_video, &Settings::align_whole_video,
        app::tr("H.264, HEVC, and VVC videos also decode from the start when film grain synthesis is active or "
                "timestamps are missing.\n\n"
                "On a network drive, transfer speed limits reading before decoding (at 1 Gb/s, ~110 MB/s, or ~8 min "
                "for a 50 GB UHD remux).\n\n"
                "Previously aligned pairs are loaded from saved results without re-reading the videos."),
        app::tr("Allows content alignment on videos that cannot be seeked directly (such as MPEG-2, VC-1, or VP9; "
                "only H.264, HEVC, VVC, and AV1 in MKV/MP4 support direct seeking) by decoding from the start. "
                "For a 2-hour film, this takes ~2–10 min at 1080p or ~10–40 min at 2160p (longer over a network). "
                "When disabled, these pairs require a manual range or start offset."),
        true);
    // Whole-video alignment only applies when content alignment is enabled.
    const auto follow_align = [this, whole_line] {
        align_whole_video->setEnabled(align_by_content->isChecked());
        whole_line->setEnabled(align_by_content->isChecked());
    };
    connect(align_by_content, &QCheckBox::toggled, this, follow_align);
    follow_align();

    recognise_remuxes = new QCheckBox(app::tr("Recognize scored test videos even after they're remuxed"));
    add_choice(recognise_remuxes, &Settings::recognise_test_remuxes,
               app::tr("Keeps saved scores when a video is remuxed (e.g., raw stream to MKV, or MKV to MP4) by "
                       "matching its video stream rather than its file.\n\n"
                       "After scoring, each video is read once in the background to fingerprint its stream (a few "
                       "minutes for a film over a network drive). Remuxed references are recognized the same way.\n\n"
                       "When disabled, videos are matched by file only, and remuxed files are scored again."),
               app::tr("Reuses saved scores after a video is remuxed (e.g., raw stream to MKV, or MKV to MP4) by "
                       "fingerprinting its video stream in the background after scoring (< 1 KB per video; takes a "
                       "few minutes per film over a network). Only applies to videos scored while this option is on."),
               false);
    return box;
}

QWidget* SettingsPanel::build_export_choices() {
    // Item checkboxes, JSON/CSV format checkboxes, and ZIP vs loose-files selector
    // shared by context-menu exports and after-run auto-exports.
    auto* exports = new QWidget;
    auto* row = new QHBoxLayout(exports);
    row->setContentsMargins(0, 0, 0, 0);
    const std::map<std::string, QString> described{
        {"results",
         app::tr("Summary scores and statistics in the checked formats: <video> - results.json for one video, or a "
                 "combined file for multiple videos.")},
        {"frames",
         app::tr("Per-frame scores for every metric in the checked formats (<video> - frames.json). Can be large for "
                 "long videos.")},
        {"score_summary",
         app::tr("Per-metric summary statistics and run metadata (one row per metric, using the columns chosen in "
                 "Settings > Saved Results) in the checked formats (<video> - score details.json).")},
        {"graphs",
         app::tr("PNG images of every metric graph and bitrate graph (<video> - <metric>.png), plus combined graphs "
                 "when exporting multiple videos. Saved once bitrate analysis finishes.")},
        {"worst_frames",
         app::tr("Worst frames for each metric (using the dip count selected in Worst Frames: 10, 25, or 50) with "
                 "all metric scores at those frames (<video> - worst frames.json).")},
        {"weak_segments",
         app::tr("Weak segments using the profile selected in the Export panel (or the active profile from Settings "
                 "> Weak segments for automatic exports) in the checked formats. If the profile has no rules for the "
                 "scored metrics, the Worst Frames default condition is used.")},
    };
    for (const std::string& key : export_item_keys()) {
        const QString name = export_item_title(key);
        const QString& tip = described.at(key);
        auto* box = new QCheckBox(name);
        box->setToolTip(Qt::convertFromPlainText(tip, Qt::WhiteSpaceNormal));
        export_item_boxes[key] = box;
        row->addWidget(box);
    }
    bind(export_item_boxes, export_item_keys(), &Settings::export_items);
    row->addSpacing(12);
    row->addWidget(new QLabel(app::tr("In:")));
    const std::map<std::string, std::pair<QString, QString>> formats{
        {"json",
         {QStringLiteral("JSON"),
          app::tr("Exports results, per-frame scores, worst frames, and weak segments as JSON files. If neither JSON "
                  "nor CSV is checked, only PNG graphs are exported.")}},
        {"csv",
         {QStringLiteral("CSV"),
          app::tr("Exports results, per-frame scores, worst frames, and weak segments as CSV files for spreadsheets. "
                  "If neither JSON nor CSV is checked, only PNG graphs are exported.")}},
    };
    for (const std::string& key : export_format_keys()) {
        const auto& [name, tip] = formats.at(key);
        auto* box = new QCheckBox(name);
        box->setToolTip(Qt::convertFromPlainText(tip, Qt::WhiteSpaceNormal));
        export_format_boxes[key] = box;
        row->addWidget(box);
    }
    bind(export_format_boxes, export_format_keys(), &Settings::export_formats);
    row->addSpacing(12);
    export_form = combo(&Settings::export_zip, {{app::tr("ZIP archive"), true}, {app::tr("Individual files"), false}});
    export_form->setToolTip(Qt::convertFromPlainText(
        app::tr("ZIP archive: packages each video into <video> - VideoMetricsLab.zip, or all videos into one archive "
                "named after the reference. Individual files: writes each file directly to the export folder (with "
                "one subfolder per video when exporting multiple videos)."),
        Qt::WhiteSpaceNormal));
    export_form->setSizeAdjustPolicy(QComboBox::AdjustToContents);
    export_form->setSizePolicy(QSizePolicy::Fixed, QSizePolicy::Fixed);
    row->addWidget(new QLabel(app::tr("As:")));
    row->addWidget(export_form);
    row->addStretch(1);
    return exports;
}

void SettingsPanel::show_export_choices() {
    // Populate controls without firing edit signals.
    const QSignalBlocker edit_held(export_edit);
    export_edit->setText(export_folder_in_use(settings_.export_dir));  // Resolved active export folder
    show_value(export_item_boxes, settings_.export_items);
    show_value(export_format_boxes, settings_.export_formats);
    show_value(export_form, settings_.export_zip);
}

QWidget* SettingsPanel::build_quick_save_choices() {
    // Format checkboxes (JSON / CSV) for one-click Quick Save buttons (graphs always save as PNG).
    auto* quick = new QWidget;
    auto* row = new QHBoxLayout(quick);
    row->setContentsMargins(0, 0, 0, 0);
    for (const std::string& key : export_format_keys()) {
        auto* box = new QCheckBox(QString::fromStdString(key).toUpper());
        box->setToolTip(Qt::convertFromPlainText(
            app::tr("Formats written by one-click Save buttons on tables and lists. If neither is checked, only "
                    "PNG graphs can be quick-saved."),
            Qt::WhiteSpaceNormal));
        quick_format_boxes[key] = box;
        row->addWidget(box);
    }
    bind(quick_format_boxes, export_format_keys(), &Settings::quick_save_formats);
    row->addSpacing(12);
    row->addWidget(muted_note(app::tr("Graphs always save as PNG. Save buttons on tables, lists, and graphs write "
                                      "directly to the export folder with one click.")),
                   1);
    return quick;
}

QWidget* SettingsPanel::build_after_run_export() {
    // Toggle and destination selector for automatic post-run per-video exports.
    auto* after_run = new QWidget;
    auto* row = new QHBoxLayout(after_run);
    row->setContentsMargins(0, 0, 0, 0);
    after_run_box = checkbox(
        &Settings::after_run_export, app::tr("Export for each video"),
        Qt::convertFromPlainText(
            app::tr("Automatically exports the items checked under Exports include when each video finishes."),
            Qt::WhiteSpaceNormal));
    after_run_place = combo(&Settings::after_run_place,
                            {{app::tr("Next to each test video"), QStringLiteral("beside")},
                             {app::tr("In the export folder"), QStringLiteral("folder")}});
    after_run_place->setEnabled(settings_.after_run_export);
    after_run_place->setToolTip(Qt::convertFromPlainText(
        app::tr("Uses the export folder (or saves next to the video if no export folder is set). Existing files are "
                "never overwritten; duplicate names get numbered."),
        Qt::WhiteSpaceNormal));
    after_run_place->setSizeAdjustPolicy(QComboBox::AdjustToContents);
    after_run_place->setSizePolicy(QSizePolicy::Fixed, QSizePolicy::Fixed);
    connect(after_run_box, &QCheckBox::toggled, after_run_place, &QWidget::setEnabled);
    row->addWidget(after_run_box);
    row->addSpacing(12);
    row->addWidget(new QLabel(app::tr("Save to:")));
    row->addWidget(after_run_place);
    row->addStretch(1);
    return after_run;
}

void SettingsPanel::show_export_colors() {
    // Update swatch icons and hex labels for the effective exported-graph colors.
    const theme::ChartColours colours = theme::export_chart_colours(
        settings_.export_graph_theme, settings_.export_graph_background, settings_.export_graph_text);
    const auto show = [](QPushButton* button, const QString& label, const QString& chosen, const QColor& colour) {
        const int side = theme::scaled(14);
        QPixmap swatch(side, side);
        swatch.fill(colour);
        QPainter painter(&swatch);
        painter.setPen(QColor(128, 128, 128));
        painter.drawRect(0, 0, side - 1, side - 1);
        painter.end();
        button->setIconSize(QSize(side, side));
        button->setIcon(QIcon(swatch));
        button->setText(chosen.isEmpty() ? label : label + QStringLiteral("  ") + chosen.toUpper());
    };
    show(export_background_button, app::tr("Background"), text_of(settings_.export_graph_background),
         colours.background);
    show(export_text_button, app::tr("Text"), text_of(settings_.export_graph_text), colours.text);
}

void SettingsPanel::choose_export_color(QPushButton* button, const QString& title) {
    // Seed color dialog with the effective export color; "Reset color" clears the override.
    const bool background = button == export_background_button;
    const theme::ChartColours colours = theme::export_chart_colours(
        settings_.export_graph_theme, settings_.export_graph_background, settings_.export_graph_text);
    const ColorChoice choice =
        choose_color(this, title, background ? colours.background : colours.text, app::tr("Reset color"));
    if (choice.outcome == ColorChoice::Outcome::cancelled) {
        return;
    }
    on_edited([this, background, &choice] {
        (background ? settings_.export_graph_background : settings_.export_graph_text) =
            choice.outcome == ColorChoice::Outcome::reset ? std::string() : choice.color.name().toStdString();
    });
}

void SettingsPanel::on_copy_log() {
    std::optional<std::pair<std::string, bool>> shared;
    try {
        shared = app_log::log_text_to_share();
    } catch (const std::runtime_error& error) {
        say(app::tr("Could not read the log: {error}", {{"error", QString::fromUtf8(error.what())}}),
            ExportIndicator::Note::failed);
        return;
    }
    if (!shared) {
        say(app::tr("There is no log to copy yet."), ExportIndicator::Note::info);
        return;
    }
    const QString text = QString::fromStdString(shared->first);
    QApplication::clipboard()->setText(text);
    const long long lines = text.count('\n') + 1;
    say(shared->second ? ntr("Copied the log to the clipboard ({count} line, middle trimmed — "
                             "use Export log for the full file).",
                             "Copied the log to the clipboard ({count} lines, middle trimmed — "
                             "use Export log for the full file).",
                             lines)
                       : ntr("Copied the log to the clipboard ({count} line).",
                             "Copied the log to the clipboard ({count} lines).", lines));
}

void SettingsPanel::on_export_log() {
    // Pass a bare filename so Dialogs::save_file defaults to the configured Export folder.
    const QString name =
        "VideoMetricsLab log " + QDateTime::currentDateTime().toString("yyyy-MM-dd HHmm") + ".zip";
    const QString path = dialogs_.save_file(app::tr("Export log"), name, app::tr("Zip archive (*.zip)"));
    if (path.isEmpty()) {
        return;
    }
    std::vector<std::string> names;
    try {
        names = app_log::export_logs(platform::path_from_text(path.toStdString()));
    } catch (const std::exception& error) {
        host_.report_export({{}, could_not_write(path), QString::fromUtf8(error.what())});
        return;
    }
    if (names.empty()) {
        say(app::tr("There is no log to export yet."), ExportIndicator::Note::info);
        return;
    }
    logger.info("Log exported to " + path.toStdString());
    host_.report_export({{path}, {}, {}});  // Report via standard export indicator ("Saved ..." + Open folder)
}

}  // namespace vml::app
