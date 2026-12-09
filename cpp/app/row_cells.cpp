#include "row_cells.h"

#include <QFont>
#include <QIcon>
#include <QStringList>
#include <QTableWidgetItem>
#include <QTextDocument>

#include <algorithm>
#include <cstdlib>
#include <string_view>
#include <utility>

#include "app_dialog.h"
#include "i18n.h"
#include "metric_order.h"
#include "row_metrics.h"
#include "theme.h"
#include "vml/crop_detect.h"
#include "vml/geometry.h"
#include "vml/metrics.h"
#include "vml/vship.h"
#include "vship_names.h"
#include "window_helpers.h"

namespace vml::app {

namespace {

// Each metric's column of the test-video table, by its stable index.
const std::vector<MetricColumn>& column_of_each_metric() {
    static const std::vector<MetricColumn> columns{
        {col_vmaf, "vmaf"},
        {col_vmaf_neg, "vmaf_neg"},
        {col_vmaf_v1, "vmaf_v1"},
        {col_vmaf_hdr, "vmaf_hdr"},
        {col_psnr, "psnr"},
        {col_ssim, "ssim"},
        {col_xpsnr, "xpsnr"},
        {col_psnr_yuv, "psnr_yuv"},
        {col_psnr_yuv_y, "psnr_yuv_y"},
        {col_psnr_yuv_u, "psnr_yuv_u"},
        {col_psnr_yuv_v, "psnr_yuv_v"},
        {col_psnr_yuv_mse, "psnr_yuv_mse"},
        {col_ssim_yuv, "ssim_yuv"},
        {col_ssim_yuv_y, "ssim_yuv_y"},
        {col_ssim_yuv_u, "ssim_yuv_u"},
        {col_ssim_yuv_v, "ssim_yuv_v"},
        {col_ms_ssim, "ms_ssim"},
        {col_ms_ssim_yuv, "ms_ssim_yuv"},
        {col_ms_ssim_yuv_y, "ms_ssim_yuv_y"},
        {col_ms_ssim_yuv_u, "ms_ssim_yuv_u"},
        {col_ms_ssim_yuv_v, "ms_ssim_yuv_v"},
        {col_psnr_hvs, "psnr_hvs"},
        {col_psnr_hvs_y, "psnr_hvs_y"},
        {col_psnr_hvs_u, "psnr_hvs_u"},
        {col_psnr_hvs_v, "psnr_hvs_v"},
        {col_cambi, "cambi"},
        {col_ciede2000, "ciede2000"},
        {col_vmaf_yuv, "vmaf_yuv"},
        {col_vmaf_yuv_y, "vmaf_yuv_y"},
        {col_vmaf_yuv_u, "vmaf_yuv_u"},
        {col_vmaf_yuv_v, "vmaf_yuv_v"},
        {col_ssimulacra2, "ssimulacra2"},
        {col_butteraugli, "butteraugli"},
        {col_cvvdp, "cvvdp"},
    };
    return columns;
}

}  // namespace

const std::vector<MetricColumn>& metric_columns() {
    // In the order shown (shown_metrics: a metric's planes after it), made
    // again when the user orders the metrics otherwise.
    static std::vector<const MetricDefinition*> made_for;
    static std::vector<MetricColumn> columns;
    if (made_for != shown_metrics()) {
        made_for = shown_metrics();
        columns.clear();
        for (const MetricDefinition* metric : made_for) {
            for (const MetricColumn& item : column_of_each_metric()) {
                if (metric->key == item.key) {
                    columns.push_back(item);
                }
            }
        }
    }
    return columns;
}

const MetricColumn* metric_column_of(int column) {
    for (const MetricColumn& item : metric_columns()) {
        if (item.column == column) {
            return &item;
        }
    }
    return nullptr;
}

QString size_text(int width, int height) { return QStringLiteral("%1x%2").arg(width).arg(height); }

namespace {

void write_foreground(QTableWidgetItem& item, const CellForeground& foreground) {
    switch (foreground.write) {
    case CellForeground::Write::keep:
        break;
    case CellForeground::Write::clear:
        theme::foreground(&item, std::nullopt);
        break;
    case CellForeground::Write::colour:
        theme::foreground(&item, foreground.colour);
        break;
    case CellForeground::Write::brush:
        item.setForeground(foreground.colour);
        break;
    }
}

CellForeground cleared() { return {CellForeground::Write::clear, {}}; }
CellForeground coloured(const char* name) { return {CellForeground::Write::colour, theme::color(name)}; }
CellForeground brushed(const char* name) { return {CellForeground::Write::brush, theme::color(name)}; }

// A cell's text as a screen reader reads it where it warns: the warning
// sign first, as the cell shows the app's warning glyph (warning_icon), not
// the font's sign.
QString warned_text(const QString& text) { return QString::fromUtf8("\xE2\x9A\xA0 ") + text; }

// What a row's FramesShort (frame_pairing.h) means, for its name's tooltip:
// that it may be out of sync with the reference and how to find out, or
// (counted) that it is. Calculate metrics leaves a finished video as it is,
// so the note names the menu's command that calculates it again.
QString row_frames_short_note(const FramesShort& short_of) {
    if (short_of.undecoded()) {
        return app::tr(
            "Only {compared:,} frames were compared, but this video has {test:,} frames and the "
            "reference has {source:,}. No picture could be decoded for some frames of one of them, "
            "which may be damaged (a copy or download with errors). From the first such frame, each "
            "frame is compared with the wrong reference frame, so every score after that point is wrong.",
            {{"compared", short_of.scored_pairs},
             {"source", *short_of.source_frames},
             {"test", *short_of.test_frames}});
    }
    if (short_of.counted() && short_of.different_lengths()) {
        return app::tr("This video has {test:,} frames for a length that should have {test_length:,}, and the "
                              "reference has {source:,} for {source_length:,}. The one with fewer frames is missing "
                              "more of its length than the other, so it lacks frames the other has. From the first "
                              "such frame, each frame is compared with the wrong reference frame, so every score "
                              "after that point is wrong. This usually happens when frames are duplicated or "
                              "dropped during encoding. Encoding with a variable frame rate that matches the source "
                              "avoids it.",
                              {{"source", *short_of.source_frames},
                               {"test", *short_of.test_frames},
                               {"source_length", *short_of.source_length},
                               {"test_length", *short_of.test_length}});
    }
    if (short_of.counted()) {
        return app::tr("This video has {test:,} frames, but the reference has {source:,}, even though both are "
                              "the same length. From the first point where they differ, each frame is compared with "
                              "the wrong reference frame, so every score after that point is wrong. This usually "
                              "happens when frames are duplicated or dropped during encoding. Encoding with a "
                              "variable frame rate that matches the source avoids it.",
                              {{"source", *short_of.source_frames}, {"test", *short_of.test_frames}});
    }
    if (short_of.counts_refused) {
        return app::tr(
            "This video may be out of sync with the reference. Only {compared:,} frames were "
            "compared, but videos of this length should have {length:,}. If the scores drop suddenly "
            "partway through and stay low, this is the likely cause. Their frames were counted, but a "
            "count was far above what its video's length holds (an interlaced video's fields, say), so "
            "the counts can't tell.",
            {{"compared", short_of.scored_pairs}, {"length", short_of.length_frames}});
    }
    // The setting and the command by the names the window shows them under
    const QString setting = app::tr("Settings") + " > " + app::tr("Storage") + " > " + app::tr("Reading videos") +
                            " > " + app::tr("Confirm \"may be out of sync\" warnings by counting frames");
    return app::tr("This video may be out of sync with the reference. Only {compared:,} frames were "
                          "compared, but videos of this length should have {length:,}. If the scores drop suddenly "
                          "partway through and stay low, this is the likely cause. To find out for sure, turn on "
                          "{setting}, then right-click this video and choose {recalculate}.",
                          {{"compared", short_of.scored_pairs},
                           {"length", short_of.length_frames},
                           {"setting", setting},
                           {"recalculate", app::tr("Recalculate selected metrics (ignore saved scores)")}});
}

// One video's crop, spelled out for the Black bars cell's tooltip.
QString crop_detail(const QString& label, const VideoInfo& info, const std::optional<CropBox>& crop) {
    if (!crop) {
        return app::tr("{label}: not checked for black bars; no crop was applied.", {{"label", label}});
    }
    // In the pixels it was compared at: a video whose size changes is scaled
    // to one size first (VideoInfo::scaled_to).
    const auto [width, height] = info.frame_size();
    if (crop->is_noop(width, height)) {
        return app::tr("{label}: no black bars. Compared in full at {size}.",
                       {{"label", label}, {"size", size_text(width, height)}});
    }
    QStringList sides;
    for (const auto& [side, pixels] : {std::pair{N_("top {pixels} px"), std::max(0, crop->y)},
                                       std::pair{N_("bottom {pixels} px"), std::max(0, height - crop->y - crop->h)},
                                       std::pair{N_("left {pixels} px"), std::max(0, crop->x)},
                                       std::pair{N_("right {pixels} px"), std::max(0, width - crop->x - crop->w)}}) {
        if (pixels != 0) {
            sides.append(app::tr(side, {{"pixels", pixels}}));
        }
    }
    return app::tr("{label}: black bars cropped off -- {sides}.\nCompared at {cropped} instead of {full}.",
                   {{"label", label},
                    {"sides", sides.join(", ")},
                    {"cropped", size_text(crop->w, crop->h)},
                    {"full", size_text(width, height)}});
}

}  // namespace

// ------------------------------------------------------------ metric cells

MetricCellLook metric_cell_look(const RowData& row_data, const MetricColumn& metric, const RowMetrics& metrics,
                                const QString& cvvdp_elsewhere) {
    // Each metric cell shows its score, or a tick box for calculating it. A
    // metric that has been measured shows only the number: there is no
    // choice left to make about it, and a tick box beside a score invites
    // unticking it as though that would undo the measurement. A metric
    // without a score shows a tick box in the column its result will go in,
    // so choosing what to calculate is one click on the row. Scores stay when
    // the ticks change: ticking another metric changes what is asked for,
    // not what was measured.
    MetricCellLook look;
    CompletedRun* run = row_data.completed_run.get();
    const std::optional<double> score = run != nullptr ? score_of(*run, metric.column) : std::nullopt;
    if (score) {
        // Measured: the score replaces the tick box, with the other
        // implementation's name when it is on another scale.
        look.kind = MetricCellLook::Kind::score;
        const MetricDefinition& definition = metric_definition(metric.key);
        const FrameMetricResult* frame_metric = run->result.metric_results.frame(metric.key);
        const SequenceMetricResult* sequence_metric = run->result.metric_results.sequence(metric.key);
        look.text = qt_text(definition.format_value(*score));
        const bool other_scale =
            frame_metric != nullptr && !backend_matches(row_data, metric.key, frame_metric->provenance);
        const MetricProvenance* provenance = frame_metric != nullptr      ? &frame_metric->provenance
                                             : sequence_metric != nullptr ? &sequence_metric->provenance
                                                                          : nullptr;
        const std::optional<VshipBuild> other_build =
            provenance != nullptr ? other_vship_build(row_data, *provenance) : std::nullopt;
        if (other_scale) {
            // Visible without hovering: a score from the other
            // implementation is on a different scale from the rest.
            look.text += " (" + QString::fromStdString(frame_metric->provenance.compute_backend).toUpper() + ")";
        } else if (other_build) {
            look.text += vship_build_mark(*other_build);
        }
        // Compared with the others' unless on another scale or by another build.
        look.score = other_scale || other_build ? std::nullopt : score;
        const QString build_note =
            other_build ? other_vship_build_note(*other_build, vship_build_in_use(row_data.options.vship_build))
                        : QString();
        look.tooltip = definition.kind == MetricKind::sequence
                           ? metrics.cvvdp_note(row_data) + build_note
                           : app::tr("Mean of calculated frame scores.") + identical_frames_note(*run, metric.column) +
                                 (other_scale ? other_scale_note() : build_note);
        look.foreground = cleared();
    } else if (const std::optional<QString> unavailable = metrics.metric_unavailable_reason(row_data, metric.key)) {
        // "n/a", and no tick box: there is nothing to choose. The row's own
        // selection is left alone for when it applies again.
        look.kind = MetricCellLook::Kind::unavailable;
        look.text = "n/a";
        look.tooltip = *unavailable;
        look.foreground = brushed("faint");
    } else if (metric_definition(metric.key).is_plane()) {
        // No tick box: its metric's tick calculates it.
        look.kind = MetricCellLook::Kind::plane;
        const MetricDefinition& parent = metric_definition(metric_definition(metric.key).plane_of);
        look.tooltip = app::tr("Calculated with {metric}.", {{"metric", qt_text(parent.label)}});
    } else {
        // A tick box, with "Failed" when it failed on the last run, and why.
        look.kind = MetricCellLook::Kind::tick;
        look.ticked = row_metric_enabled(row_data, metric.column);
        const bool failed = look.ticked && (row_data.analysis_status == RowState::failed ||
                                            row_data.analysis_status == RowState::partly_failed);
        look.text = failed ? app::tr("Failed") : QString();
        if (failed) {
            QString reason = row_data.metric_failures.contains(metric.key) ? row_data.metric_failures.at(metric.key)
                                                                           : QString();
            if (reason.isEmpty() && row_data.analysis_status == RowState::failed) {
                reason = row_data.status_detail.section("\n\n", 0, 0);  // the whole video failed: its reason
            }
            look.tooltip = (reason.isEmpty()
                                ? app::tr("This metric failed on the last run.")
                                : app::tr("Failed on the last run: {reason}", {{"reason", tr_message(reason)}})) +
                           app::tr("\n\nLeft ticked, it is calculated again on the next run; untick to skip it.\nThe "
                                   "full details are in the log (Settings > Storage > Log files).");
        } else {
            look.tooltip = look.ticked ? app::tr("Ticked: calculated on the next run. Untick to skip it.")
                                       : app::tr("Not selected. Tick to calculate this metric.");
        }
        if (std::string_view(metric.key) == "cvvdp") {
            look.tooltip += cvvdp_elsewhere;
        }
        look.foreground = failed ? coloured("failed") : cleared();
    }
    return look;
}

void apply(QTableWidgetItem& item, const MetricCellLook& look) {
    // Each kind's calls in the order its cell always had them. Taking the
    // check state's value away is what removes the tick box: Qt draws one for
    // any item that has the role set at all.
    switch (look.kind) {
    case MetricCellLook::Kind::score: {
        item.setFlags(Qt::ItemIsEnabled | Qt::ItemIsSelectable);
        item.setData(Qt::CheckStateRole, QVariant());
        item.setText(look.text);
        item.setData(score_role, look.score ? QVariant(*look.score) : QVariant());
        item.setToolTip(look.tooltip);
        QFont font;
        font.setBold(true);
        item.setFont(font);
        write_foreground(item, look.foreground);
        break;
    }
    case MetricCellLook::Kind::plane:
        item.setFlags(Qt::ItemIsEnabled | Qt::ItemIsSelectable);
        item.setData(Qt::CheckStateRole, QVariant());
        item.setText(look.text);
        item.setToolTip(look.tooltip);
        item.setData(score_role, QVariant());
        item.setFont(QFont());
        break;
    case MetricCellLook::Kind::unavailable:
        item.setFlags(Qt::ItemIsEnabled | Qt::ItemIsSelectable);
        item.setData(Qt::CheckStateRole, QVariant());
        item.setText(look.text);
        item.setToolTip(look.tooltip);
        write_foreground(item, look.foreground);
        item.setData(score_role, QVariant());
        item.setFont(QFont());
        break;
    case MetricCellLook::Kind::tick:
        item.setFlags(Qt::ItemIsUserCheckable | Qt::ItemIsEnabled | Qt::ItemIsSelectable);
        item.setCheckState(look.ticked ? Qt::Checked : Qt::Unchecked);
        item.setText(look.text);
        item.setToolTip(look.tooltip);
        write_foreground(item, look.foreground);
        item.setData(score_role, QVariant());
        item.setFont(QFont());
        break;
    }
}

// ------------------------------------------------------------- other cells

NameLook name_look(const RowData& row_data, RowState state) {
    NameLook look;
    QStringList lines{text_of(row_data.path), row_state_shown(state)};
    if (!row_data.status_detail.isEmpty()) {
        lines.append(tr_message(row_data.status_detail));
    }
    // Frames that may be compared out of step (frame_pairing.h): marked on
    // the name, where it is seen without hovering, as every score is affected.
    const std::optional<FramesShort>& frames_short =
        row_data.completed_run ? row_data.completed_run->result.frames_short : std::optional<FramesShort>();
    look.warns = frames_short && !frames_short->in_step();
    if (look.warns) {
        lines.append(row_frames_short_note(*frames_short));
    }
    look.text = name_of(row_data.path);
    // As rich text with the note, which Qt wraps (a plain tooltip is one line
    // however long: the note's would run across the screen).
    look.tooltip =
        look.warns ? Qt::convertFromPlainText(lines.join("\n\n"), Qt::WhiteSpaceNormal) : lines.join("\n\n");
    if (state == RowState::failed) {
        look.foreground = brushed("failed");
    } else if (finished_not_shown(state)) {
        // Done and saved, but on purpose not shown: without a mark the row
        // would look untouched.
        look.foreground = brushed("stale");
    } else {
        look.foreground = cleared();
    }
    return look;
}

void apply(QTableWidgetItem& item, const NameLook& look) {
    item.setText(look.text);
    item.setIcon(look.warns ? warning_icon() : QIcon());
    item.setData(Qt::AccessibleTextRole, look.warns ? warned_text(look.text) : QVariant());
    item.setToolTip(look.tooltip);
    write_foreground(item, look.foreground);
}

BarsLook black_bars_look(const RowData& row_data, bool probe_failed) {
    // Whether the test video has black bars, and nothing more; the pixel
    // counts, and what was cropped off the reference, are in the tooltip.
    // Auto crop is worked out during a run, and can differ between rows, as
    // each has its own range: the cell says it is pending until a result
    // gives the crops the run used.
    const auto show = [](const QString& text, const QString& tooltip, bool muted) {
        return BarsLook{text, tooltip, muted ? coloured("dimmed") : cleared()};
    };
    if (probe_failed) {
        return show(app::tr("Unknown"), app::tr("Black bars could not be checked because the video could not be read."),
                    true);
    }
    const bool manual = row_data.options.crop_mode == CropMode::manual;
    if (!row_data.completed_run) {
        if (row_data.options.crop_mode == CropMode::none) {
            return show(app::tr("Off"),
                        app::tr("Black-bar detection is disabled for this row; the full frames will be compared."),
                        true);
        }
        if (manual) {
            return show(
                app::tr("Manual"),
                app::tr("The crops entered are cut when this row runs (top:bottom:left:right): reference {source}, "
                        "test video {test}.",
                        {{"source", QString::fromStdString(crop_edges_text(row_data.options.manual_source_crop))},
                         {"test", QString::fromStdString(crop_edges_text(row_data.options.manual_test_crop))}}),
                true);
        }
        return show(app::tr("Pending"), app::tr("Black bars will be detected when this row is run."), true);
    }
    const ComparisonResult& result = row_data.completed_run->result;
    // A resolution test has no test video of its own: both of its videos come
    // from the reference, so the reference's bars are the answer.
    const bool resample = row_data.options.resample_test.has_value();
    const std::optional<CropBox>& subject_crop = resample ? result.source_crop : result.distorted_crop;
    const VideoInfo& subject_info = resample ? result.source_info : result.distorted_info;
    if (!subject_crop && !result.source_crop) {
        return show(app::tr("Off"), app::tr("Black-bar detection was disabled for this run; no crop was applied."),
                    true);
    }
    if (manual) {
        QString tooltip = crop_detail(app::tr("Reference"), result.source_info, result.source_crop);
        if (!resample && result.distorted_crop) {
            tooltip = crop_detail(app::tr("Test video"), result.distorted_info, result.distorted_crop) + "\n\n" + tooltip;
        }
        return show(app::tr("Manual"), tooltip, false);
    }
    if (!subject_crop) {
        // Source only: the reference's bars cut, the test video compared at its full frame
        return show(app::tr("Source only"),
                    crop_detail(app::tr("Reference"), result.source_info, result.source_crop) + "\n\n" +
                        app::tr("The test video is compared at its full frame."),
                    false);
    }
    QString tooltip = crop_detail(app::tr("Reference"), result.source_info, result.source_crop);
    if (!resample) {
        tooltip = crop_detail(app::tr("Test video"), result.distorted_info, result.distorted_crop) + "\n\n" + tooltip;
    }
    const auto [width, height] = subject_info.frame_size();  // as compared (crop_detail)
    return show(subject_crop->is_noop(width, height) ? app::tr("No") : app::tr("Yes"), tooltip, false);
}

void apply(QTableWidgetItem& item, const BarsLook& look) {
    item.setText(look.text);
    item.setToolTip(look.tooltip);
    write_foreground(item, look.foreground);
}

ScalingNote resize_mismatch(const RowData& row_data, const std::optional<VideoInfo>& read_reference) {
    // (short tag, full explanation) saying which of the two videos is
    // resized to match the other, when their sizes differ. The two are
    // compared after their black bars come off, as the run compares them: a
    // 1920x1080 letterboxed reference and a 1920x804 encode of the same film
    // are the same picture, not a resize. After a run, it uses the crops and
    // direction the run used, which stay right if the row's settings are
    // edited afterwards; before one, the row's own setting.
    const CompletedRun* run = row_data.completed_run.get();
    if (run == nullptr && (!read_reference || !row_data.video_info)) {
        return {};
    }
    const VideoInfo& source = run != nullptr ? run->result.source_info : *read_reference;
    const VideoInfo& distorted = run != nullptr ? run->result.distorted_info : *row_data.video_info;
    // The crops: the run's, or before one the crops entered (Manual), known
    // now; detected ones are known only when it runs.
    std::optional<CropBox> source_crop = run != nullptr ? run->result.source_crop : std::nullopt;
    std::optional<CropBox> test_crop = run != nullptr ? run->result.distorted_crop : std::nullopt;
    const bool manual_unrun = run == nullptr && row_data.options.crop_mode == CropMode::manual;
    bool crops_unusable = false;
    if (manual_unrun && !row_data.options.resample_test) {
        try {
            source_crop = box_from_edges(row_data.options.manual_source_crop, source, "the source");
            test_crop = box_from_edges(row_data.options.manual_test_crop, distorted, "the test video");
        } catch (const CropEntryError&) {
            source_crop.reset();  // the run says why the crop cannot be cut
            test_crop.reset();
            crops_unusable = true;
        }
    }
    const Size reference = run != nullptr || source_crop ? content_size(source, source_crop)
                                                         : Size{source.width, source.height};
    const Size test = run != nullptr || test_crop ? content_size(distorted, test_crop)
                                                  : Size{distorted.width, distorted.height};
    if (reference == test) {
        return {QString(), app::tr("Reference and test video are compared at the same {size} -- no scaling needed.",
                              {{"size", size_text(reference.first, reference.second)}})};
    }
    if (run == nullptr && !row_data.options.resample_test && !crops_unusable) {
        // Before a run, by the shapes of the pictures as displayed, as the run
        // judges them, and how far apart they are (unrun_sizes), not by which
        // dimensions match: a letterboxed 1920x1080 and a 1918x958 encode
        // cropped of its bars differ both ways and are one picture once the
        // bars are cut; an anamorphic 1440x1080 and a 1920x1080 share a
        // height and are scaled.
        const bool finds_bars = detects_black_bars(row_data.options.crop_mode);
        switch (unrun_sizes(source, distorted, source_crop, test_crop, finds_bars)) {
        case UnrunSizes::bars_decide:
            // The cell stays empty, as for equal sizes: the run's crops decide.
            return {QString(),
                    app::tr("The reference is {reference} and the test video {test}: black bars on one of them or both "
                            "may account for the difference.\n\nThe bars are detected when this row runs and "
                            "removed before the two are compared, so normally no scaling is needed. If the sizes "
                            "still differ then, one video is scaled to match the other.",
                            {{"reference", size_text(source.width, source.height)},
                             {"test", size_text(distorted.width, distorted.height)}})};
        case UnrunSizes::refused:
            // Said now, as the run refuses them rather than scaling one.
            if (const std::optional<std::string> problem = shape_problem(source, distorted, source_crop, test_crop)) {
                return {app::tr("Different shapes"), tr_message(QString::fromStdString(*problem)), true};
            }
            break;
        case UnrunSizes::scaled:
            break;
        }
    }
    // A "Test both" companion row always goes its own way, set as it is
    // made; a saved result from before results kept the direction says the
    // default, whatever made it.
    const ScaleDirection direction = run != nullptr && !row_data.scale_direction_pinned
                                         ? run->result.scale_direction
                                         : row_data.options.scale_direction;
    const bool cropped_either =
        reference != Size{source.width, source.height} || test != Size{distorted.width, distorted.height};
    const QString cropped = cropped_either ? app::tr(" (after black bars)") : QString();
    // The scaled video goes to the other's size, larger or smaller than its
    // own (a test video may be bigger than its reference). The shapes match
    // by now, so the areas say which.
    const auto area = [](const Size& size) { return static_cast<long long>(size.first) * size.second; };
    const bool test_scaled = direction == ScaleDirection::distorted_to_source;
    const Size& from = test_scaled ? test : reference;
    const Size& to = test_scaled ? reference : test;
    const bool grows = area(to) > area(from);
    const std::vector<app::NamedValue> sizes = {{"from_size", size_text(from.first, from.second)},
                                                {"to_size", size_text(to.first, to.second)},
                                                {"cropped", cropped}};
    ScalingNote scaling;
    if (test_scaled && grows) {
        scaling = {app::tr("Test upscaled to source"),
                   app::tr("Test video upscaled {from_size} -> {to_size}{cropped} to match the reference.", sizes)};
    } else if (test_scaled) {
        scaling = {app::tr("Test downscaled to source"),
                   app::tr("Test video downscaled {from_size} -> {to_size}{cropped} to match the reference.", sizes)};
    } else if (grows) {
        scaling = {app::tr("\u2191 source"),
                   app::tr("Reference upscaled {from_size} -> {to_size}{cropped} to match the test video.", sizes)};
    } else {
        scaling = {app::tr("\u2193 source"),
                   app::tr("Reference downscaled {from_size} -> {to_size}{cropped} to match the test video.", sizes)};
    }
    if (near_miss_crop(source, distorted, source_crop, test_crop, direction)) {
        // The same picture cropped a few lines apart (geometry.h): said, as
        // the scaling lowers every score and crops entered by hand end it.
        scaling.warns = true;
        scaling.explanation += "\n\n" + app::tr("The two pictures differ by only a few lines: the same picture cropped a "
                                           "little differently, and the scaling lowers every score. If the test video "
                                           "was cropped otherwise than its black bars were found, set Black-bar "
                                           "handling to \"Manual (enter the crops)\" and enter both crops.");
    }
    return scaling;
}

void apply(QTableWidgetItem& item, const ScalingNote& note) {
    item.setText(note.tag);
    item.setToolTip(note.explanation);
    item.setIcon(note.warns ? warning_icon() : QIcon());
    item.setData(Qt::AccessibleTextRole, note.warns ? warned_text(note.tag) : QVariant());
}

void apply(QTableWidgetItem& item, const InfoLook& look) {
    if (look.text) {
        item.setText(*look.text);
    }
    if (look.tooltip) {
        item.setToolTip(*look.tooltip);
    }
    if (look.warns) {
        item.setIcon(*look.warns ? warning_icon() : QIcon());
        item.setData(Qt::AccessibleTextRole, *look.warns ? warned_text(item.text()) : QVariant());
    }
    write_foreground(item, look.foreground);
}

}  // namespace vml::app
