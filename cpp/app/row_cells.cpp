#include "row_cells.h"

#include <QStringList>
#include <QTextDocument>

#include <algorithm>
#include <string_view>
#include <utility>

#include "i18n.h"
#include "metric_order.h"
#include "row_metrics.h"
#include "theme.h"
#include "vml/crop_detect.h"
#include "vml/geometry.h"
#include "vml/metrics.h"
#include "vml/picture_placement.h"
#include "vml/vship.h"
#include "vship_names.h"
#include "window_helpers.h"

namespace vml::app {

namespace {

// Maps every metric key to its stable physical table column index.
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
        {col_3ssim, "3ssim"},
        {col_hdr_psnr, "hdr_psnr"},
        {col_hdr_ssim, "hdr_ssim"},
        {col_hdr_ms_ssim, "hdr_ms_ssim"},

    };
    return columns;
}

}  // namespace

const std::vector<MetricColumn>& metric_columns() {
    // Rebuild cached column list in shown_metrics() order whenever the user reorders metrics.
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

CellForeground cleared() { return {CellForeground::Write::clear, {}}; }
CellForeground coloured(const char* name) { return {CellForeground::Write::colour, theme::color(name)}; }
CellForeground brushed(const char* name) { return {CellForeground::Write::brush, theme::color(name)}; }

// Formats a row's FramesShort warning for the File name tooltip, explaining whether
// frames are confirmed or suspected out of sync and how to re-check via recalculation.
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
    // Match the exact localized setting path and context-menu action name.
    const QString setting = app::tr("Settings") + " > " + app::tr("Storage") + " > " + app::tr("Extra video scans") +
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

// Formats one video's black-bar crop details for the Black bars tooltip.
QString crop_detail(const QString& label, const VideoInfo& info, const std::optional<CropBox>& crop) {
    if (!crop) {
        return app::tr("{label}: not checked for black bars; no crop was applied.", {{"label", label}});
    }
    // Use the compared frame size (accounts for variable-resolution streams scaled to one size).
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

// Formats the Scaling tooltip warning when an encode was cropped slightly off-center from the reference.
QString shifted_crop_detail(const PictureShift& shift, const CropBox& compared) {
    // Format non-zero edge offsets using the same side labels as crop_detail().
    const auto sides = [](const BarEdges& edges) {
        QStringList named;
        for (const auto& [side, pixels] : {std::pair{N_("top {pixels} px"), edges.top},
                                           std::pair{N_("bottom {pixels} px"), edges.bottom},
                                           std::pair{N_("left {pixels} px"), edges.left},
                                           std::pair{N_("right {pixels} px"), edges.right}}) {
            if (pixels != 0) {
                named.append(app::tr(side, {{"pixels", pixels}}));
            }
        }
        return named.join(", ");
    };
    return app::tr("The test video was cut a few lines off the reference's picture when it was encoded: it keeps "
                   "lines of the reference's black bars ({kept}) and lacks lines of its picture ({lacked}). Only "
                   "the picture both show was compared ({size}); the lines it lacks are not scored.",
                   {{"kept", sides(shift.kept)},
                    {"lacked", sides(shift.lacked)},
                    {"size", size_text(compared.w, compared.h)}});
}

}  // namespace

// ------------------------------------------------------------ metric cells

MetricCellLook metric_cell_look(const RowData& row_data, const MetricColumn& metric, const RowMetrics& metrics,
                                const QString& cvvdp_elsewhere) {
    // Scored metrics display only the numeric score (no checkbox, since unchecking would
    // imply discarding the measurement). Unscored metrics display a checkbox in place.
    MetricCellLook look;
    CompletedRun* run = row_data.completed_run.get();
    const std::optional<double> score = run != nullptr ? score_of(*run, metric.column) : std::nullopt;
    if (score) {
        // Scored: display the value, tagging scores produced by a different backend or Vship build.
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
            provenance != nullptr ? other_vship_build(row_data, metric.key, *provenance) : std::nullopt;
        if (other_scale) {
            // Tag visibly without hover because CPU and GPU perceptual scores are on different scales.
            look.text += " (" + QString::fromStdString(frame_metric->provenance.compute_backend).toUpper() + ")";
        } else if (other_build) {
            look.text += vship_build_mark(*other_build);
        }
        // Exclude from best/worst highlighting if computed on a different scale or Vship build.
        look.score = other_scale || other_build ? std::nullopt : score;
        const QString build_note =
            other_build ? other_vship_build_note(
                              *other_build, vship_build_in_use(row_data.options.devices.vship_build(metric.key)))
                        : QString();
        look.tooltip = definition.kind == MetricKind::sequence
                           ? metrics.cvvdp_note(row_data) + build_note
                           : app::tr("Mean of calculated frame scores.") + identical_frames_note(*run, metric.column) +
                                 (other_scale ? other_scale_note(*provenance) : build_note);
        look.foreground = cleared();
    } else if (const std::optional<QString> unavailable = metrics.metric_unavailable_reason(row_data, metric.key)) {
        // Unavailable: show "n/a" without a checkbox; preserve the row's stored tick state.
        look.kind = MetricCellLook::Kind::unavailable;
        look.text = "n/a";
        look.tooltip = *unavailable;
        look.foreground = brushed("faint");
    } else if (metric_definition(metric.key).is_plane()) {
        // YUV plane columns have no checkbox; they are computed alongside their parent metric.
        look.kind = MetricCellLook::Kind::plane;
        const MetricDefinition& parent = metric_definition(metric_definition(metric.key).plane_of);
        look.tooltip = app::tr("Calculated with {metric}.", {{"metric", qt_text(parent.label)}});
    } else {
        // Unscored: show checkbox, plus red "Failed" label and error tooltip if the last run failed.
        look.kind = MetricCellLook::Kind::tick;
        look.ticked = row_metric_enabled(row_data, metric.column);
        const bool failed = look.ticked && (row_data.analysis_status == RowState::failed ||
                                            row_data.analysis_status == RowState::partly_failed);
        look.text = failed ? app::tr("Failed") : QString();
        if (failed) {
            QString reason = row_data.metric_failures.contains(metric.key) ? row_data.metric_failures.at(metric.key)
                                                                           : QString();
            if (reason.isEmpty() && row_data.analysis_status == RowState::failed) {
                reason = row_data.status_detail.section("\n\n", 0, 0);  // Fall back to the whole-row failure reason
            }
            look.tooltip = (reason.isEmpty()
                                ? app::tr("This metric failed on the last run.")
                                : app::tr("Failed on the last run: {reason}", {{"reason", tr_message(reason)}})) +
                           app::tr("\n\nLeft checked, it is calculated again on the next run; uncheck to skip it.\nThe "
                                   "full details are in the log (Settings > Storage > Log files).");
        } else {
            look.tooltip = look.ticked ? app::tr("Checked: calculated on the next run. Uncheck to skip it.")
                                       : app::tr("Not selected. Check to calculate this metric.");
        }
        if (std::string_view(metric.key) == "cvvdp") {
            look.tooltip += cvvdp_elsewhere;
        }
        look.foreground = failed ? coloured("failed") : cleared();
    }
    return look;
}

// ------------------------------------------------------------- other cells

NameLook name_look(const RowData& row_data, RowState state) {
    NameLook look;
    QStringList lines{text_of(row_data.path), row_state_shown(state)};
    if (!row_data.status_detail.isEmpty()) {
        lines.append(tr_message(row_data.status_detail));
    }
    // Flag potentially out-of-sync frame pairing on the file name so it is visible without hover.
    const std::optional<FramesShort>& frames_short =
        row_data.completed_run ? row_data.completed_run->result.frames_short : std::optional<FramesShort>();
    look.warns = frames_short && !frames_short->in_step();
    if (look.warns) {
        lines.append(row_frames_short_note(*frames_short));
    }
    look.text = name_of(row_data.path);
    // Convert to rich text when the long warning is present so Qt wraps the tooltip.
    look.tooltip =
        look.warns ? Qt::convertFromPlainText(lines.join("\n\n"), Qt::WhiteSpaceNormal) : lines.join("\n\n");
    if (state == RowState::failed) {
        look.foreground = brushed("failed");
    } else if (finished_not_shown(state)) {
        // Highlight stale results (completed for a different source or settings) so the row stands out.
        look.foreground = brushed("stale");
    } else {
        look.foreground = cleared();
    }
    return look;
}

BarsLook black_bars_look(const RowData& row_data, bool probe_failed) {
    // Show a concise status in the cell and full crop pixel counts in the tooltip.
    // Auto-crop is computed per-row during analysis, so it stays "Pending" until a run finishes.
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
    // Resolution tests compare the reference against itself, so report the reference's crop.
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
        // Source-only crop mode: reference is cropped while test video stays full-frame.
        return show(app::tr("Source only"),
                    crop_detail(app::tr("Reference"), result.source_info, result.source_crop) + "\n\n" +
                        app::tr("The test video is compared at its full frame."),
                    false);
    }
    QString tooltip = crop_detail(app::tr("Reference"), result.source_info, result.source_crop);
    if (!resample) {
        tooltip = crop_detail(app::tr("Test video"), result.distorted_info, result.distorted_crop) + "\n\n" + tooltip;
    }
    const auto [width, height] = subject_info.frame_size();  // Compared frame dimensions (see crop_detail)
    return show(subject_crop->is_noop(width, height) ? app::tr("No") : app::tr("Yes"), tooltip, false);
}

ScalingNote resize_mismatch(const RowData& row_data, const std::optional<VideoInfo>& read_reference) {
    // Compare post-crop sizes so a letterboxed reference and an already-cropped encode
    // are recognized as matching. Completed runs use their actual crops and scale direction;
    // unrun rows use current options.
    const CompletedRun* run = row_data.completed_run.get();
    if (run == nullptr && (!read_reference || !row_data.video_info)) {
        return {};
    }
    const VideoInfo& source = run != nullptr ? run->result.source_info : *read_reference;
    const VideoInfo& distorted = run != nullptr ? run->result.distorted_info : *row_data.video_info;
    // Use completed-run crops, or manual crops before a run (auto crops are unknown until run).
    std::optional<CropBox> source_crop = run != nullptr ? run->result.source_crop : std::nullopt;
    std::optional<CropBox> test_crop = run != nullptr ? run->result.distorted_crop : std::nullopt;
    const bool manual_unrun = run == nullptr && row_data.options.crop_mode == CropMode::manual;
    bool crops_unusable = false;
    if (manual_unrun && !row_data.options.resample_test) {
        try {
            source_crop = box_from_edges(row_data.options.manual_source_crop, source, "the source");
            test_crop = box_from_edges(row_data.options.manual_test_crop, distorted, "the test video");
        } catch (const CropEntryError&) {
            source_crop.reset();  // Invalid manual crop; running the row will report the error
            test_crop.reset();
            crops_unusable = true;
        }
    }
    const Size reference = run != nullptr || source_crop ? content_size(source, source_crop)
                                                         : Size{source.width, source.height};
    const Size test = run != nullptr || test_crop ? content_size(distorted, test_crop)
                                                  : Size{distorted.width, distorted.height};
    if (reference == test) {
        const QString same = app::tr("Reference and test video are compared at the same {size} -- no scaling needed.",
                                     {{"size", size_text(reference.first, reference.second)}});
        // Warn if the encode was cropped a few lines off the reference's picture (cached on CompletedRun).
        if (run != nullptr && !run->partial && !row_data.options.resample_test) {
            if (!run->picture_shift) {
                run->picture_shift = compared_picture_shift(row_data.options.crop_mode, source, distorted,
                                                            source_crop, test_crop);
            }
            if (*run->picture_shift && source_crop) {
                return {app::tr("Crop shifted"), same + "\n\n" + shifted_crop_detail(**run->picture_shift, *source_crop),
                        true};
            }
        }
        return {QString(), same};
    }
    if (run == nullptr && !row_data.options.resample_test && !crops_unusable) {
        // Classify unrun size differences by display aspect ratio (handling letterboxed
        // and anamorphic pairs accurately before black-bar detection runs).
        const bool finds_bars = detects_black_bars(row_data.options.crop_mode);
        switch (unrun_sizes(source, distorted, source_crop, test_crop, finds_bars)) {
        case UnrunSizes::bars_decide:
            // Leave cell empty until black-bar detection determines whether scaling is needed.
            return {QString(),
                    app::tr("The reference is {reference} and the test video {test}: black bars on one of them or both "
                            "may account for the difference.\n\nThe bars are detected when this row runs and "
                            "removed before the two are compared, so normally no scaling is needed. If the sizes "
                            "still differ then, one video is scaled to match the other.",
                            {{"reference", size_text(source.width, source.height)},
                             {"test", size_text(distorted.width, distorted.height)}})};
        case UnrunSizes::refused:
            // Warn upfront since the run will reject mismatched aspect ratios.
            if (const std::optional<std::string> problem = shape_problem(source, distorted, source_crop, test_crop)) {
                return {app::tr("Different shapes"), tr_message(QString::fromStdString(*problem)), true};
            }
            break;
        case UnrunSizes::scaled:
            break;
        }
    }
    // "Test both" companion rows always use their pinned direction; older cached results
    // predating stored scale_direction otherwise fall back to the default.
    const ScaleDirection direction = run != nullptr && !row_data.scale_direction_pinned
                                         ? run->result.scale_direction
                                         : row_data.options.scale_direction;
    const bool cropped_either =
        reference != Size{source.width, source.height} || test != Size{distorted.width, distorted.height};
    const QString cropped = cropped_either ? app::tr(" (after black bars)") : QString();
    // Compare areas (aspect ratios match by now) to tell upscaling from downscaling.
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
        // Warn when the two cropped pictures differ by only a few lines (small unintended rescale).
        scaling.warns = true;
        scaling.explanation += "\n\n" + app::tr("The two pictures differ by only a few lines: the same picture cropped a "
                                           "little differently, and the scaling lowers every score. If the test video "
                                           "was cropped otherwise than its black bars were found, set Black-bar "
                                           "handling to \"Manual (enter the crops)\" and enter both crops.");
    }
    return scaling;
}

}  // namespace vml::app
