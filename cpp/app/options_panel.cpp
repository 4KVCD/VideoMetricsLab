#include "options_panel.h"

#include <QAbstractSpinBox>
#include <QCheckBox>
#include <QComboBox>
#include <QMargins>
#include <QFormLayout>
#include <QGridLayout>
#include <QHBoxLayout>
#include <QLabel>
#include <QLineEdit>
#include <QPushButton>
#include <QRegularExpression>
#include <QRegularExpressionValidator>
#include <QScrollArea>
#include <QScrollBar>
#include <QSignalBlocker>
#include <QSpinBox>
#include <QStringList>
#include <QStyle>
#include <QStyleOptionSpinBox>
#include <QVBoxLayout>

#include <algorithm>
#include <cmath>
#include <initializer_list>
#include <limits>
#include <optional>
#include <set>
#include <utility>

#include "click_twice.h"
#include "formatting.h"
#include "frame_controls.h"
#include "i18n.h"
#include "label_widgets.h"
#include "layout_widgets.h"
#include "theme.h"
#include "window_helpers.h"
#include "vml/film_grain_scoring.h"
#include "vml/model_select.h"
#include "vml/platform/system.h"
#include "vml/vship.h"
#include "vship_names.h"
#include "widgets.h"

// Use app::tr() explicitly since Q_OBJECT introduces QObject::tr().
namespace vml::app {

FilmGrainControl film_grain_control(const std::vector<FilmGrainVideo>& videos) {
    FilmGrainControl control;
    QString why;  // First refusal reason encountered.
    bool first = true;
    // Shared choice held by twinned rows (shown disabled when all selected rows are twins).
    std::optional<bool> held;
    bool all_held = !videos.empty();
    for (const FilmGrainVideo& video : videos) {
        const bool holds = video.twinned && video.info != nullptr && film_grain_choosable(*video.info);
        const bool held_with = holds && effective_film_grain(*video.info).scoring == GrainScoring::with;
        all_held = all_held && holds && (!held || *held == held_with);
        held = held_with;
        if (video.resolution_test || video.twinned || video.info == nullptr || !film_grain_choosable(*video.info)) {
            if (why.isEmpty()) {
                why = video.resolution_test ? tr("A resolution test's film grain is the reference's, chosen when "
                                                 "metrics are calculated.")
                      : video.twinned ? tr("This video was added a second time to be scored with its film grain and "
                                           "without it, side by side: each of its rows keeps its choice.")
                      : video.info == nullptr || !video.info->film_grain ? tr("Its film grain was not read.")
                      : !film_grain_note(*video.info).isEmpty()          ? film_grain_note(*video.info)
                                                                         : tr("It has no film grain.");
            }
            continue;
        }
        const bool with = effective_film_grain(*video.info).scoring == GrainScoring::with;
        control.with = first || control.with == with ? std::optional(with) : std::nullopt;
        first = false;
        control.enabled = true;
    }
    if (!control.enabled) {
        control.with = all_held ? held : std::nullopt;
    }
    control.tooltip = control.enabled
                          ? tr("Controls whether scores include synthesized film grain (as viewers see it) or "
                               "evaluate the encoded frames without grain.")
                          : why;
    return control;
}

namespace {

// Range times are elapsed durations. QTime wraps at midnight and its
// millisecond arithmetic narrows long imported ranges to int.
QString range_text(qint64 milliseconds) {
    QString text = QString::fromStdString(range_time_text(milliseconds));
    if (text.indexOf(':') == 1) text.prepend('0');
    return text;
}

std::optional<qint64> read_range_time(const QString& text) {
    static const QRegularExpression format(
        QStringLiteral(R"(^([0-9]{1,13}):([0-5]?[0-9]):([0-5]?[0-9])(?:[.,]([0-9]{1,3}))?$)"));
    const auto parts = format.match(text);
    if (!parts.hasMatch()) return std::nullopt;
    const auto hours = parts.captured(1).toLongLong();
    const int rest = (parts.captured(2).toInt() * 60 + parts.captured(3).toInt()) * 1000 +
                     parts.captured(4).leftJustified(3, '0').toInt();
    if (hours > (std::numeric_limits<qint64>::max() - rest) / 3600000) return std::nullopt;
    return hours * 3600000 + rest;
}

}  // namespace

RangeTimeEdit::RangeTimeEdit() {
    setLayoutDirection(Qt::LeftToRight);
    setKeyboardTracking(false);
    set_milliseconds(0);
    connect(this, &QAbstractSpinBox::editingFinished, this, &RangeTimeEdit::commit);
}

QSize RangeTimeEdit::sizeHint() const {
    QStyleOptionSpinBox option;
    initStyleOption(&option);
    const auto metrics = fontMetrics();
    // Leave room for a wide pair of hour digits. Longer durations grow as needed.
    const auto hours = range_text(value_).indexOf(':');
    const int width = metrics.horizontalAdvance(QString(hours, '8') + QStringLiteral(":88:88.888"));
    return style()->sizeFromContents(QStyle::CT_SpinBox, &option, {width + 6, metrics.height()}, this);
}

QValidator::State RangeTimeEdit::validate(QString& input, int&) const {
    if (read_range_time(input)) return QValidator::Acceptable;
    // Allow an unfinished section while typing. A failed commit restores the old value.
    static const QRegularExpression editing(QStringLiteral(R"(^[0-9:.,]{0,23}$)"));
    return editing.match(input).hasMatch() ? QValidator::Intermediate : QValidator::Invalid;
}

void RangeTimeEdit::fixup(QString& input) const { input = range_text(value_); }

void RangeTimeEdit::set_milliseconds(qint64 ms) {
    ms = std::max<qint64>(0, ms);
    const auto old = std::exchange(value_, ms);
    const auto text = range_text(ms);
    if (text != lineEdit()->text()) lineEdit()->setText(text);
    if (old == ms) return;
    if (text.size() != range_text(old).size()) updateGeometry();
    update();  // the spin arrows may have changed at either limit
    emit changed();
}

void RangeTimeEdit::commit() {
    set_milliseconds(read_range_time(text()).value_or(value_));
}

QAbstractSpinBox::StepEnabled RangeTimeEdit::stepEnabled() const {
    StepEnabled directions = StepNone;
    if (!isReadOnly()) {
        if (value_ > 0) directions |= StepDownEnabled;
        if (value_ < std::numeric_limits<qint64>::max()) directions |= StepUpEnabled;
    }
    return directions;
}

void RangeTimeEdit::stepBy(int steps) {
    // Arrow keys and the spin buttons change the section under the caret.
    const auto* edit = lineEdit();
    const auto at = edit->hasSelectedText() ? edit->selectionStart() : edit->cursorPosition();
    const QString left = text().left(at);
    const int section = left.contains('.') || left.contains(',') ? 3 : std::min(2, int(left.count(':')));
    constexpr qint64 unit[] = {3600000, 60000, 1000, 1};
    const auto change = steps * unit[section];
    const auto current = read_range_time(text()).value_or(value_);
    set_milliseconds(change > std::numeric_limits<qint64>::max() - current
                         ? std::numeric_limits<qint64>::max() : current + change);
    const int hours = static_cast<int>(text().indexOf(':'));
    const int offsets[] = {0, hours + 1, hours + 4, hours + 7};
    lineEdit()->setSelection(offsets[section], section == 0 ? hours : section == 3 ? 3 : 2);
}

namespace {

// GPU vendor entries in dropdown order (macOS always uses VideoToolbox).
#ifdef __APPLE__
const std::vector<GpuVendor> gpu_vendor_entries{GpuVendor::automatic};
#else
const std::vector<GpuVendor> gpu_vendor_entries{GpuVendor::automatic, GpuVendor::nvidia, GpuVendor::intel,
                                                GpuVendor::amd};
#endif

// Index of `choice` in `choices`, falling back to 0 (Auto).
int index_of(const std::vector<ModelChoice>& choices, const std::string& choice) {
    const auto found = std::find_if(choices.begin(), choices.end(),
                                    [&choice](const ModelChoice& item) { return item.choice == choice; });
    return found == choices.end() ? 0 : static_cast<int>(found - choices.begin());
}

// True if VMAF can run on a GPU (any detected GPU on Windows/Linux; always
// possible on macOS via MoltenVK/Metal, with CPU fallback on failure).
bool vmaf_gpu_possible(const std::vector<GpuVendor>& gpu_vendors) {
#ifdef __APPLE__
    static_cast<void>(gpu_vendors);
    return true;
#else
    return !gpu_vendors.empty();
#endif
}

QSpinBox* option_spin(IntRange range) {
    auto* spin = new QSpinBox;
    spin->setRange(range.min, range.max);
    spin->setValue(range.start);
    spin->setKeyboardTracking(false);  // Commit on Enter/focus-out, not per keystroke.
    return spin;
}

// Align form label columns across multiple QFormLayouts.
void same_label_width(std::initializer_list<QFormLayout*> forms) {
    std::vector<QWidget*> labels;
    int widest = 0;
    for (QFormLayout* form : forms) {
        for (int row = 0; row < form->rowCount(); ++row) {
            if (QLayoutItem* item = form->itemAt(row, QFormLayout::LabelRole); item != nullptr && item->widget()) {
                labels.push_back(item->widget());
                widest = std::max(widest, item->widget()->sizeHint().width());
            }
        }
    }
    for (QWidget* label : labels) {
        label->setMinimumWidth(widest);
    }
}

// Treat a lead string containing ':', '.', or ',' as a timestamp; otherwise frame count.
bool lead_is_time(const QString& text) {
    return text.contains(QLatin1Char(':')) || text.contains(QLatin1Char('.')) || text.contains(QLatin1Char(','));
}

// Returns true if `text` is a valid frame count or parseable timestamp.
bool lead_reads(const QString& text) {
    return !lead_is_time(text) || FrameControls::parse_time(text.trimmed()).has_value();
}

}  // namespace

OptionsPanel::OptionsPanel(const std::vector<GpuVendor>& gpu_vendors, QWidget* parent)
    : QGroupBox(app::tr("Options"), parent), vmaf_gpu_possible_(vmaf_gpu_possible(gpu_vendors)) {
    // Layout: target header, three side-by-side columns (Video preparation,
    // VMAF + CVVDP cards, Performance), and a footer note on score impact.
    auto* layout = new QVBoxLayout(this);
    target_label = new QLabel;
    theme::style(target_label, "color: {muted};");
    target_label->setWordWrap(true);
    layout->addWidget(target_label);

    auto* columns = new QHBoxLayout;
    std::vector<QFormLayout*> forms;
    const auto add_box = [&columns, &forms](const QString& title) {
        auto* box = new QGroupBox(title);
        forms.push_back(new QFormLayout(box));
        columns->addWidget(box, 1);
        return forms.back();
    };
    build_preparation(add_box(app::tr("Video preparation (calculation only)")));
    // Middle column: stacked VMAF and CVVDP cards with aligned label widths.
    auto* metric_box = new QGroupBox;
    theme::set_role(metric_box, "unboxed");
    metric_box->setObjectName("metricSettings");
    auto* metric_column = new QVBoxLayout(metric_box);
    // Zero margins so card tops align with the neighboring QGroupBoxes.
    metric_column->setContentsMargins(QMargins());
    const auto add_card = [&metric_column, &forms](const QString& title, bool takes_spare_height) {
        QBoxLayout* card_layout = nullptr;
        metric_column->addWidget(theme::container("card", false, &card_layout), takes_spare_height ? 1 : 0);
        auto* heading = new QLabel(title);
        theme::set_role(heading, "title");
        card_layout->addWidget(heading);
        auto* form = new QFormLayout;
        card_layout->addLayout(form);
        if (takes_spare_height) {
            card_layout->addStretch(1);  // The rows stay together at the top.
        }
        forms.push_back(form);
        return form;
    };
    QFormLayout* vmaf_form = add_card(QStringLiteral("VMAF"), false);
    QFormLayout* cvvdp_form = add_card(QStringLiteral("CVVDP"), true);  // Ends level with the boxes beside it.
    columns->addWidget(metric_box, 1);
    build_metric_settings(vmaf_form);
    build_cvvdp(cvvdp_form);
    // Align VMAF and CVVDP label columns.
    same_label_width({vmaf_form, cvvdp_form});
    build_performance(add_box(app::tr("Performance")), gpu_vendors);
    layout->addLayout(columns);

    auto* metrics_hint = new QLabel(
        app::tr("Cropping, scaling and film grain here affect scores. Video Compare's tone mapping and playback "
                "resolution are display-only settings and do not change calculated metrics."));
    theme::style(metrics_hint, "color: {muted};");
    metrics_hint->setWordWrap(true);
    layout->addWidget(metrics_hint);
    layout->addStretch(1);

    // Allow long translated labels to wrap and combos to shrink below their
    // widest entry (popups still expand to full width) so non-English locales fit.
    for (QFormLayout* form : forms) {
        form->setRowWrapPolicy(QFormLayout::WrapLongRows);
    }
    for (QComboBox* combo : findChildren<QComboBox*>()) {
        combo->setSizeAdjustPolicy(QComboBox::AdjustToMinimumContentsLengthWithIcon);
        combo->setMinimumContentsLength(12);
    }
}

void OptionsPanel::build_preparation(QFormLayout* form) {
    crop_combo = new QComboBox;
    for (const Choice<CropMode>& mode : crop_mode_choices) {
        crop_combo->addItem(app::tr(mode.label), static_cast<int>(mode.value));
    }
    crop_combo->setItemData(1,
                            app::tr("Auto-detects and crops black bars on the reference only, leaving the test video "
                                    "at its full frame (use when the encode was already cropped)."),
                            Qt::ToolTipRole);
    crop_combo->setItemData(3,
                            app::tr("Disables auto-detection and crops the exact lines entered for each video (like "
                                    "encoder crop settings). Leaving a video at 0 compares its full frame."),
                            Qt::ToolTipRole);
    crop_combo->setToolTip(
        app::tr("Controls whether black letterbox/pillarbox bars are cropped before comparing. Cropping prevents "
                "solid black bars from inflating scores."));
    connect(crop_combo, &QComboBox::currentIndexChanged, this, [this] {
        show_manual_crop();
        emit field_edited(PanelField::crop_mode);
    });
    add_labelled_field(form, app::tr("Black-bar handling:"), crop_combo);
    build_manual_crop(form);

    // Compared range: Time (HH:mm:ss.zzz, 0 = end) or Frames (0-based, -1 = end).
    range_unit_combo = new QComboBox;
    range_unit_combo->addItem(app::tr("Time"));
    range_unit_combo->addItem(app::tr("Frames"));
    connect(range_unit_combo, &QComboBox::currentIndexChanged, this, [this] {
        show_range_unit();
        emit field_edited(PanelField::range_in_frames);
    });
    range_start_edit = new RangeTimeEdit;
    range_end_edit = new RangeTimeEdit;
    connect(range_start_edit, &RangeTimeEdit::changed, this, [this] {
        show_range_unit();
        emit field_edited(PanelField::range_start);
    });
    connect(range_end_edit, &RangeTimeEdit::changed, this, [this] {
        show_range_unit();
        emit field_edited(PanelField::range_end);
    });
    range_first_spin = option_spin({0, std::numeric_limits<int>::max(), 0});
    // -1 ("End") compares through the end of the videos.
    range_last_spin = option_spin({-1, std::numeric_limits<int>::max(), 0});
    range_last_spin->setSpecialValueText(app::tr("End"));
    connect(range_first_spin, &QSpinBox::valueChanged, this, [this] { emit field_edited(PanelField::range_start); });
    connect(range_last_spin, &QSpinBox::valueChanged, this, [this] { emit field_edited(PanelField::range_end); });
    // On a narrow window the end goes below the start, "to" staying beside the start, so that the two boxes line up.
    auto* range_row = new FlowLayout;
    range_row->addWidget(range_unit_combo);
    auto* range_start = new QHBoxLayout;
    range_start->addWidget(range_start_edit);
    range_start->addWidget(range_first_spin);
    range_start->addWidget(new QLabel(app::tr("to")));
    range_row->addLayout(range_start);
    range_row->keep_with_next();
    auto* range_end = new QHBoxLayout;
    range_end->addWidget(range_end_edit);
    range_end->addWidget(range_last_spin);
    range_row->addLayout(range_end);
    auto* range_label = new QLabel(app::tr("Range:"));
    const QString range_tip =
        app::tr("Portion of the videos to compare. In Time mode, enter start and end timestamps "
                "(leave end at 00:00:00.000 to score through the end). In Frames mode, enter "
                "inclusive 0-based frame numbers matching Video Compare.");
    for (QWidget* widget : std::initializer_list<QWidget*>{range_label, range_unit_combo, range_start_edit,
                                                           range_end_edit, range_first_spin, range_last_spin}) {
        widget->setToolTip(range_tip);
    }
    form->addRow(range_label, range_row);
    // A WrappingLabel, as every wrapped text in these forms: a QFormLayout can give a plain one too few lines when
    // its text changes and the form's own size does not (Qt then skips the second pass that counts the lines).
    range_frames_note = new WrappingLabel;
    range_frames_note->setText(app::tr("CVVDP scores whole seconds: its range is rounded to the nearest second."));
    theme::style(range_frames_note, "color: {muted};");
    form->addRow(QString(), range_frames_note);
    // Which of the range's frames are scored: it holds for every metric, so it is not in a metric's card.
    subsample_spin = option_spin(subsample_range);
    connect(subsample_spin, &QSpinBox::valueChanged, this, [this] { emit field_edited(PanelField::n_subsample); });
    subsample_spin->setToolTip(app::tr(
        "Scores 1 out of every N frames to speed up long videos (1 scores every frame, 5 scores every fifth). "
        "Applies to every metric except XPSNR (always scores every frame) and CVVDP (requires every frame and is "
        "disabled above 1)."));
    add_labelled_field(form, app::tr("Frame subsample:"), subsample_spin);
    // Per-side lead inputs: exact frame count or approximate timestamp (for content alignment).
    static const QRegularExpression lead_form(
        QStringLiteral(R"(^\s*(\d{0,12}|(\d{1,4}:[0-5]?\d|\d{1,2}):[0-5]\d([.,]\d{1,3})?|\d{1,6}[.,]\d{1,3})\s*$)"));
    auto* lead_row = new FlowLayout;
    const auto add_lead = [this, lead_row](const QString& label) {
        auto* edit = new QLineEdit;
        edit->setValidator(new QRegularExpressionValidator(lead_form, edit));
        edit->setPlaceholderText(QStringLiteral("0"));
        edit->setMaximumWidth(edit->fontMetrics().horizontalAdvance(QStringLiteral("0:00:00.000")) + 24);
        connect(edit, &QLineEdit::editingFinished, this, [this, edit] { commit_lead(edit); });
        auto* pair = new QHBoxLayout;
        pair->addWidget(new QLabel(label));
        pair->addWidget(edit);
        lead_row->addLayout(pair);
        return edit;
    };
    source_lead_spin = add_lead(app::tr("Reference"));
    test_lead_spin = add_lead(app::tr("Test video"));
    auto* lead_label = new QLabel(app::tr("Start offset:"));
    const QString lead_tip = app::tr(
        "Lines up two videos that don't start on the same frame.\n\n"
        "Frames (whole number): exact number of frames to skip at the start of that video before comparing. "
        "For example, if the test video has 36 extra intro frames, enter 36 under Test video.\n\n"
        "Timestamp (8:00 or 480.5): approximate starting point for a clip cut from the other video. "
        "VideoMetricsLab searches around that time by picture content to find the exact matching frame.\n\n"
        "Frame numbers in the score range, results, and Video Compare still follow the reference video. "
        "Without a range, the overlapping portion after the offsets is scored. When video lengths differ, "
        "automatic alignment fills this in for you.");
    lead_label->setToolTip(Qt::convertFromPlainText(lead_tip, Qt::WhiteSpaceNormal));
    source_lead_spin->setToolTip(lead_label->toolTip());
    test_lead_spin->setToolTip(lead_label->toolTip());
    form->addRow(lead_label, lead_row);
    // Hide frame-mode controls initially (call hide() rather than show_range_unit()
    // before the form has a parent widget so they don't pop up as top-level windows).
    for (QWidget* field : std::initializer_list<QWidget*>{range_first_spin, range_last_spin, range_frames_note}) {
        field->hide();
    }

    scale_algo_combo = new QComboBox;
    for (const std::string_view name : scalers) {
        scale_algo_combo->addItem(qt_text(name));
    }
    scale_algo_combo->setToolTip(
        app::tr("Resampling filter used when scaling a video to match the other's resolution (or in resolution "
                "tests). Bicubic is the standard default; Lanczos preserves sharper detail."));
    connect(scale_algo_combo, &QComboBox::currentIndexChanged, this,
            [this] { emit field_edited(PanelField::scale_algorithm); });
    add_labelled_field(form, app::tr("Scaling algorithm:"), scale_algo_combo);

    scale_direction_combo = new QComboBox;
    // Ordered by scale_direction_choices, followed by "Test both (adds a row)".
    for (const Choice<ScaleDirection>& direction : scale_direction_choices) {
        scale_direction_combo->addItem(app::tr(direction.label));
    }
    scale_direction_combo->addItem(app::tr(scale_both_label));
    scale_direction_combo->setToolTip(
        app::tr("When the reference and test resolutions differ, choose whether to score at the test video's "
                "delivered resolution (reference scaled down to match test — default) or upscale the test video "
                "back to the reference's native resolution.\n\n"
                "\"Test both (adds a row)\" leaves this row unchanged and adds a second row for the same file using "
                "the opposite scaling direction."));
    connect(scale_direction_combo, &QComboBox::currentIndexChanged, this, &OptionsPanel::scale_direction_chosen);
    add_labelled_field(form, app::tr("Resolution mismatch:"), scale_direction_combo);

    // Item data is bool (with/without grain); an invalid-data item at index 0
    // represents "Mixed" or disabled/empty state.
    film_grain_combo = new QComboBox;
    for (const Choice<bool>& grain : film_grain_choices) {
        film_grain_combo->addItem(app::tr(grain.label), grain.value);
    }
    connect(film_grain_combo, &QComboBox::currentIndexChanged, this, [this](int index) {
        if (const QVariant with = film_grain_combo->itemData(index); with.isValid()) {
            emit film_grain_chosen(with.toBool());
        }
    });
    form->addRow(app::tr("Film grain:"), film_grain_combo);
}

void OptionsPanel::show_test_both(const QString& refusal) {
    set_choice_refused(scale_direction_combo, scale_direction_combo->count() - 1, refusal);  // Last item is "Test both".
}

void OptionsPanel::show_film_grain(const std::vector<FilmGrainVideo>& videos) {
    const FilmGrainControl control = film_grain_control(videos);
    const QSignalBlocker blocker(film_grain_combo);
    const bool has_blank = !film_grain_combo->itemData(0).isValid();
    if (!control.with && !has_blank) {
        film_grain_combo->insertItem(0, QString(), QVariant());
    } else if (control.with && has_blank) {
        film_grain_combo->removeItem(0);
    }
    if (!control.with) {
        // Show blank when disabled (tooltip explains why).
        film_grain_combo->setItemText(0, control.enabled ? app::tr("Mixed (the selected videos differ)") : QString());
    }
    film_grain_combo->setCurrentIndex(control.with ? film_grain_combo->findData(*control.with) : 0);
    film_grain_combo->setEnabled(control.enabled);
    film_grain_combo->setToolTip(control.tooltip);
    if (auto* form = qobject_cast<QFormLayout*>(film_grain_combo->parentWidget()->layout())) {
        if (QWidget* label = form->labelForField(film_grain_combo)) {
            label->setToolTip(control.tooltip);
        }
    }
}

void OptionsPanel::build_metric_settings(QFormLayout* form) {
    const auto add_model = [form](const QString& title, const std::vector<ModelChoice>& choices, const QString& tip) {
        auto* combo = new QComboBox;
        for (const ModelChoice& choice : choices) combo->addItem(app::tr(choice.name));
        combo->setToolTip(tip);
        add_labelled_field(form, title, combo);
        return combo;
    };
    model_combo = add_model(
        app::tr("VMAF v0.6.1 model:"), vmaf_model_choices(),
        app::tr("Model used for VMAF v0.6.1. Auto selects the 1080p or 4K model based on the compared frame size "
                "(after cropping and scaling)."));
    connect(model_combo, &QComboBox::currentIndexChanged, this, &OptionsPanel::model_chosen);
    model_v1_combo = add_model(
        app::tr("VMAF v1 model:"), v1_model_choices(),
        app::tr("Netflix bundled model used for VMAF v1. Auto selects the 1080p (3H) or 4K (1.5H) model based on "
                "the compared frame size."));
    connect(model_v1_combo, &QComboBox::currentIndexChanged, this, [this] { emit field_edited(PanelField::model_v1); });
    model_hdr_combo = add_model(
        app::tr("HDR VMAF model:"), hdr_model_choices(),
        app::tr("Netflix bundled model used for HDR VMAF (PQ/HDR10 videos only). Auto selects the 1080p (3H) or 4K "
                "(1.5H) model based on the compared frame size."));
    connect(model_hdr_combo, &QComboBox::currentIndexChanged, this,
            [this] { emit field_edited(PanelField::model_hdr); });
}

void OptionsPanel::build_cvvdp(QFormLayout* form) {
    cvvdp_preset_combo = new QComboBox;
    cvvdp_preset_combo->setToolTip(
        app::tr("Display model used by CVVDP to predict visible differences. Scores depend strongly on the display "
                "model, so only compare videos scored with the same preset.\n\n"
                "New videos use the default preset from Settings; saving a custom preset updates that default."));
    connect(cvvdp_preset_combo, &QComboBox::currentIndexChanged, this, &OptionsPanel::cvvdp_preset_chosen);
    add_labelled_field(form, app::tr("CVVDP display:"), cvvdp_preset_combo);
    cvvdp_display_label = new WrappingLabel;  // As range_frames_note.
    theme::style(cvvdp_display_label, "color: {muted};");
    form->addRow(QString(), cvvdp_display_label);

    auto* buttons = new QHBoxLayout;
    cvvdp_add_button = new QPushButton(app::tr("Add preset"));
    cvvdp_add_button->setToolTip(
        app::tr("Creates a new custom preset starting from the current display settings and sets it as the default "
                "for newly added videos (existing selected videos stay unchanged until you pick it)."));
    connect(cvvdp_add_button, &QPushButton::clicked, this, &OptionsPanel::cvvdp_add_requested);
    cvvdp_edit_button = new QPushButton(app::tr("Edit display"));
    cvvdp_edit_button->setToolTip(
        app::tr("Edit display size, viewing distance, brightness, room light, and other parameters, or save as a new "
                "preset."));
    connect(cvvdp_edit_button, &QPushButton::clicked, this, &OptionsPanel::cvvdp_edit_requested);
    cvvdp_delete_button = new QPushButton(app::tr("Delete preset"));
    cvvdp_delete_button->setToolTip(app::tr("Click twice to delete this custom preset. Videos already using it keep "
                                            "their display settings. Built-in presets cannot be deleted."));
    connect(cvvdp_delete_button, &QPushButton::clicked, this, [this] { on_cvvdp_delete_clicked(); });
    for (QPushButton* button : {cvvdp_add_button, cvvdp_edit_button, cvvdp_delete_button}) {
        buttons->addWidget(button);
    }
    // Two-click delete guard (disarmed if another CVVDP action or preset is chosen).
    cvvdp_delete_guard_ = new ClickTwice(this);
    cvvdp_delete_line = new QLabel;
    cvvdp_delete_line->setObjectName("cvvdpDeleteLine");
    cvvdp_delete_guard_->show_line_in(cvvdp_delete_line);
    buttons->addStretch(1);
    for (QPushButton* other : {cvvdp_add_button, cvvdp_edit_button}) {
        connect(other, &QPushButton::clicked, cvvdp_delete_guard_, &ClickTwice::disarm);
    }
    connect(cvvdp_preset_combo, &QComboBox::currentIndexChanged, cvvdp_delete_guard_, &ClickTwice::disarm);
    form->addRow(QString(), buttons);
    form->addRow(cvvdp_delete_line);  // Full width below the buttons.

    cvvdp_other_button = new QPushButton(app::tr("Also score CVVDP on"));
    cvvdp_other_button->setToolTip(
        app::tr("Adds a second row for each selected video to score CVVDP on another display preset without "
                "recalculating other metrics. Exported results include all displays for each video."));
    connect(cvvdp_other_button, &QPushButton::clicked, this, &OptionsPanel::cvvdp_other_display_requested);
    auto* other = new QHBoxLayout;
    other->addWidget(cvvdp_other_button);
    other->addStretch(1);
    form->addRow(QString(), other);

    cvvdp_resize_check = new QCheckBox(app::tr("Scale the video to fill the display"));
    cvvdp_resize_check->setToolTip(
        app::tr("Off (official default): displays the video 1:1 in pixels (a 1080p video covers a quarter of a 4K "
                "screen). On: scales the video to fill the display while preserving aspect ratio.\n\n"
                "Stored per video; changing display presets does not alter this checkbox."));
    // Use checkStateChanged (not toggled) so clicking a PartiallyChecked box emits Checked.
    connect(cvvdp_resize_check, &QCheckBox::checkStateChanged, this, [this](Qt::CheckState state) {
        if (state != Qt::PartiallyChecked) {
            emit cvvdp_resize_toggled(state == Qt::Checked);
        }
    });
    form->addRow(QString(), cvvdp_resize_check);
}

void OptionsPanel::build_performance(QFormLayout* form, const std::vector<GpuVendor>& gpu_vendors) {
    gpu_checkbox = new QCheckBox(app::tr("Use GPU decoding"));
#ifdef __APPLE__
    gpu_checkbox->setToolTip(app::tr(
        "Uses Apple's hardware media engine (VideoToolbox) when supported by the codec: all bit depths for "
        "SSIMULACRA2, Butteraugli, and CVVDP; 10-bit and 12-bit videos for VMAF, PSNR, SSIM, XPSNR, resolution "
        "tests, and black-bar detection (8-bit decodes faster on the CPU). Unsupported formats fall back to the CPU "
        "automatically."));
#else
    gpu_checkbox->setToolTip(
        app::tr("Hardware-decodes both the reference and test video when supported by your GPU. Each video falls "
                "back to CPU decoding independently if its format isn't supported."));
#endif
    gpu_checkbox->setChecked(true);
    gpu_vendor_combo = new QComboBox;
#ifdef __APPLE__
    gpu_vendor_combo->addItem(app::tr("Apple (VideoToolbox)"));
#else
    for (const GpuVendor vendor : gpu_vendor_entries) {
        gpu_vendor_combo->addItem(vendor == GpuVendor::automatic ? app::tr("Auto-detect") : qt_text(maker_name(vendor)));
    }
#endif
    gpu_vendor_combo->setToolTip(
        app::tr("Which GPU hardware decoder to use when multiple GPUs are present. Auto-detect picks the best "
                "available decoder."));
    connect(gpu_checkbox, &QCheckBox::toggled, gpu_vendor_combo, &QWidget::setEnabled);
    connect(gpu_checkbox, &QCheckBox::toggled, this, [this] { emit field_edited(PanelField::gpu); });
    connect(gpu_vendor_combo, &QComboBox::currentIndexChanged, this, [this] { emit field_edited(PanelField::gpu); });
    auto* gpu_row = new QHBoxLayout;
    gpu_row->addWidget(gpu_checkbox);
    gpu_row->addWidget(gpu_vendor_combo);
    auto* gpu_label = new QLabel(app::tr("GPU decode:"));
    gpu_label->setToolTip(gpu_checkbox->toolTip());
    form->addRow(gpu_label, gpu_row);

    build_devices(form, gpu_vendors);

    QStringList names;
    for (const GpuVendor vendor : gpu_vendors) {
        names.append(qt_text(vendor_label(vendor)));
    }
#ifdef __APPLE__
    // On Apple silicon, display the chip name when no discrete vendor was listed.
    if (const std::string chip = platform::chip_name(); names.isEmpty() && chip.starts_with("Apple")) {
        names.append(qt_text(chip));
    }
#endif
    if (!names.isEmpty()) {
        form->addRow(QString(), new QLabel(app::ntr("Detected GPU: {names}", "Detected GPUs: {names}", names.size(),
                                                    {{"names", names.join(", ")}})));
    }

    threads_spin = option_spin(threads_range);
    threads_spin->setSpecialValueText(app::tr("Auto"));
    connect(threads_spin, &QSpinBox::valueChanged, this, [this] { emit field_edited(PanelField::n_threads); });
    threads_spin->setToolTip(
        app::tr("How many CPU threads calculate each metric that runs on the CPU. Video decoding is not affected, and "
                "the scores do not change.\n\nAuto picks a suitable number for each metric."));
    add_labelled_field(form, app::tr("CPU threads:"), threads_spin);
}

void OptionsPanel::build_manual_crop(QFormLayout* form) {
    // Top/Bottom/Left/Right edge crop inputs for Manual mode (4:2:0 requires even lines).
    manual_crop_box = new QWidget;
    auto* grid = new QGridLayout(manual_crop_box);
    grid->setContentsMargins(0, 0, 0, 0);
    const QStringList edges{app::tr("Top"), app::tr("Bottom"), app::tr("Left"), app::tr("Right")};
    for (int column = 0; column < edges.size(); ++column) {
        grid->addWidget(new QLabel(edges[column]), 0, column + 1);
    }
    const auto add_row = [&](int row, const QString& label, std::array<QSpinBox*, 4>& spins, bool source) {
        grid->addWidget(new QLabel(label), row, 0);
        for (std::size_t column = 0; column < spins.size(); ++column) {
            auto* spin = option_spin(crop_edge_range);
            spin->setSingleStep(2);  // Round odd typed values up in read_options() for 4:2:0.
            connect(spin, &QSpinBox::valueChanged, this,
                    [this, field = manual_crop_field(source, column)] { emit field_edited(field); });
            grid->addWidget(spin, row, static_cast<int>(column) + 1);
            spins[column] = spin;
        }
    };
    add_row(1, app::tr("Reference"), source_crop_spins, true);
    add_row(2, app::tr("Test video"), test_crop_spins, false);
    manual_crop_box->setToolTip(app::tr("Pixels to crop from each edge (even numbers only), matching encoder crop "
                                        "settings. For example, if the test video was already cropped by 22 pixels "
                                        "top and bottom, enter Top 22 and Bottom 22 for Reference, and 0 for Test "
                                        "video."));
    form->addRow(QString(), manual_crop_box);
    // Call hide() directly before parenting so the widget doesn't flash as a window.
    manual_crop_box->hide();
}

void OptionsPanel::show_manual_crop() {
    manual_crop_box->setVisible(crop_combo->currentData().toInt() == static_cast<int>(CropMode::manual));
}

void OptionsPanel::show_range_unit() {
    // Toggle Time vs. Frames inputs and show the CVVDP whole-second rounding note when relevant.
    const bool frames = range_unit_combo->currentIndex() == 1;
    range_start_edit->setVisible(!frames);
    range_end_edit->setVisible(!frames);
    range_first_spin->setVisible(frames);
    range_last_spin->setVisible(frames);
    const bool part_of_a_second =
        range_start_edit->milliseconds() % 1000 != 0 || range_end_edit->milliseconds() % 1000 != 0;
    range_frames_note->setVisible(frames || part_of_a_second);
}

void OptionsPanel::commit_typed_values() {
    for (QAbstractSpinBox* box : findChildren<QAbstractSpinBox*>()) {
        if (auto* time = qobject_cast<RangeTimeEdit*>(box)) time->commit();
        else box->interpretText();
    }
    // Commit any modified lead inputs (for F5 / auto-start where focus didn't leave the field).
    commit_lead(source_lead_spin);
    commit_lead(test_lead_spin);
}

void OptionsPanel::commit_lead(QLineEdit* edit) {
    // Emit only if modified and valid (invalid timestamps must not overwrite existing leads with 0).
    if (!edit->isModified() || !edit->hasAcceptableInput() || !lead_reads(edit->text())) {
        return;
    }
    edit->setModified(false);
    emit field_edited(edit == source_lead_spin ? PanelField::source_lead_frames : PanelField::test_lead_frames);
}

OptionsPanel::Selection::Selection(std::initializer_list<VmafOptions> rows) {
    devices.reserve(rows.size());
    for (const auto& row : rows) add(row);
}

void OptionsPanel::Selection::add(const VmafOptions& row) {
    devices.push_back(row.devices);
    vmaf = vmaf || row.switches.on("vmaf");
    v1 = v1 || row.switches.on("vmaf_v1");
    hdr = hdr || row.switches.on("vmaf_hdr");
}

void OptionsPanel::show_options(const VmafOptions& options, Selection selected) {
    model_combo->setCurrentIndex(index_of(vmaf_model_choices(), options.model_choice));
    custom_model_path = options.custom_model_path;
    model_v1_combo->setCurrentIndex(index_of(v1_model_choices(), options.model_choice_v1));
    model_hdr_combo->setCurrentIndex(index_of(hdr_model_choices(), options.model_choice_hdr));

    gpu_checkbox->setChecked(options.gpu_decode);
    const auto vendor = std::find(gpu_vendor_entries.begin(), gpu_vendor_entries.end(), options.gpu_vendor);
    gpu_vendor_combo->setCurrentIndex(
        vendor == gpu_vendor_entries.end() ? 0 : static_cast<int>(vendor - gpu_vendor_entries.begin()));
    gpu_vendor_combo->setEnabled(options.gpu_decode);

    // The displayed row drives the device controls and counts toward a mixed selection.
    if (selected.devices.empty() || selected.devices.front() != options.devices) {
        selected.devices.insert(selected.devices.begin(), options.devices);
    }
    show_devices(std::move(selected.devices));

    crop_combo->setCurrentIndex(std::max(0, crop_combo->findData(static_cast<int>(options.crop_mode))));
    const auto show_edges = [](const std::array<QSpinBox*, 4>& spins, const CropEdges& edges) {
        const std::array<int, 4> lines{edges.top, edges.bottom, edges.left, edges.right};
        for (std::size_t i = 0; i < spins.size(); ++i) {
            if (!spins[i]->hasFocus()) {
                spins[i]->setValue(lines[i]);
            }
        }
    };
    show_edges(source_crop_spins, options.manual_source_crop);
    show_edges(test_crop_spins, options.manual_test_crop);
    show_manual_crop();
    const auto can_show = [this](const QAbstractSpinBox* box) { return !keep_typing || !box->hasFocus(); };
    if (can_show(threads_spin)) {
        threads_spin->setValue(options.n_threads);
    }
    if (can_show(subsample_spin)) {
        subsample_spin->setValue(options.n_subsample);
    }
    scale_algo_combo->setCurrentIndex(
        std::max(0, scale_algo_combo->findText(QString::fromStdString(options.scale_algorithm))));
    scale_direction_combo->setCurrentIndex(
        static_cast<int>(choice_of(scale_direction_choices, options.scale_direction) - scale_direction_choices.data()));

    const bool in_frames = options.range_unit == RangeUnit::frames;
    range_unit_combo->setCurrentIndex(in_frames ? 1 : 0);
    const long long time_start = in_frames ? 0 : options.range_time_ms(options.range_start);
    const long long time_end = in_frames ? 0 : options.range_time_ms(options.range_end);
    if (can_show(range_start_edit)) {
        range_start_edit->set_milliseconds(time_start);
    }
    if (can_show(range_end_edit)) {
        range_end_edit->set_milliseconds(time_end);
    }
    if (can_show(range_first_spin)) {
        const long long first = in_frames ? options.range_start : 0;
        const long long limit = range_first_spin->maximum();
        range_first_spin->setValue(static_cast<int>(std::clamp(first, 0LL, limit)));
    }
    if (can_show(range_last_spin)) {
        const long long end = in_frames ? options.range_end : 0;
        const long long limit = range_last_spin->maximum() + 1LL;
        range_last_spin->setValue(static_cast<int>(std::clamp(end, 0LL, limit) - 1));
    }
    show_range_unit();  // Refresh CVVDP whole-second note for sub-second times.
    // Show approximate timestamp if set; otherwise exact frame count.
    const auto lead_text = [](double near, long long frames) {
        return near > 0 ? FrameControls::time_text(near) : QString::number(std::max(0LL, frames));
    };
    if (!keep_typing || !source_lead_spin->hasFocus()) {
        source_lead_spin->setText(lead_text(options.source_lead_near, options.leads.source));
    }
    if (!keep_typing || !test_lead_spin->hasFocus()) {
        test_lead_spin->setText(lead_text(options.test_lead_near, options.leads.test));
    }

    model_combo->setEnabled(selected.vmaf);
    model_v1_combo->setEnabled(selected.v1);
    model_hdr_combo->setEnabled(selected.hdr);
}

namespace {

// The tooltip of a metric the Vulkan engine calculates in libvmaf's place; `agreement` says how its scores compare.
QString engine_tooltip(const QString& agreement) {
    return app::tr("GPU runs this metric in VideoMetricsLab's Vulkan engine (MoltenVK on macOS), falling back to "
                   "CPU if unsupported or on error. CPU runs it in libvmaf.") +
           " " + agreement + " " + app::tr("Saved scores are reused across both.");
}

// The tooltip of a metric that Vship scores, for a box with the original Vships (`originals`) and the CPU (`cpu`).
QString vship_tooltip(bool originals, bool cpu) {
    QString text = app::tr("GPU runs this metric in Vship-fast, VideoMetricsLab's own version of Vship: the fastest and "
                           "most accurate.");
    if (originals) {
        text += " " + app::tr("Vship Vulkan, Vship HIP (AMD), and Vship CUDA (NVIDIA) are the original Vship, for GPU "
                              "drivers that have trouble with Vship-fast.");
    }
    text += " " + (cpu ? app::tr("CPU is much slower; it is also used if the GPU fails.")
                       : app::tr("This metric needs a GPU."));
    if (originals || cpu) {
        text += "\n\n" + app::tr("Their scores differ slightly and are saved separately (the original Vships share "
                                 "theirs): switching shows those saved, or calculates them on the next run.");
    }
    return text;
}

// The tooltip of `metric`'s box, which lists `devices`.
QString device_tooltip(const MetricDefinition& metric, const std::vector<MetricDevice>& devices) {
    const QString vmafs = engine_tooltip(app::tr("GPU and CPU scores agree within 0.001 per frame."));
    const QString exactly = app::tr("GPU and CPU scores are bit-identical.");
    const QString millionths = app::tr("GPU and CPU scores agree within a few millionths.");
    switch (metric.scorer) {
    case MetricScorer::vmaf_model:
    case MetricScorer::hdr_vmaf: return vmafs;
    case MetricScorer::vmaf_of_planes:
        return app::tr("This is for the U and V scores: the Y score is VMAF v0.6.1's, calculated where VMAF is.") +
               "\n\n" + vmafs;
    case MetricScorer::structural:
        return app::tr("GPU runs this metric with Vulkan (MoltenVK on macOS), falling back to CPU if unsupported or on "
                       "error. GPU and CPU scores agree within a ten-thousandth.") +
               " " + app::tr("Saved scores are reused across both.");
    case MetricScorer::vship_or_cpu:
    case MetricScorer::vship_only:
        return vship_tooltip(std::ranges::find(devices, MetricDevice::vship) != devices.end(),
                             std::ranges::find(devices, MetricDevice::cpu) != devices.end());
    default: break;
    }
    const std::string_view key = metric.key;
    const bool in_whole_numbers = (key.starts_with("psnr") && key != "psnr_hvs") || key == "xpsnr" || key == "cambi";
    return engine_tooltip(in_whole_numbers ? exactly : millionths);
}

// What `metric_key`'s box lists: the original Vships that are in this package and can use one of `gpu_vendors`, and the
// CPU last.
std::vector<MetricDevice> listed_devices(std::string_view metric_key, const std::vector<GpuVendor>& gpu_vendors) {
    std::vector<MetricDevice> devices = devices_of_metric(metric_key);
    std::erase_if(devices, [&gpu_vendors](MetricDevice device) {
        const VshipBuild build = build_of_device(device);
        const GpuVendor needed = vship_build_vendor(build);
        return build != VshipBuild::fast &&
               (!vship_build_bundled(build) ||
                (needed != GpuVendor::none && std::ranges::find(gpu_vendors, needed) == gpu_vendors.end()));
    });
    std::ranges::stable_partition(devices, [](MetricDevice device) { return device != MetricDevice::cpu; });
    return devices;
}

void add_device(QComboBox& combo, MetricDevice device) {
    combo.addItem(metric_device_name(device), static_cast<int>(device));
}

// Selects `device`, adding it if the box does not list it (chosen on a PC with another GPU).
void show_device(QComboBox& combo, MetricDevice device) {
    if (combo.findData(static_cast<int>(device)) < 0) {
        add_device(combo, device);
    }
    combo.setCurrentIndex(combo.findData(static_cast<int>(device)));
}

MetricDevice shown_device(const QComboBox& combo) { return static_cast<MetricDevice>(combo.currentData().toInt()); }

// What GPU or CPU above the list stands for: every metric on it that can be (CVVDP needs a GPU).
DeviceChoices all_on(MetricDevice device) {
    DeviceChoices choices;
    choices.set_all(device);
    return choices;
}

// The entries of metrics_device_combo.
enum DeviceEntry { gpu_entry, cpu_entry, custom_entry };

// A list as high as its rows, up to `most` pixels; it scrolls beyond that.
class ShortList : public QScrollArea {
public:
    ShortList(QWidget* rows, int most) : most_(most) {
        setFrameShape(QFrame::NoFrame);
        setWidgetResizable(true);
        setHorizontalScrollBarPolicy(Qt::ScrollBarAlwaysOff);
        setFocusPolicy(Qt::NoFocus);
        setWidget(rows);
        rows->setAutoFillBackground(false);  // The card's background shows through.
        viewport()->setAutoFillBackground(false);
        rows->installEventFilter(this);
    }

protected:
    void resizeEvent(QResizeEvent* event) override {
        QScrollArea::resizeEvent(event);
        fit();
    }
    bool eventFilter(QObject* watched, QEvent* event) override {
        if (watched == widget() && event->type() == QEvent::LayoutRequest) {
            fit();  // A row was shown, hidden or renamed.
        }
        return QScrollArea::eventFilter(watched, event);
    }

private:
    void fit() {
        // The rows' height at the whole width: the scroll bar, once it shows, makes them only higher.
        const int rows = std::max(widget()->layout()->totalHeightForWidth(width()), widget()->minimumSizeHint().height());
        setVerticalScrollBarPolicy(rows > most_ ? Qt::ScrollBarAlwaysOn : Qt::ScrollBarAlwaysOff);
        setFixedHeight(std::min(rows, most_));
    }

    int most_;
};

}  // namespace

void OptionsPanel::build_devices(QFormLayout* form, const std::vector<GpuVendor>& gpu_vendors) {
    performance_form_ = form;
    metrics_device_combo = new QComboBox;
    metrics_device_combo->addItems({app::tr("GPU (recommended)"), QStringLiteral("CPU"), app::tr("Custom")});
    metrics_device_combo->setEnabled(vmaf_gpu_possible_);
    metrics_device_combo->setToolTip(
        vmaf_gpu_possible_
            ? app::tr("Chooses where metrics run. GPU runs every supported metric on the GPU and falls back to CPU "
                      "for unsupported formats. CPU runs all metrics on the CPU except CVVDP (which requires a GPU). "
                      "Custom lets you pick a device for each metric individually.")
            : app::tr("No GPU was found: metrics run on the CPU, and CVVDP is unavailable."));
    connect(metrics_device_combo, &QComboBox::currentIndexChanged, this, &OptionsPanel::choose_metrics_device);
    add_labelled_field(form, app::tr("Calculate metrics on:"), metrics_device_combo);

    auto* rows = new QWidget;
    auto* grid = new QGridLayout(rows);
    grid->setContentsMargins(0, 0, 0, 0);
    grid->setColumnStretch(0, 1);
    for (const std::string_view key : metrics_with_a_device()) {
        const MetricDefinition& metric = metric_definition(key);
        const std::vector<MetricDevice> devices = listed_devices(key, gpu_vendors);
        auto* combo = new QComboBox;
        for (const MetricDevice device : devices) {
            add_device(*combo, device);
        }
        combo->setToolTip(device_tooltip(metric, devices));
        connect(combo, &QComboBox::currentIndexChanged, this, [this, key] { on_device_chosen(key); });
        auto* label = new QLabel(qt_text(metric.short_label));
        label->setWordWrap(true);
        label->setBuddy(combo);
        label->setToolTip(combo->toolTip());
        const int row = grid->rowCount();
        grid->addWidget(label, row, 0);
        grid->addWidget(combo, row, 1);
        device_rows[key] = {.label = label, .combo = combo};
    }
    constexpr double rows_shown = 6.5;  // Half a row more shows that there are more.
    const int row_height = metrics_device_combo->sizeHint().height() + grid->spacing();
    device_list = new ShortList(rows, static_cast<int>(rows_shown * row_height));
    form->addRow(device_list);
    show_devices({DeviceChoices{}});
}

void OptionsPanel::show_devices(std::vector<DeviceChoices> chosen) {
    chosen_devices_ = std::move(chosen);
    const DeviceChoices shown = vmaf_gpu_possible_ ? chosen_devices_.front() : all_on(MetricDevice::cpu);
    for (const auto& [key, row] : device_rows) {
        const QSignalBlocker blocked(row.combo);
        show_device(*row.combo, shown.of(key));
    }
    show_metrics_device();
}

void OptionsPanel::show_metrics_device() {
    // GPU or CPU where that is what every metric in the table has, in every video selected.
    const auto all_have = [this](MetricDevice device) {
        const DeviceChoices wanted = all_on(device);
        return std::ranges::all_of(device_rows, [&](const auto& entry) {
            const auto& [key, row] = entry;
            return !row.listed || std::ranges::all_of(chosen_devices_, [&](const DeviceChoices& choices) {
                return choices.of(key) == wanted.of(key);
            });
        });
    };
    const bool gpu = all_have(MetricDevice::gpu);
    const bool custom = vmaf_gpu_possible_ && (custom_chosen_ || (!gpu && !all_have(MetricDevice::cpu)));
    const QSignalBlocker blocked(metrics_device_combo);
    metrics_device_combo->setCurrentIndex(custom ? custom_entry : vmaf_gpu_possible_ && gpu ? gpu_entry : cpu_entry);
    performance_form_->setRowVisible(device_list, custom);
}

void OptionsPanel::choose_metrics_device(int index) {
    custom_chosen_ = index == custom_entry;
    if (custom_chosen_) {
        show_metrics_device();  // The choices stay as they are, now listed.
        return;
    }
    show_devices({all_on(index == gpu_entry ? MetricDevice::gpu : MetricDevice::cpu)});
    for (const std::string_view key : metrics_with_a_device()) {
        emit field_edited(device_field(key));
    }
}

void OptionsPanel::on_device_chosen(std::string_view metric_key) {
    const auto device = shown_device(*device_rows.at(metric_key).combo);
    for (DeviceChoices& choices : chosen_devices_) {
        choices.set(metric_key, device);
    }
    custom_chosen_ = true;  // The list stays open, also once all its choices are the same.
    emit field_edited(device_field(metric_key));
}

void OptionsPanel::show_device_rows(const std::function<bool(std::string_view)>& listed) {
    for (auto& [key, row] : device_rows) {
        // VMAF YUV's Y is VMAF's score, so VMAF's choice counts with it too.
        row.listed = listed(key) || (key == "vmaf" && listed("vmaf_yuv"));
        row.label->setVisible(row.listed);
        row.combo->setVisible(row.listed);
    }
    show_metrics_device();
}

void OptionsPanel::on_cvvdp_delete_clicked() {
    const QString name = cvvdp_preset_combo->currentData().toString();
    if (name.isEmpty()) {
        return;
    }
    if (cvvdp_delete_guard_->armed() != nullptr && name != cvvdp_delete_armed_) {
        cvvdp_delete_guard_->disarm();
    }
    cvvdp_delete_armed_ = name;
    if (cvvdp_delete_guard_->click(cvvdp_delete_button,
                                   app::tr("Click again to delete \"{name}\".", {{"name", name}}))) {
        emit cvvdp_delete_requested();
    }
}

void OptionsPanel::show_cvvdp(const std::vector<CvvdpSettings>& selected, const std::string& preferred,
                              const std::string& user_presets_json, bool automatic) {
    const CvvdpSettings& settings = selected.front();
    bool mixed_display = false;
    bool mixed_resize = false;
    if (selected.size() > 1) {
        const auto first = settings.display.canonical();
        for (std::size_t i = 1; i < selected.size() && !(mixed_display && mixed_resize); ++i) {
            mixed_resize |= selected[i].resize_to_display != settings.resize_to_display;
            if (mixed_display) continue;
            const auto next = selected[i].display.canonical();
            // The editor distinguishes signed zero in the two fields that allow zero, as saved JSON does.
            mixed_display = next != first || std::signbit(next.ambient_lux) != std::signbit(first.ambient_lux) ||
                            std::signbit(next.reflectivity) != std::signbit(first.reflectivity);
        }
    }
    std::optional<CvvdpPreset> match;
    {
        const QSignalBlocker blocked(cvvdp_preset_combo);
        cvvdp_preset_combo->clear();
        // Empty string data represents "Automatic".
        cvvdp_preset_combo->addItem(automatic_cvvdp_label(), QString(""));
        cvvdp_preset_combo->setItemData(
            0, app::tr("The SDR or the HDR display, as the reference video is: the official tool's 'standard_4k' or "
                       "'standard_hdr_pq'."),
            Qt::ToolTipRole);
        const auto presets = cvvdp_presets(user_presets_json);
        for (const auto& preset : presets) {
            cvvdp_preset_combo->addItem(preset_label(preset), QString::fromStdString(preset.name));
            cvvdp_preset_combo->setItemData(cvvdp_preset_combo->count() - 1,
                                            preset.description.empty() ? app::tr("Your saved preset.")
                                                                       : app::tr(preset.description.c_str()),
                                            Qt::ToolTipRole);
        }
        if (!mixed_display) {
            match = matching_cvvdp_preset(settings, presets, preferred);
        }
        if (automatic && !mixed_display) {
            cvvdp_preset_combo->setCurrentIndex(0);
        } else if (mixed_display) {
            cvvdp_preset_combo->addItem(app::tr("Mixed (the selected videos use different displays)"), QVariant());
            cvvdp_preset_combo->setCurrentIndex(cvvdp_preset_combo->count() - 1);
        } else if (!match) {
            cvvdp_preset_combo->addItem(app::tr("Custom (not saved as a preset)"), QVariant());
            cvvdp_preset_combo->setCurrentIndex(cvvdp_preset_combo->count() - 1);
        } else {
            cvvdp_preset_combo->setCurrentIndex(cvvdp_preset_combo->findData(QString::fromStdString(match->name)));
        }
    }
    cvvdp_delete_button->setEnabled(!automatic && match && !match->builtin);
    if (!cvvdp_delete_button->isEnabled() || cvvdp_preset_combo->currentData().toString() != cvvdp_delete_armed_) {
        cvvdp_delete_guard_->disarm();  // Disarm if the armed preset is no longer selected.
    }
    QString description = mixed_display ? app::tr("The selected videos use different displays; choosing a preset "
                                                  "sets them all.")
                                        : display_description(settings.display);
    if (automatic && !mixed_display && match) {
        description = preset_label(*match) + ": " + description;
    }
    if (cvvdp_display_label->text() != description) {
        cvvdp_display_label->clear_text();  // As high as this text, not as the longest before it.
        cvvdp_display_label->set_text(description);
    }
    const QSignalBlocker blocked(cvvdp_resize_check);
    cvvdp_resize_check->setTristate(mixed_resize);
    cvvdp_resize_check->setCheckState(mixed_resize                 ? Qt::PartiallyChecked
                                      : settings.resize_to_display ? Qt::Checked
                                                                   : Qt::Unchecked);
}

VmafOptions OptionsPanel::read_options() const {
    VmafOptions options;
    options.model.clear();  // Resolved per video at run start once dimensions are known.
    options.model_choice = vmaf_model_choices()[static_cast<std::size_t>(model_combo->currentIndex())].choice;
    options.model_choice_v1 = v1_model_choices()[static_cast<std::size_t>(model_v1_combo->currentIndex())].choice;
    options.model_choice_hdr = hdr_model_choices()[static_cast<std::size_t>(model_hdr_combo->currentIndex())].choice;
    options.custom_model_path = custom_model_path;
    options.n_threads = threads_spin->value();
    options.n_subsample = subsample_spin->value();
    options.scale_algorithm = scale_algo_combo->currentText().toStdString();
    // "Test both" (index 2) is an action, not a value; fall back to default direction.
    const auto direction = static_cast<std::size_t>(scale_direction_combo->currentIndex());
    options.scale_direction = scale_direction_choices[direction < scale_direction_choices.size() ? direction : 0].value;
    if (range_unit_combo->currentIndex() == 1) {
        options.range_unit = RangeUnit::frames;
        options.range_start = range_first_spin->value();
        options.range_end = range_last_spin->value() + 1LL;  // Exclusive end; -1 ("End") maps to 0.
    } else {
        options.set_time_range(range_start_edit->milliseconds(), range_end_edit->milliseconds());
    }
    // Parse integer frame count or approximate timestamp (for content alignment).
    const auto read_lead = [](const QLineEdit* edit, long long& frames, double& near) {
        const QString text = edit->text().trimmed();
        frames = 0;
        near = 0.0;
        if (lead_is_time(text)) {
            near = std::max(0.0, FrameControls::parse_time(text).value_or(0.0));
        } else {
            frames = std::max(0LL, text.toLongLong());
        }
    };
    read_lead(source_lead_spin, options.leads.source, options.source_lead_near);
    read_lead(test_lead_spin, options.leads.test, options.test_lead_near);
    options.gpu_decode = gpu_checkbox->isChecked();
    options.gpu_vendor = gpu_vendor_for(gpu_checkbox->isChecked(),
                                        gpu_vendor_entries[static_cast<std::size_t>(gpu_vendor_combo->currentIndex())]);
    for (const auto& [key, row] : device_rows) {
        options.devices.set(key, shown_device(*row.combo));
    }
    options.crop_mode = static_cast<CropMode>(crop_combo->currentData().toInt());
    const auto edges = [](const std::array<QSpinBox*, 4>& spins) {
        const auto even_up = [](const QSpinBox* spin) { return even_crop_edge(spin->value()).lines; };
        return CropEdges{even_up(spins[0]), even_up(spins[1]), even_up(spins[2]), even_up(spins[3])};
    };
    options.manual_source_crop = edges(source_crop_spins);
    options.manual_test_crop = edges(test_crop_spins);
    return options;
}

}  // namespace vml::app
