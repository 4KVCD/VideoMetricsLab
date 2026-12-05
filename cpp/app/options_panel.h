// The Options panel of the Videos tab (the Python app's
// vmaf_app/ui/options_panel.py): the settings of the videos selected in the
// table.
//
// The panel shows a video's options (show_options, show_cvvdp) and reads
// them back (read_options). It decides nothing about the rows itself: each
// control the user edits is reported to the window with a signal, and the
// window applies the change to the selected rows. Which metrics a video
// calculates is not here: it is ticked in the table's own columns.
#pragma once

#include <QGroupBox>
#include <QString>

#include <array>
#include <functional>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "vml/cvvdp.h"
#include "vml/model_select.h"
#include "vml/options.h"
#include "vml/video.h"

class QCheckBox;
class QComboBox;
class QFormLayout;
class QLabel;
class QPushButton;
class QLineEdit;
class QSpinBox;
class QTimeEdit;

namespace vml::app {

class ClickTwice;

// A selected row's video as the Film grain dropdown sees it.
struct FilmGrainVideo {
    const VideoInfo* info = nullptr;  // nothing: not read yet
    bool resolution_test = false;     // its video is the reference, chosen with it at Calculate metrics
    bool twinned = false;             // a film grain twin row, or the row one was made from: its choice is held
};

// What the Film grain dropdown shows for the selected videos: whether it can
// be used (a video with film grain it can be scored with or without), the
// choice they share (nothing: they differ, or none has one to make), and why.
struct FilmGrainControl {
    bool enabled = false;
    std::optional<bool> with;
    QString tooltip;
};
FilmGrainControl film_grain_control(const std::vector<FilmGrainVideo>& videos);

// One of Manual's eight crop boxes: a video's crops and one edge of them.
// Each box reports its own field ("manual_crop:test:left"), so that an edit
// made with several rows selected changes that edge only, not the other
// seven crops, which the rows may not share.
struct ManualCropBox {
    CropEdges VmafOptions::*video;
    int CropEdges::*edge;

    int& in(VmafOptions& options) const { return (options.*video).*edge; }
    int in(const VmafOptions& options) const { return (options.*video).*edge; }
};
// The box a field_edited field names; nothing for another field.
std::optional<ManualCropBox> manual_crop_box_of(const QString& field);

class OptionsPanel : public QGroupBox {
    Q_OBJECT

public:
    // `gpu_vendors`: the GPUs found on this PC. Without one, VMAF can only
    // be calculated on the CPU.
    explicit OptionsPanel(const std::vector<GpuVendor>& gpu_vendors, QWidget* parent = nullptr);

    // Shows `options` (the first selected video's) in the controls, and
    // `selected` every selected video's options, which decide what can be
    // edited. The window ignores its own handlers while this runs.
    void show_options(const VmafOptions& options, const std::vector<VmafOptions>& selected);
    // "Test both (adds a row)" offered, or, with `refusal` (translated),
    // disabled with why it would add nothing for the selected videos beside
    // it in the open list (row_additions.h).
    void show_test_both(const QString& refusal);
    // Set while the rows shown are the ones already shown: show_options then
    // leaves alone the number or time being typed, which is not yet a value.
    bool keep_typing = false;
    // Takes what is typed in the number and time boxes, and the Lead boxes, as
    // their values. A click on Calculate has already done so by taking the
    // focus (on macOS too, under the Fusion style main.cpp sets there); F5
    // leaves the focus where it is, and a run that waited for saved scores or
    // a GPU check starts with no click: a box may be in use then.
    void commit_typed_values();
    // The VMAF GPU/CPU choice as a run would take it: CPU when there is no
    // GPU, whatever the video is set to.
    void show_vmaf_backend(bool on_gpu);
    // CAMBI's, CIEDE2000's and MS-SSIM's GPU/CPU choices (metric_gpu_routes) as `options` set them, CPU when there
    // is no GPU.
    void show_metric_routes(const VmafOptions& options);
    // Each of those rows shown only while its metric is (`listed`: shown in the table, MS-SSIM's with MS-SSIM
    // YUV's too).
    void show_metric_route_rows(const std::function<bool(std::string_view)>& listed);
    // Shows the selected videos' CVVDP settings: the preset they match (or
    // "Custom"), or "Automatic" when their displays all follow the reference
    // (`automatic`), the display in one line, and the resize box. `preferred`
    // is the preset the first one was given, to tell apart presets with the
    // same display; `user_presets_json` the user's own (Settings').
    //
    // Videos that differ show as "Mixed" in the dropdown and a partly ticked
    // box. Don't show only the first video's values: choosing the preset it
    // already has, or clicking the box, would then do nothing for the other
    // videos, or set them the wrong way round.
    void show_cvvdp(const std::vector<CvvdpSettings>& selected, const std::string& preferred,
                    const std::string& user_presets_json, bool automatic);
    // Shows the selected videos' film grain choice (film_grain_control).
    void show_film_grain(const std::vector<FilmGrainVideo>& videos);

    // The options the controls show. The metrics are not in the panel: the
    // window sets them, from the table's column headings.
    VmafOptions read_options() const;

    // The model file chosen for "Custom model file...", until it is applied
    // to the rows.
    std::string custom_model_path;

    // The controls. Public, as the Python app's are: the window reads them,
    // and the tests use them as a user would.
    QLabel* target_label = nullptr;
    QComboBox* crop_combo = nullptr;
    // Manual's crops, shown with it: the lines cut from the top, bottom, left
    // and right of the source and of the test video.
    QWidget* manual_crop_box = nullptr;
    std::array<QSpinBox*, 4> source_crop_spins{};
    std::array<QSpinBox*, 4> test_crop_spins{};
    // The range compared: a time to the millisecond or frames (range_unit_combo: Time,
    // Frames), and the note on CVVDP's whole seconds shown with frames.
    QComboBox* range_unit_combo = nullptr;
    QTimeEdit* range_start_edit = nullptr;
    QTimeEdit* range_end_edit = nullptr;
    QSpinBox* range_first_spin = nullptr;
    QSpinBox* range_last_spin = nullptr;  // -1 ("End"): to the videos' end
    QLabel* range_frames_note = nullptr;
    // Each video's lead: the frames passed over at its start before the two
    // are paired (VmafOptions::source_lead_frames, test_lead_frames).
    QLineEdit* source_lead_spin = nullptr;  // frames, or a time (OptionsPanel's read_options)
    QLineEdit* test_lead_spin = nullptr;
    QComboBox* scale_algo_combo = nullptr;
    QComboBox* scale_direction_combo = nullptr;
    QComboBox* film_grain_combo = nullptr;
    QComboBox* model_combo = nullptr;
    QComboBox* model_v1_combo = nullptr;
    QComboBox* model_hdr_combo = nullptr;
    QSpinBox* subsample_spin = nullptr;
    QComboBox* cvvdp_preset_combo = nullptr;
    QLabel* cvvdp_display_label = nullptr;
    QPushButton* cvvdp_add_button = nullptr;
    QPushButton* cvvdp_edit_button = nullptr;
    QPushButton* cvvdp_delete_button = nullptr;
    // Delete preset's line while it is armed: clicked twice (click_twice.h).
    QLabel* cvvdp_delete_line = nullptr;
    QPushButton* cvvdp_other_button = nullptr;
    QCheckBox* cvvdp_resize_check = nullptr;
    QCheckBox* gpu_checkbox = nullptr;
    QComboBox* gpu_vendor_combo = nullptr;
    QComboBox* vmaf_backend_combo = nullptr;
    std::array<QComboBox*, metric_gpu_routes.size()> metric_route_combos{};  // in metric_gpu_routes' order
    QComboBox* vship_build_combo = nullptr;
    QSpinBox* threads_spin = nullptr;

signals:
    // A control was edited: the name of the VmafOptions field it sets ("gpu"
    // for the decode box and the vendor, "model_v1", "crop_mode"...).
    void field_edited(const QString& field);
    // The VMAF v0.6.1 model dropdown changed to this index (model_choices).
    void model_chosen(int index);
    // The CVVDP preset dropdown changed to this index.
    void cvvdp_preset_chosen(int index);
    // "Scale the video to fill the display" was ticked (true) or unticked.
    void cvvdp_resize_toggled(bool checked);
    void cvvdp_add_requested();
    void cvvdp_edit_requested();
    // Delete preset clicked twice: the preset chosen is to be deleted.
    void cvvdp_delete_requested();
    // "Also score CVVDP on...": the selected videos are to be scored on
    // another display too.
    void cvvdp_other_display_requested();
    // The resolution mismatch dropdown changed to this index (2: "Test both").
    void scale_direction_chosen(int index);
    // The Film grain dropdown chose with the grain (true) or without.
    void film_grain_chosen(bool with);

private:
    // A Lead box's text applied (field_edited), if it was edited and reads.
    void commit_lead(QLineEdit* edit);
    void build_preparation(QFormLayout* form);
    void build_manual_crop(QFormLayout* form);
    // Manual's crop fields, shown while Manual is chosen.
    void show_manual_crop();
    void show_range_unit();
    void build_metric_settings(QFormLayout* form);
    void build_cvvdp(QFormLayout* form);
    void build_performance(QFormLayout* form, const std::vector<GpuVendor>& gpu_vendors);
    void build_metric_routes(QFormLayout* form);
    void on_cvvdp_delete_clicked();

    ClickTwice* cvvdp_delete_guard_ = nullptr;
    QString cvvdp_delete_armed_;  // the preset the armed Delete preset deletes

    // Whether there is a GPU here for VMAF: without one, its choice is CPU.
    const bool vmaf_gpu_possible_;
    QFormLayout* performance_form_ = nullptr;  // build_performance's, which holds the metric route rows
};

}  // namespace vml::app
