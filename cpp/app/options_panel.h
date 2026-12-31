// Options panel on the Videos tab for viewing and editing selected rows' settings.
// Stateless view: emits signals on user edits; MainWindow owns row data and
// metric checkboxes (which live in the table column headers).
#pragma once

#include <QAbstractSpinBox>
#include <QGroupBox>
#include <QString>

#include <array>
#include <functional>
#include <initializer_list>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "panel_field.h"
#include "vml/cvvdp.h"
#include "vml/options.h"
#include "vml/video.h"

class QCheckBox;
class QComboBox;
class QFormLayout;
class QLabel;
class QPushButton;
class QLineEdit;
class QSpinBox;

namespace vml::app {

class ClickTwice;
class WrappingLabel;

// Selected row descriptor passed to film_grain_control().
struct FilmGrainVideo {
    const VideoInfo* info = nullptr;  // Null while probing.
    bool resolution_test = false;     // Uses reference's film grain choice.
    bool twinned = false;             // Twin or twinned original: choice is locked.
};

// Computed Film grain dropdown state (enabled, shared choice, and tooltip).
struct FilmGrainControl {
    bool enabled = false;
    std::optional<bool> with;
    QString tooltip;
};
FilmGrainControl film_grain_control(const std::vector<FilmGrainVideo>& videos);

// An elapsed timestamp with the usual hour, minute, second and millisecond steps.
class RangeTimeEdit : public QAbstractSpinBox {
    Q_OBJECT

public:
    RangeTimeEdit();
    qint64 milliseconds() const { return value_; }
    void set_milliseconds(qint64 ms);
    void commit();
    QSize sizeHint() const override;
    QSize minimumSizeHint() const override { return sizeHint(); }

signals:
    void changed();

private:
    QValidator::State validate(QString& input, int& position) const override;
    void fixup(QString& input) const override;
    StepEnabled stepEnabled() const override;
    void stepBy(int steps) override;
    qint64 value_ = 0;
};

class OptionsPanel : public QGroupBox {
    Q_OBJECT

public:
    // `gpu_vendors`: detected GPUs (if empty on non-macOS, the metrics are locked to the CPU).
    explicit OptionsPanel(const std::vector<GpuVendor>& gpu_vendors, QWidget* parent = nullptr);

    // The panel only needs each selection's devices and whether any row uses each model.
    struct Selection {
        Selection(std::initializer_list<VmafOptions> rows = {});
        void add(const VmafOptions& row);
        std::vector<DeviceChoices> devices;
        bool vmaf = false;
        bool v1 = false;
        bool hdr = false;
    };
    // Show the given row's values. The rows that enable the model selectors may differ.
    void show_options(const VmafOptions& options, Selection selected);
    // Enable "Test both (adds a row)", or disable it with `refusal` reason.
    void show_test_both(const QString& refusal);
    // When true, show_options() leaves focused spin/time/lead editors untouched.
    bool keep_typing = false;
    // Commit any pending text in spin, time, and lead editors (needed when a run
    // starts via F5 or auto-resume without moving focus).
    void commit_typed_values();
    // Show what calculates each metric: the first of `chosen` in the list, and Custom above it if the others differ
    // (CPU without a GPU).
    void show_devices(std::vector<DeviceChoices> chosen);
    // List the metrics that are in the table (`listed`).
    void show_device_rows(const std::function<bool(std::string_view)>& listed);
    // Display selected rows' CVVDP preset ("Automatic", named preset, "Custom", or
    // "Mixed"), summary line, and tri-state resize checkbox.
    void show_cvvdp(const std::vector<CvvdpSettings>& selected, const std::string& preferred,
                    const std::string& user_presets_json, bool automatic);
    // Update the Film grain dropdown from `videos`.
    void show_film_grain(const std::vector<FilmGrainVideo>& videos);

    // Read current panel control values into VmafOptions (metric ticks come from table headers).
    VmafOptions read_options() const;

    // Pending path for "Custom model file..." until applied to rows.
    std::string custom_model_path;

    // Controls exposed for MainWindow and UI tests.
    QLabel* target_label = nullptr;
    QComboBox* crop_combo = nullptr;
    QWidget* manual_crop_box = nullptr;
    std::array<QSpinBox*, 4> source_crop_spins{};
    std::array<QSpinBox*, 4> test_crop_spins{};
    QComboBox* range_unit_combo = nullptr;
    RangeTimeEdit* range_start_edit = nullptr;
    RangeTimeEdit* range_end_edit = nullptr;
    QSpinBox* range_first_spin = nullptr;
    QSpinBox* range_last_spin = nullptr;  // -1 ("End"): through video end.
    QLabel* range_frames_note = nullptr;
    QLineEdit* source_lead_spin = nullptr;  // Frame count or approximate timestamp.
    QLineEdit* test_lead_spin = nullptr;
    QComboBox* scale_algo_combo = nullptr;
    QComboBox* scale_direction_combo = nullptr;
    QComboBox* film_grain_combo = nullptr;
    QComboBox* model_combo = nullptr;
    QComboBox* model_v1_combo = nullptr;
    QComboBox* model_hdr_combo = nullptr;
    QSpinBox* subsample_spin = nullptr;
    QComboBox* cvvdp_preset_combo = nullptr;
    WrappingLabel* cvvdp_display_label = nullptr;
    QPushButton* cvvdp_add_button = nullptr;
    QPushButton* cvvdp_edit_button = nullptr;
    QPushButton* cvvdp_delete_button = nullptr;
    QLabel* cvvdp_delete_line = nullptr;  // Two-click confirmation line (click_twice.h).
    QPushButton* cvvdp_other_button = nullptr;
    QCheckBox* cvvdp_resize_check = nullptr;
    QCheckBox* gpu_checkbox = nullptr;
    QComboBox* gpu_vendor_combo = nullptr;
    QComboBox* metrics_device_combo = nullptr;  // GPU, CPU, or Custom: each metric on its own in device_list.
    QWidget* device_list = nullptr;
    // A metric's row in device_list. The box's items hold their MetricDevice.
    struct DeviceRow {
        QLabel* label = nullptr;
        QComboBox* combo = nullptr;
        bool listed = true;  // The metric is in the table.
    };
    std::map<std::string_view, DeviceRow> device_rows;
    QSpinBox* threads_spin = nullptr;

signals:
    void field_edited(vml::app::PanelField field);
    void model_chosen(int index);
    void cvvdp_preset_chosen(int index);
    void cvvdp_resize_toggled(bool checked);
    void cvvdp_add_requested();
    void cvvdp_edit_requested();
    void cvvdp_delete_requested();
    void cvvdp_other_display_requested();
    // Index 2 is "Test both (adds a row)".
    void scale_direction_chosen(int index);
    void film_grain_chosen(bool with);

private:
    void commit_lead(QLineEdit* edit);
    void build_preparation(QFormLayout* form);
    void build_range_controls(QFormLayout* form);
    void build_lead_controls(QFormLayout* form);
    void build_scaling_and_grain(QFormLayout* form);
    void build_manual_crop(QFormLayout* form);
    void show_manual_crop();
    void show_range_unit();
    void build_metric_settings(QFormLayout* form);
    void build_cvvdp(QFormLayout* form);
    void build_performance(QFormLayout* form, const std::vector<GpuVendor>& gpu_vendors);
    void build_devices(QFormLayout* form, const std::vector<GpuVendor>& gpu_vendors);
    void show_metrics_device();
    void choose_metrics_device(int index);
    void on_device_chosen(std::string_view metric_key);
    DeviceChoices read_devices() const;
    void on_cvvdp_delete_clicked();

    ClickTwice* cvvdp_delete_guard_ = nullptr;
    QString cvvdp_delete_armed_;

    const bool vmaf_gpu_possible_;
    QFormLayout* performance_form_ = nullptr;
    std::vector<DeviceChoices> chosen_devices_;  // The selected videos'.
    bool custom_chosen_ = false;  // Custom stays, whatever the choices are, until GPU or CPU is chosen.
};

}  // namespace vml::app
