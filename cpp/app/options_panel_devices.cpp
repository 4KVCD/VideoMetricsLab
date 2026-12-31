#include "options_panel.h"

#include <QComboBox>
#include <QEvent>
#include <QFormLayout>
#include <QFrame>
#include <QLabel>
#include <QScrollArea>
#include <QScrollBar>
#include <QSignalBlocker>
#include <QStyle>
#include <QVBoxLayout>

#include <algorithm>
#include <string>
#include <utility>

#include "combo_behaviour.h"
#include "i18n.h"
#include "layout_widgets.h"
#include "theme.h"
#include "vship_names.h"
#include "widgets.h"
#include "window_helpers.h"
#include "vml/device.h"
#include "vml/metric_presentation.h"
#include "vml/metrics.h"

namespace vml::app {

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

DeviceChoices OptionsPanel::read_devices() const {
    DeviceChoices devices;
    for (const auto& [key, row] : device_rows) {
        devices.set(key, shown_device(*row.combo));
    }
    return devices;
}

}  // namespace vml::app
