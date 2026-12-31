// Settings > Metrics and Settings > Weak segments pages: new-video defaults,
// GPU / VVC decoder choices, CVVDP presets, and weak-segment profile management.
#include "settings_panel.h"

#include <QAction>
#include <QCheckBox>
#include <QComboBox>
#include <QGroupBox>
#include <QHBoxLayout>
#include <QLabel>
#include <QMenu>
#include <QPushButton>
#include <QScopedValueRollback>
#include <QSignalBlocker>
#include <QVBoxLayout>

#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <vector>

#include "click_twice.h"
#include "formatting.h"
#include "i18n.h"
#include "in_place_name.h"
#include "metric_list.h"
#include "metric_order.h"
#include "segment_rules_editor.h"
#include "setting_controls.h"
#include "settings_panel_parts.h"
#include "theme.h"
#include "vml/cvvdp.h"
#include "vml/gpu_choice.h"
#include "vml/gpu_frames.h"
#include "vml/metric_presentation.h"
#include "vml/option_values.h"
#include "vml/platform/system.h"
#include "vml/segment_presets.h"
#include "vml/segment_profiles.h"
#include "window_helpers.h"

namespace vml::app {

using settings_parts::control_row;
using settings_parts::text_of;

QGroupBox* SettingsPanel::build_weak_segments_box() {
    auto* box = new QGroupBox(app::tr("Weak segments"));
    auto* layout = new QVBoxLayout(box);
    layout->addWidget(
        muted_note(app::tr("Define score thresholds that flag weak segments, saved as named profiles for different "
                           "types of video. The selected profile is used by Worst Frames > Weak segments, weak "
                           "segment reports, automatic exports, and the CLI's --segments saved option.")));
    auto* profile_row = new QHBoxLayout;
    profile_row->addWidget(new QLabel(app::tr("Profile:")));
    weak_profile = new QComboBox;
    weak_profile->setSizeAdjustPolicy(QComboBox::AdjustToContents);
    // Inline name editor for New and Rename operations (in_place_name.h).
    weak_profile_name = new InPlaceName(weak_profile);
    profile_row->addWidget(weak_profile_name);
    auto* new_profile = new QPushButton(app::tr("New"));
    new_profile->setToolTip(app::tr("Creates a new profile starting from the current rules."));
    connect(new_profile, &QPushButton::clicked, this, [this] { new_weak_profile(); });
    profile_row->addWidget(new_profile);
    auto* from_preset = new QPushButton(app::tr("From preset"));
    from_preset->setToolTip(app::tr("Replaces the current profile's rules with a built-in preset for a specific "
                                    "video type. Click New first if you want to keep your current rules."));
    auto* presets_menu = new QMenu(from_preset);
    presets_menu->setToolTipsVisible(true);
    for (const SegmentPreset& preset : segment_presets()) {
        QAction* action = presets_menu->addAction(app::tr(preset.name));
        action->setToolTip(app::tr(preset.about));
        connect(action, &QAction::triggered, this, [this, key = preset.key] { load_weak_preset(key); });
    }
    from_preset->setMenu(presets_menu);
    profile_row->addWidget(from_preset);
    weak_profile_rename = new QPushButton(app::tr("Rename"));
    connect(weak_profile_rename, &QPushButton::clicked, this, [this] { rename_weak_profile(); });
    profile_row->addWidget(weak_profile_rename);
    weak_profile_delete = new QPushButton(app::tr("Delete"));
    weak_profile_delete->setToolTip(
        app::tr("Click twice to delete this profile. The Default profile will be used instead."));
    connect(weak_profile_delete, &QPushButton::clicked, this, [this] { on_weak_profile_delete_clicked(); });
    profile_row->addWidget(weak_profile_delete);
    profile_row->addWidget(build_profile_transfer_button());
    // Two-click Delete guard sharing the inline validation line under the profile row.
    weak_profile_guard_ = new ClickTwice(this);
    weak_profile_delete_line = weak_profile_name->problem_line();
    weak_profile_guard_->show_line_in(weak_profile_delete_line);
    for (QPushButton* other : {new_profile, from_preset, weak_profile_rename}) {
        connect(other, &QPushButton::pressed, weak_profile_guard_, &ClickTwice::disarm);
    }
    profile_row->addStretch(1);
    layout->addLayout(profile_row);
    // Validation errors and armed-Delete prompt appear below the row so long text never clips.
    layout->addWidget(weak_profile_name->problem_line());
    const auto shown_keys = [] {
        std::vector<std::string> keys;
        for (const MetricDefinition* definition : shown_metrics()) {
            keys.emplace_back(definition->key);
        }
        return keys;
    };
    weak_segments = new SegmentRulesEditor(shown_keys(), false);
    connect(&metric_order_signal(), &MetricOrderSignal::changed, weak_segments,
            [this, shown_keys] { weak_segments->set_keys(shown_keys()); });
    fill_weak_profiles();
    connect(weak_profile, &QComboBox::currentIndexChanged, this, [this] {
        if (filling_profiles_) {
            return;
        }
        // Switch active profile and refresh the rules editor.
        settings_.weak_segment_profile = selected_weak_profile();
        fill_weak_profiles();
        on_edited();
    });
    connect(weak_segments, &SegmentRulesEditor::changed, this, [this] {
        on_edited([this] { store_segment_profile(settings_, selected_weak_profile(), weak_segments->rules()); });
    });
    layout->addWidget(weak_segments);

    // Cross-reference to Storage > Exports include for weak-segment export control.
    auto* after_run_note = new QLabel(app::tr("Exported when checked in Settings > Storage > Exports include."));
    theme::style(after_run_note, "color: {muted};");
    weak_segments->add_option_row(app::tr("Exports:"), after_run_note);
    return box;
}

void SettingsPanel::fill_weak_profiles() {
    const QScopedValueRollback filling(filling_profiles_, true);
    const auto [profiles, active] = selected_segment_profiles(settings_);
    const auto& in_use = profiles[active];
    weak_profile->clear();
    for (const auto& profile : profiles) {
        weak_profile->addItem(profile.name.empty() ? app::tr("Default") : text_of(profile.name),
                              text_of(profile.name));
    }
    weak_profile->setCurrentIndex(static_cast<int>(active));
    weak_profile_rename->setEnabled(!in_use.name.empty());  // Default profile cannot be renamed
    weak_profile_delete->setEnabled(!in_use.name.empty());  // Default profile cannot be deleted
    weak_profile_guard_->disarm();                          // Disarm Delete after switching profiles
    weak_segments->set_remembered(in_use.rules.conditions);
    weak_segments->set_rules(in_use.rules);
}

std::string SettingsPanel::selected_weak_profile() const {
    return weak_profile->currentData().toString().toStdString();
}

void SettingsPanel::new_weak_profile() {
    // Prompt inline for a new profile name and clone the current rules into it.
    weak_profile_name->ask(
        QString(),
        [this](const QString& name) { return profile_name_problem(segment_profiles(settings_), name); },
        [this](const QString& name) {
            const std::string text = name.toStdString();
            store_segment_profile(settings_, text, weak_segments->rules());
            settings_.weak_segment_profile = text;
            fill_weak_profiles();
            on_edited();
        });
}

void SettingsPanel::load_weak_preset(std::string_view key) {
    const SegmentPreset* preset = segment_preset(key);
    if (preset == nullptr) {
        return;
    }
    // Overwrite the active profile's rules in place (including Default) without creating a new profile.
    store_segment_profile(settings_, selected_weak_profile(), preset->rules);
    fill_weak_profiles();
    on_edited();
}

void SettingsPanel::rename_weak_profile() {
    const std::string current = selected_weak_profile();
    if (current.empty()) {
        return;
    }
    const auto others = [this, current] {
        std::vector<SegmentProfile> profiles = segment_profiles(settings_);
        std::erase_if(profiles, [&current](const SegmentProfile& profile) { return profile.name == current; });
        return profiles;
    };
    weak_profile_name->ask(
        text_of(current), [others](const QString& name) { return profile_name_problem(others(), name); },
        [this, current](const QString& name) {
            rename_segment_profile(settings_, current, name.toStdString());
            fill_weak_profiles();
            on_edited();
        });
}

void SettingsPanel::on_weak_profile_delete_clicked() {
    const std::string current = selected_weak_profile();
    if (current.empty() ||
        !weak_profile_guard_->click(weak_profile_delete,
                                    app::tr("Click Delete again to delete the profile {name}. Default is used in "
                                            "its place.",
                                            {{"name", text_of(current)}}))) {
        return;
    }
    delete_segment_profile(settings_, current);
    fill_weak_profiles();
    on_edited();
}

QGroupBox* SettingsPanel::build_defaults_box() {
    auto* defaults_box = new QGroupBox(app::tr("Defaults for newly added videos"));
    auto* defaults_layout = new QVBoxLayout(defaults_box);
    auto* hint = new QLabel(
        app::tr("These are starting defaults — individual video settings are edited in the Videos tab."));
    theme::style(hint, "color: {muted};");
    defaults_layout->addWidget(hint);
    default_gpu = checkbox(
        &Settings::default_gpu_decode, app::tr("Use GPU decoding"),
        app::tr("Enables hardware video decoding by default for newly added videos. Unsupported formats fall back to "
                "CPU decoding automatically."));
    defaults_layout->addWidget(default_gpu);

    // Two-column MetricList (General-purpose and Specialized) for default checked metrics.
    auto* metrics_row = new QHBoxLayout;
    auto* metrics_label = new QLabel(app::tr("Default metrics:"));
    metrics_row->addWidget(metrics_label, 0, Qt::AlignTop);
    default_metrics = new MetricList(MetricList::Place::settings);
    std::set<std::string> ticked;
    for (const MetricSection section : {MetricSection::general_purpose, MetricSection::specialized}) {
        for (const std::string_view key : metrics_in(section)) {
            if (*settings_.default_compute(key)) {
                ticked.emplace(key);
            }
        }
    }
    default_metrics->set_ticked(ticked);
    connect(default_metrics, &MetricList::ticks_changed, this, [this] {
        on_edited([this, ticked = default_metrics->ticked()] {
            for (const MetricSection section : {MetricSection::general_purpose, MetricSection::specialized}) {
                for (const std::string_view key : metrics_in(section)) {
                    *settings_.default_compute(key) = ticked.contains(std::string(key));
                }
            }
        });
    });
    metrics_row->addWidget(default_metrics, 1);
    defaults_layout->addLayout(metrics_row);

    cvvdp_default = new QComboBox;
    cvvdp_default->setSizeAdjustPolicy(QComboBox::AdjustToContents);
    cvvdp_default->setToolTip(app::tr("Default display model used by CVVDP for newly added videos. Automatic picks "
                                      "an SDR or HDR display to match the reference video. Saving a custom preset in "
                                      "the Options panel also makes it the default."));
    fill_cvvdp_default_combo();
    bind(cvvdp_default, &Settings::cvvdp_default_preset);
    defaults_layout->addLayout(control_row(app::tr("CVVDP display:"), {cvvdp_default}));

    // Item data stores Settings::film_grain_default values.
    film_grain_default = new QComboBox;
    film_grain_default->setSizeAdjustPolicy(QComboBox::AdjustToContents);
    film_grain_default->addItem(app::tr("Ask at Calculate metrics"), QString());
    for (const Choice<bool>& grain : film_grain_choices) {
        film_grain_default->addItem(app::tr(grain.label), qt_text(grain.word));
    }
    film_grain_default->setToolTip(app::tr(
        "Controls whether videos with film grain synthesis are scored with grain applied, without grain, or by "
        "prompting before calculation. Each video keeps its assigned choice, which you can override in the Options "
        "panel."));
    bind(film_grain_default, &Settings::film_grain_default);
    defaults_layout->addLayout(control_row(app::tr("Film grain:"), {film_grain_default}));
    return defaults_box;
}

QGroupBox* SettingsPanel::build_gpu_box() {
    auto* gpu_box = new QGroupBox(app::tr("GPU metrics"));
    auto* gpu_layout = new QVBoxLayout(gpu_box);
    // Multi-GPU selector (shown only when >1 adapter is present or a saved choice exists).
    const std::vector<platform::GpuAdapter> adapters = platform::gpu_adapters();
    if (adapters.size() > 1 || !settings_.gpu.empty()) {
        gpu_choice = new QComboBox;
        gpu_choice->setSizeAdjustPolicy(QComboBox::AdjustToContents);
        gpu_choice->addItem(app::tr("Automatic (a discrete GPU first)"), QString());
        const auto names = adapter_names(adapters);
        for (const std::string& text : gpu_choice_texts(names)) {
            gpu_choice->addItem(QString::fromStdString(text), QString::fromStdString(text));
        }
        // Match saved GPU string (which may be a substring or legacy name) to an adapter entry.
        if (const auto found = settings_.gpu.empty() ? std::nullopt : chosen_among(names, settings_.gpu)) {
            gpu_choice->setCurrentIndex(static_cast<int>(*found) + 1);
        } else {
            show_value(gpu_choice, settings_.gpu);
        }
        gpu_choice->setToolTip(app::tr(
            "Selects which GPU runs GPU metrics on multi-GPU systems and which hardware decoder is tried first when "
            "GPU decoding is automatic. Metrics unsupported by this GPU fall back to the CPU instead of another GPU. "
            "Automatic prefers a discrete GPU.\n\n"
            "Takes effect on next launch; use --gpu on the command line for a single run."));
        connect(gpu_choice, &QComboBox::currentIndexChanged, this, [this] {
            on_edited([this] { settings_.gpu = gpu_choice->currentData().toString().toStdString(); });
        });
        gpu_layout->addLayout(control_row(app::tr("GPU:"), {gpu_choice}));
    }
    more_gpu_at_once = checkbox(
        &Settings::more_gpu_metrics_at_once, app::tr("Calculate more GPU metrics at the same time"),
        app::tr(
            "Allows twice as many GPU metrics to run simultaneously. Only faster on high-end GPUs with plenty of VRAM; "
            "on most GPUs, concurrent metrics compete and slow each other down. Any metric that runs out of VRAM "
            "automatically retries alone. Integrated GPUs always run one metric at a time.\n\n"
            "Scores are identical either way. Takes effect on the next run."));
    gpu_layout->addWidget(more_gpu_at_once);
    gpu_layout->addWidget(
        muted_note(app::tr("When unchecked, GPU concurrency stays within typical GPU memory and compute limits.")));
    if (vvdec_vulkan_bundled()) {
        gpu_layout->addLayout(build_vvc_decoder_row());
    }
    return gpu_box;
}

QHBoxLayout* SettingsPanel::build_vvc_decoder_row() {
    // Item data stores Settings::vvc_decode_on_gpu ("CPU" stays untranslated).
    vvc_decoder = combo(&Settings::vvc_decode_on_gpu,
                        {{app::tr("GPU (experimental)"), true}, {QStringLiteral("CPU"), false}});
    vvc_decoder->setSizeAdjustPolicy(QComboBox::AdjustToContents);
    vvc_decoder->setToolTip(app::tr(
        "Choose how VVC videos are decoded during scoring. GPU (experimental) offloads decoding to the GPU, saving "
        "CPU usage (though it can be slower than a fast CPU). CPU uses VVdeC.\n\n"
        "CPU decoding is still used when scaling, applying AFGS1 film grain, using CUDA VMAF, detecting black bars, "
        "playing in Video Compare, or if the GPU decoder cannot start. Scores are identical. Takes effect on the "
        "next run."));
    return control_row(app::tr("VVC decoder:"), {vvc_decoder});
}

void SettingsPanel::fill_cvvdp_default_combo() {
    const QSignalBlocker blocker(cvvdp_default);
    cvvdp_default->clear();
    cvvdp_default->addItem(automatic_cvvdp_label(), QString(""));  // Empty string denotes Automatic
    for (const CvvdpPreset& preset : cvvdp_presets(settings_.cvvdp_presets_json)) {
        cvvdp_default->addItem(preset_label(preset), text_of(preset.name));
    }
    show_value(cvvdp_default, settings_.cvvdp_default_preset);
}

}  // namespace vml::app
