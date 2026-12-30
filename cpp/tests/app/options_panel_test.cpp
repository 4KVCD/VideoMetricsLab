// The Options panel's Performance box as each system has it: the GPU decoder
// choice, the tooltips about where VMAF and the decoding run, and the GPUs
// found; and its Range row in seconds or frames.
#include <QAbstractItemView>
#include <QCheckBox>
#include <QColor>
#include <QComboBox>
#include <QImage>
#include <QLabel>
#include <QLineEdit>
#include <QMenu>
#include <QPainter>
#include <QPushButton>
#include <QSignalSpy>
#include <QSize>
#include <QSpinBox>
#include <QTest>
#include <QValidator>
#include <QWidgetAction>

#include <gtest/gtest.h>

#include <utility>

#include "options_panel.h"
#include "panel_field.h"
#include "vship_names.h"
#include "widgets.h"
#include "../device_groups.h"
#include "vml/cvvdp.h"
#include "vml/options.h"
#include "vml/vship.h"
#include "vml/vship_run.h"

namespace vml::app {
namespace {

// Whether one of the panel's labels says `text`.
bool shows(const OptionsPanel& panel, const QString& text) {
    for (const QLabel* label : panel.findChildren<QLabel*>()) {
        if (label->text().contains(text)) {
            return true;
        }
    }
    return false;
}

// A Mac offers its own media engine, whichever maker a video's options name;
// Windows the makers it can decode with. The tooltips name what each uses.
TEST(OptionsPanel, TheGpuDecoderChoiceIsTheSystemsOwn) {
    OptionsPanel panel({});
    VmafOptions nvidia;
    nvidia.gpu_vendor = GpuVendor::nvidia;
    panel.show_options(nvidia, {nvidia});
    const VmafOptions read = panel.read_options();
#ifdef __APPLE__
    ASSERT_EQ(panel.gpu_vendor_combo->count(), 1);
    EXPECT_EQ(panel.gpu_vendor_combo->itemText(0), QStringLiteral("Apple (VideoToolbox)"));
    EXPECT_EQ(read.gpu_vendor, GpuVendor::automatic);
    for (const QString& tooltip : {panel.gpu_checkbox->toolTip(), panel.device_rows.at("vmaf").combo->toolTip()}) {
        EXPECT_FALSE(tooltip.contains("CUDA")) << tooltip.toStdString();
        EXPECT_FALSE(tooltip.contains("NVIDIA")) << tooltip.toStdString();
    }
    EXPECT_TRUE(panel.gpu_checkbox->toolTip().contains("VideoToolbox"));
    EXPECT_TRUE(shows(panel, QStringLiteral("Detected GPU: Apple")));
#else
    ASSERT_EQ(panel.gpu_vendor_combo->count(), 4);
    EXPECT_EQ(panel.gpu_vendor_combo->itemText(1), QStringLiteral("NVIDIA"));
    EXPECT_EQ(read.gpu_vendor, GpuVendor::nvidia);
    EXPECT_FALSE(shows(panel, QStringLiteral("Detected GPU")));  // none found
#endif
}

// A range of frames is shown in frame numbers with its last frame, the note
// on CVVDP's whole seconds beside it, and read back as it was; a range of
// seconds in times, without the note.
TEST(OptionsPanel, ARangeOfFramesIsShownAndReadInFrames) {
    OptionsPanel panel({});
    VmafOptions frames;
    frames.range_unit = RangeUnit::frames;
    frames.range_start = 100;
    frames.range_end = 220;  // frames 100 to 219
    panel.show_options(frames, {frames});
    EXPECT_EQ(panel.range_unit_combo->currentIndex(), 1);
    EXPECT_EQ(panel.range_first_spin->value(), 100);
    EXPECT_EQ(panel.range_last_spin->value(), 219);
    EXPECT_TRUE(panel.range_frames_note->isVisibleTo(&panel));
    EXPECT_FALSE(panel.range_start_edit->isVisibleTo(&panel));
    VmafOptions read = panel.read_options();
    EXPECT_EQ(read.compared_range(), frames.compared_range());
    panel.range_last_spin->setValue(-1);  // End
    read = panel.read_options();
    EXPECT_EQ(read.compared_range(), (ComparedRange{100, 0, RangeUnit::frames}));

    VmafOptions seconds;
    seconds.range_start = 2;
    seconds.range_end = 4;
    panel.show_options(seconds, {seconds});
    EXPECT_EQ(panel.range_unit_combo->currentIndex(), 0);
    EXPECT_FALSE(panel.range_frames_note->isVisibleTo(&panel));
    EXPECT_TRUE(panel.range_start_edit->isVisibleTo(&panel));
    EXPECT_EQ(panel.read_options().compared_range(), seconds.compared_range());
}

// A range of time is shown and read to the millisecond (hh:mm:ss.zzz): whole
// seconds as the range of seconds they have always been, a part of a second
// in milliseconds, with the note on CVVDP's whole seconds.
TEST(OptionsPanel, ARangeOfTimeIsShownAndReadToTheMillisecond) {
    OptionsPanel panel({});
    EXPECT_EQ(panel.range_start_edit->text(), QStringLiteral("00:00:00.000"));
    VmafOptions ms;
    ms.set_time_range(62500, 5576279);
    panel.show_options(ms, {ms});
    EXPECT_EQ(panel.range_unit_combo->currentIndex(), 0);
    EXPECT_EQ(panel.range_start_edit->text(), QStringLiteral("00:01:02.500"));
    EXPECT_EQ(panel.range_end_edit->text(), QStringLiteral("01:32:56.279"));
    EXPECT_TRUE(panel.range_frames_note->isVisibleTo(&panel));
    VmafOptions read = panel.read_options();
    EXPECT_EQ(read.compared_range(), (ComparedRange{62500, 5576279, RangeUnit::milliseconds}));

    // Typed back to whole seconds: a range of seconds again, without the note.
    panel.range_start_edit->set_milliseconds(62000);
    panel.range_end_edit->set_milliseconds(90000);
    EXPECT_FALSE(panel.range_frames_note->isVisibleTo(&panel));
    read = panel.read_options();
    EXPECT_EQ(read.compared_range(), (ComparedRange{62, 90, RangeUnit::seconds}));

    // Midnight is a real endpoint, distinct from zero meaning "through the end".
    ms.set_time_range(86399999, 86400000);
    panel.show_options(ms, {ms});
    EXPECT_EQ(panel.range_end_edit->text(), "24:00:00.000");
    EXPECT_EQ(panel.read_options().compared_range(), ms.compared_range());
    // A range past 32-bit milliseconds must survive editing the other endpoint.
    ms.set_time_range(86400123, 2160000456LL);
    panel.show_options(ms, {ms});
    EXPECT_EQ(panel.range_start_edit->text(), "24:00:00.123");
    EXPECT_EQ(panel.range_end_edit->text(), "600:00:00.456");
    EXPECT_EQ(panel.read_options().compared_range(), ms.compared_range());
    panel.range_start_edit->selectAll();
    QTest::keyClicks(panel.range_start_edit, "25:00:03.012");
    EXPECT_EQ(panel.read_options().compared_range(), ms.compared_range());  // still typing
    panel.commit_typed_values();
    EXPECT_EQ(panel.read_options().compared_range(), (ComparedRange{90003012, 2160000456LL, RangeUnit::milliseconds}));
    panel.range_start_edit->selectAll();
    QTest::keyClicks(panel.range_start_edit, "25:60:00.000");
    panel.commit_typed_values();
    EXPECT_EQ(panel.range_start_edit->text(), "25:00:03.012");
}

// An end typed with several videos selected is copied alone (apply_field):
// each video keeps its own start, and one with a range of frames takes the
// whole range shown, in time.
TEST(OptionsPanel, ATypedRangeEndKeepsEachVideosStart) {
    VmafOptions panel;  // the first video's start, and the end typed
    panel.set_time_range(4000, 9500);
    VmafOptions seconds;
    seconds.set_time_range(2000, 8000);
    EXPECT_TRUE(apply_field(PanelField::range_end, panel, seconds, 24.0));
    EXPECT_EQ(seconds.compared_range(), (ComparedRange{2000, 9500, RangeUnit::milliseconds}));
    VmafOptions frames;
    frames.set_compared_range({10, 50, RangeUnit::frames});
    EXPECT_TRUE(apply_field(PanelField::range_end, panel, frames, 24.0));
    EXPECT_EQ(frames.compared_range(), panel.compared_range());
    EXPECT_FALSE(apply_field(PanelField::range_end, panel, frames, 24.0));  // nothing left to change
}

// A Lead's minutes after hours are 00 to 59, as the time is read: the box
// took "1:75:30", which then read as no time and cleared the row's lead.
// A time that does not read is not applied at all.
TEST(OptionsPanel, ALeadTakesOnlyATimeThatReads) {
    OptionsPanel panel({});
    QLineEdit* lead = panel.test_lead_spin;
    const QValidator* form = lead->validator();
    ASSERT_NE(form, nullptr);
    for (const char* text : {"1:75:30", "1:60:00", "0:61"}) {
        QString typed = QString::fromLatin1(text);
        int at = 0;
        EXPECT_NE(form->validate(typed, at), QValidator::Acceptable) << text;
    }
    for (const char* text : {"1:05:30", "1:5:30", "75:30", "480.5", "36"}) {
        QString typed = QString::fromLatin1(text);
        int at = 0;
        EXPECT_EQ(form->validate(typed, at), QValidator::Acceptable) << text;
    }
    const QSignalSpy edited(&panel, &OptionsPanel::field_edited);
    lead->setText(QStringLiteral("1:75:30"));  // pasted past the box's check
    lead->setModified(true);
    panel.commit_typed_values();
    EXPECT_EQ(edited.count(), 0);
    lead->setText(QStringLiteral("1:05:30"));
    lead->setModified(true);
    panel.commit_typed_values();
    ASSERT_EQ(edited.count(), 1);
    EXPECT_EQ(edited.front().front().value<PanelField>(), PanelField::test_lead_frames);
    EXPECT_DOUBLE_EQ(panel.read_options().test_lead_near, 3930.0);
}

// One side's lead typed: a time clears the other side's, and so do frames, but
// not the value the field had already.
TEST(OptionsPanel, ALeadTypedReplacesTheOtherSidesTime) {
    VmafOptions row;
    row.source_lead_near = 480;  // the reference's Lead 8:00
    VmafOptions panel = row;
    EXPECT_FALSE(apply_field(PanelField::test_lead_frames, panel, row, 24.0));  // 0 typed over 0
    EXPECT_EQ(row.source_lead_near, 480);
    panel.leads.test = 5;
    EXPECT_TRUE(apply_field(PanelField::test_lead_frames, panel, row, 24.0));
    EXPECT_EQ(row.source_lead_near, 0);
    EXPECT_EQ(row.leads.test, 5);
    panel = row;
    panel.source_lead_near = 480;
    EXPECT_TRUE(apply_field(PanelField::source_lead_frames, panel, row, 24.0));
    EXPECT_EQ(row.source_lead_near, 480);
    EXPECT_EQ(row.leads.test, 0);
}

// Manual shows its crop fields with the crops entered and reads them back, an
// odd number of lines taken up to even; the other modes hide them.
TEST(OptionsPanel, ManualCropsAreShownAndReadBack) {
    OptionsPanel panel({});
    VmafOptions manual;
    manual.crop_mode = CropMode::manual;
    manual.manual_source_crop = {22, 22, 0, 0};
    panel.show_options(manual, {manual});
    EXPECT_TRUE(panel.manual_crop_box->isVisibleTo(&panel));
    EXPECT_EQ(panel.source_crop_spins[0]->value(), 22);
    const VmafOptions read = panel.read_options();
    EXPECT_EQ(read.crop_mode, CropMode::manual);
    EXPECT_EQ(read.manual_source_crop, (CropEdges{22, 22, 0, 0}));
    EXPECT_EQ(read.manual_test_crop, CropEdges{});
    QSignalSpy edited(&panel, &OptionsPanel::field_edited);
    VmafOptions other;
    other.manual_test_crop = {8, 8, 0, 0};
    // The editor, its field and the edge it copies to a second row must agree.
    const auto edit = [&](QSpinBox* spin, PanelField field, CropEdges VmafOptions::*video, int CropEdges::*edge,
                          int rounded) {
        SCOPED_TRACE(static_cast<int>(field));
        panel.show_options(manual, {manual});
        EXPECT_EQ(spin->value(), (manual.*video).*edge);
        edited.clear();
        spin->setValue(rounded - 1);
        ASSERT_EQ(edited.size(), 1);
        ASSERT_EQ(edited.front().front().value<PanelField>(), field);

        auto expected = manual;
        (expected.*video).*edge = rounded;
        const auto options = panel.read_options();
        EXPECT_EQ(options.manual_source_crop, expected.manual_source_crop);
        EXPECT_EQ(options.manual_test_crop, expected.manual_test_crop);

        auto target = other;
        expected = other;
        (expected.*video).*edge = rounded;
        EXPECT_TRUE(apply_field(field, options, target, 24.0));
        EXPECT_EQ(target.manual_source_crop, expected.manual_source_crop);
        EXPECT_EQ(target.manual_test_crop, expected.manual_test_crop);
        EXPECT_FALSE(apply_field(field, options, target, 24.0));
    };
    const auto& source = panel.source_crop_spins;
    const auto& test = panel.test_crop_spins;
    constexpr auto reference = &VmafOptions::manual_source_crop;
    constexpr auto distorted = &VmafOptions::manual_test_crop;
    edit(test[2], PanelField::manual_test_left, distorted, &CropEdges::left, 4);

    manual.manual_source_crop = {2, 4, 6, 8};
    manual.manual_test_crop = {10, 12, 14, 16};
    edit(source[0], PanelField::manual_source_top, reference, &CropEdges::top, 20);
    edit(source[1], PanelField::manual_source_bottom, reference, &CropEdges::bottom, 22);
    edit(source[2], PanelField::manual_source_left, reference, &CropEdges::left, 24);
    edit(source[3], PanelField::manual_source_right, reference, &CropEdges::right, 26);
    edit(test[0], PanelField::manual_test_top, distorted, &CropEdges::top, 28);
    edit(test[1], PanelField::manual_test_bottom, distorted, &CropEdges::bottom, 30);
    edit(test[2], PanelField::manual_test_left, distorted, &CropEdges::left, 32);
    edit(test[3], PanelField::manual_test_right, distorted, &CropEdges::right, 34);

    panel.show_options(VmafOptions{}, {VmafOptions{}});
    EXPECT_FALSE(panel.manual_crop_box->isVisibleTo(&panel));
}

// GPU or CPU sets every metric's choice, each edited for its videos; Custom lists them, and stays.
TEST(OptionsPanel, OneChoiceSetsEveryMetricsDevice) {
    OptionsPanel panel({GpuVendor::nvidia});
    const auto custom = [&panel] {
        EXPECT_EQ(panel.device_list->isVisibleTo(&panel), panel.metrics_device_combo->currentIndex() == 2);
        return panel.metrics_device_combo->currentIndex() == 2;
    };
    VmafOptions mixed;
    test::put(mixed.devices, "cambi", MetricDevice::cpu);
    panel.show_options(VmafOptions{}, {VmafOptions{}, mixed});
    EXPECT_TRUE(custom());  // two videos that differ
    panel.show_device_rows([](std::string_view key) { return key != "cambi"; });
    EXPECT_FALSE(custom());  // only in a metric that is not in the table
    std::vector<PanelField> edited;
    QObject::connect(&panel, &OptionsPanel::field_edited, [&edited](PanelField field) { edited.push_back(field); });
    panel.metrics_device_combo->setCurrentIndex(1);  // CPU
    EXPECT_EQ(edited.size(), metrics_with_a_device().size());
    for (const std::string_view key : metrics_with_a_device()) {
        EXPECT_EQ(panel.read_options().devices.on_gpu(key), key == "cvvdp") << key;  // CVVDP needs a GPU
    }
    panel.show_options(VmafOptions{}, {VmafOptions{}});
    EXPECT_EQ(panel.metrics_device_combo->currentIndex(), 0);
    panel.metrics_device_combo->setCurrentIndex(2);  // Custom
    EXPECT_EQ(edited.size(), metrics_with_a_device().size()) << "nothing was changed yet";
    panel.show_options(VmafOptions{}, {VmafOptions{}});
    EXPECT_TRUE(custom());
}

// Every metric has a selector of its own, in the table's order, shown while the metric is in the table.
TEST(OptionsPanel, EachMetricHasItsOwnSelector) {
    OptionsPanel panel({GpuVendor::nvidia});
    QStringList named;
    for (const QLabel* label : panel.device_list->findChildren<QLabel*>()) {
        named += label->text();
    }
    QStringList expected;
    for (const MetricDefinition& metric : metrics()) {
        if (!metric.is_plane()) {
            expected += QString::fromUtf8(metric.short_label.data(), static_cast<qsizetype>(metric.short_label.size()));
        }
    }
    EXPECT_EQ(named, expected) << named.join(" | ").toStdString();

    // A package without Vship lists only Automatic for GPU-only CVVDP.
    // Open a saved choice from another machine so there is a real change.
    VmafOptions initial;
    initial.devices.set("cvvdp", MetricDevice::vship_hip);
    panel.show_options(initial, {initial});
    std::vector<PanelField> edited;
    QObject::connect(&panel, &OptionsPanel::field_edited, [&edited](PanelField field) { edited.push_back(field); });
    for (const std::string_view key : metrics_with_a_device()) {
        const VmafOptions before = panel.read_options();
        QComboBox* const combo = panel.device_rows.at(key).combo;
        ASSERT_GT(combo->count(), 1) << key;
        combo->setCurrentIndex(combo->currentIndex() == 0 ? combo->count() - 1 : 0);
        const VmafOptions now = panel.read_options();
        VmafOptions wanted = before;
        apply_field(device_field(key), now, wanted, 0);
        EXPECT_NE(now.devices.of(key), before.devices.of(key)) << key;
        EXPECT_TRUE(now == wanted) << key << "'s selector changed another metric's";
        EXPECT_EQ(edited, std::vector{device_field(key)}) << key;
        edited.clear();
    }

    panel.show_device_rows([](std::string_view key) { return key == "ms_ssim_yuv" || key == "vmaf_yuv"; });
    for (const auto& [key, row] : panel.device_rows) {
        // VMAF YUV's Y is VMAF's score, so VMAF's selector is there with it.
        EXPECT_EQ(row.combo->isVisibleTo(&panel), key == "ms_ssim_yuv" || key == "vmaf_yuv" || key == "vmaf") << key;
    }
}

// Only what Vship scores lists the original Vships, those this PC's GPUs can use; CVVDP has no CPU. One chosen on
// another PC is shown all the same.
TEST(OptionsPanel, OnlyVshipsMetricsListItsVersions) {
    const auto listed = [](const OptionsPanel& panel, std::string_view key) {
        QStringList names;
        const QComboBox* const combo = panel.device_rows.at(key).combo;
        for (int item = 0; item < combo->count(); ++item) {
            names += combo->itemText(item);
        }
        return names;
    };
    const auto names_of = [](const std::vector<GpuVendor>& gpus, bool cpu) {
        QStringList names{metric_device_name(MetricDevice::gpu)};
        for (const auto& [build, needed] : {std::pair(VshipBuild::stock, GpuVendor::none),
                                            std::pair(VshipBuild::hip, GpuVendor::amd),
                                            std::pair(VshipBuild::cuda, GpuVendor::nvidia)}) {
            if (vship_build_bundled(build) &&
                (needed == GpuVendor::none || std::ranges::find(gpus, needed) != gpus.end())) {
                names += metric_device_name(device_of_build(build));
            }
        }
        if (cpu) {
            names += metric_device_name(MetricDevice::cpu);
        }
        return names;
    };
    for (const std::vector<GpuVendor>& gpus : {std::vector{GpuVendor::nvidia}, std::vector{GpuVendor::amd},
                                               std::vector{GpuVendor::intel}}) {
        OptionsPanel panel(gpus);
        for (const std::string_view key : metrics_with_a_device()) {
            EXPECT_EQ(listed(panel, key), is_vship_metric(key) ? names_of(gpus, key != "cvvdp")
                                                               : QStringList({"GPU", "CPU"}))
                << key << ": " << listed(panel, key).join(", ").toStdString();
        }
        VmafOptions elsewhere;
        elsewhere.devices.set("cvvdp", gpus.front() == GpuVendor::amd ? MetricDevice::vship_cuda : MetricDevice::vship_hip);
        panel.show_options(elsewhere, {elsewhere});
        EXPECT_TRUE(panel.read_options().devices == elsewhere.devices);
        EXPECT_EQ(panel.metrics_device_combo->currentIndex(), 2);
    }
}

#ifndef __APPLE__  // a Mac always has its GPU
// Without a GPU every metric is on the CPU, and nothing can be chosen.
TEST(OptionsPanel, WithoutAGpuTheMetricsAreOnTheCpu) {
    OptionsPanel no_gpu({});
    no_gpu.show_options(VmafOptions{}, {VmafOptions{}});
    EXPECT_FALSE(no_gpu.metrics_device_combo->isEnabled());
    EXPECT_EQ(no_gpu.metrics_device_combo->currentIndex(), 1);
    EXPECT_FALSE(no_gpu.read_options().devices.on_gpu("cambi"));
}
#endif

// A model choice is open while a video shown asks for its VMAF.
TEST(OptionsPanel, TheModelsFollowTheirVmafs) {
    OptionsPanel panel({});
    panel.show_options(VmafOptions{}, {VmafOptions{}});
    EXPECT_TRUE(panel.model_combo->isEnabled());
    EXPECT_FALSE(panel.model_v1_combo->isEnabled());
    EXPECT_FALSE(panel.model_hdr_combo->isEnabled());

    VmafOptions v1;
    v1.set_metric_enabled("vmaf", false);
    v1.set_metric_enabled("vmaf_v1", true);
    VmafOptions hdr;
    hdr.set_metric_enabled("vmaf", false);
    hdr.set_metric_enabled("vmaf_hdr", true);
    panel.show_options(v1, {v1, hdr});
    EXPECT_FALSE(panel.model_combo->isEnabled());
    EXPECT_TRUE(panel.model_v1_combo->isEnabled());
    EXPECT_TRUE(panel.model_hdr_combo->isEnabled());

    VmafOptions cambi;
    cambi.set_metric_enabled("vmaf", false);
    cambi.set_metric_enabled("cambi", true);
    panel.show_options(cambi, {cambi});
    EXPECT_FALSE(panel.model_combo->isEnabled());
}

// Delete preset is clicked twice (click_twice.h): the first arms it, its line
// naming the preset; the second asks the window to delete it. Showing
// another preset (another video selected) lets go; showing the same one
// again (a refresh) does not.
TEST(OptionsPanel, DeletePresetIsClickedTwice) {
    OptionsPanel panel({});
    const CvvdpDisplay display = builtin_cvvdp_presets().front().settings.display;
    std::string mine = with_user_preset("", "My TV", display);
    mine = with_user_preset(mine, "Den", display);
    CvvdpSettings tv;
    tv.display = display;
    panel.show_cvvdp({tv}, "My TV", mine, false);
    ASSERT_TRUE(panel.cvvdp_delete_button->isEnabled());
    QSignalSpy deleted(&panel, &OptionsPanel::cvvdp_delete_requested);

    panel.cvvdp_delete_button->click();
    EXPECT_EQ(deleted.count(), 0);
    EXPECT_TRUE(panel.cvvdp_delete_line->text().contains("My TV"));
    panel.show_cvvdp({tv}, "My TV", mine, false);  // the same preset shown again
    EXPECT_FALSE(panel.cvvdp_delete_line->text().isEmpty());
    panel.show_cvvdp({tv}, "Den", mine, false);  // another
    EXPECT_TRUE(panel.cvvdp_delete_line->text().isEmpty());
    panel.cvvdp_delete_button->click();
    EXPECT_EQ(deleted.count(), 0);
    EXPECT_TRUE(panel.cvvdp_delete_line->text().contains("Den"));
    panel.cvvdp_delete_button->click();
    EXPECT_EQ(deleted.count(), 1);
    EXPECT_TRUE(panel.cvvdp_delete_line->text().isEmpty());
}

// The pixels drawn in the right half of `image` (filled white first): a
// reason beside an entry is drawn there, the entry's own text at the left.
int drawn_at_right(const QImage& image) {
    int drawn = 0;
    for (int y = 0; y < image.height(); ++y) {
        for (int x = image.width() / 2; x < image.width(); ++x) {
            drawn += image.pixel(x, y) != qRgb(255, 255, 255) ? 1 : 0;
        }
    }
    return drawn;
}

// "Test both (adds a row)" that would add nothing is disabled, its reason
// drawn beside it in the open list, and offered again (no reason) when the
// panel is shown for rows it adds one for: the window shows the panel again
// on each change of the selection, its rows or the reference.
TEST(OptionsPanel, TestBothSaysWhyItAddsNothing) {
    OptionsPanel panel({});
    QComboBox* combo = panel.scale_direction_combo;
    const int both = combo->count() - 1;
    const auto enabled = [combo, both] {
        return (combo->model()->index(both, 0).flags() & Qt::ItemIsEnabled) != 0;
    };
    const auto drawn = [combo, both] {
        const QModelIndex index = combo->model()->index(both, 0);
        QStyleOptionViewItem option;
        option.initFrom(combo->view());
        option.font = combo->font();
        const QSize hint = combo->itemDelegate()->sizeHint(option, index);
        QImage image(hint.width() * 2, hint.height(), QImage::Format_RGB32);
        image.fill(Qt::white);
        option.rect = image.rect();
        option.state &= ~QStyle::State_Enabled;
        QPainter painter(&image);
        combo->itemDelegate()->paint(&painter, option, index);
        painter.end();
        return std::pair(hint.width(), drawn_at_right(image));
    };
    EXPECT_TRUE(enabled());

    panel.show_test_both(QStringLiteral("already added"));
    EXPECT_FALSE(enabled());
    EXPECT_EQ(combo->itemData(both, choice_note_role).toString(), QStringLiteral("already added"));
    const auto [width_with_note, with_note] = drawn();
    EXPECT_GT(with_note, 0);

    panel.show_test_both(QString());  // another selection, which it adds a row for
    EXPECT_TRUE(enabled());
    EXPECT_FALSE(combo->itemData(both, choice_note_role).isValid());
    const auto [width, without_note] = drawn();
    EXPECT_EQ(without_note, 0);
    EXPECT_GT(width_with_note, width);  // the open list is widened for the reason
}

// "Also score CVVDP on"'s menu: a display that would add nothing is an
// entry the keyboard passes over, its name and reason drawn by its widget.
TEST(OptionsPanel, AMenuEntryThatAddsNothingSaysWhy) {
    QMenu menu;
    menu.addAction(QStringLiteral("30-inch 4K HDR monitor, dim room"));
    QAction* own = add_refused_action(&menu, QStringLiteral("30-inch 4K monitor, office"),
                                      QStringLiteral("its own display"));
    EXPECT_FALSE(own->isEnabled());
    EXPECT_EQ(own->text(), QStringLiteral("30-inch 4K monitor, office"));
    auto* entry = qobject_cast<QWidgetAction*>(own)->defaultWidget();
    ASSERT_NE(entry, nullptr);
    EXPECT_EQ(entry->accessibleDescription(), QStringLiteral("its own display"));
    const QSize hint = entry->sizeHint();
    EXPECT_GT(hint.width(), entry->fontMetrics().horizontalAdvance(own->text()) +
                                entry->fontMetrics().horizontalAdvance(QStringLiteral("its own display")) * 9 / 10);
    menu.show();  // as it opens: the entry's widget is drawn in it
    const QRect place = menu.actionGeometry(own);
    EXPECT_GE(place.width(), hint.width());
    QImage image(place.size(), QImage::Format_RGB32);
    image.fill(Qt::white);
    entry->render(&image, {}, {}, QWidget::DrawChildren);
    menu.hide();
    EXPECT_GT(drawn_at_right(image), 0);
}

}  // namespace
}  // namespace vml::app
