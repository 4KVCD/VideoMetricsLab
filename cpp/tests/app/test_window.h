// A window under test: one MainWindow for a suite's tests (WindowTest), made
// without starting FFmpeg, and what tests of any window do with one.
#pragma once

#include <QApplication>
#include <QPushButton>
#include <QSize>
#include <QTabWidget>
#include <QTest>
#include <QWidget>

#include <gtest/gtest.h>

#include <chrono>
#include <filesystem>
#include <fstream>
#include <future>
#include <iterator>
#include <optional>
#include <string>
#include <system_error>
#include <utility>

#include "main_window.h"
#include "run_controller.h"
#include "test_data.h"
#include "test_session.h"
#include "../device_groups.h"
#include "vml/ffmpeg_tools.h"
#include "vml/pair_job.h"
#include "vml/settings.h"

namespace vml::app {

// The check of FFmpeg and ffprobe a window starts with, answered: found and
// new enough. The check itself starts both, 0.1 s a window, and where the PC
// has none the window shows its banner, which moves the rest of it. Their
// paths name no program. What looks for the tools by itself (a video being
// read, the Bitrate Viewer) still finds the PC's.
inline std::future<ToolsStatus> tools_found() {
    const auto found = [](const std::string& name) {
        ToolStatus tool;
        tool.name = name;
        tool.path = "no such " + name;
        tool.runnable = true;
        tool.version = {9, 0, 1};
        return tool;
    };
    std::promise<ToolsStatus> checked;
    checked.set_value({.ffmpeg = found("ffmpeg"), .ffprobe = found("ffprobe")});
    return checked.get_future();
}

// `window` made the active one, whose shortcuts work and whose focus widget
// is the application's: false where it did not become it in 5 s. Not
// QTest::qWaitForWindowActive, which can answer before Qt's own active
// window has changed.
inline bool activate(QWidget* window) {
    window->activateWindow();
    return QTest::qWaitFor([window] { return QApplication::activeWindow() == window; });
}

// The button of `parent` that says `text`; null where there is none.
inline QPushButton* button_saying(const QWidget* parent, const QString& text) {
    QPushButton* found = nullptr;
    for (QPushButton* button : parent->findChildren<QPushButton*>()) {
        if (button->text() == text) {
            EXPECT_EQ(found, nullptr) << "two buttons say " << text.toStdString();
            found = button;
        }
    }
    return found;
}

inline VideoInfo window_clip(const std::filesystem::path& path, double seconds = 10, double fps = 30) {
    VideoInfo info = test::video(640, 360, path);
    info.fps = info.nominal_fps = info.average_fps = fps;
    info.duration = seconds;
    info.codec_name = "h264";
    info.format_name = "matroska,webm";
    return info;
}

// A suite with one window for all its tests, made before the first and
// deleted after the last, the settings file then as it was. A suite that
// wants other settings has a SetUpTestSuite of its own that calls
// make_window.
class WindowTest : public ::testing::Test {
protected:
    static void SetUpTestSuite() { make_window(Settings::load()); }
    static void TearDownTestSuite() {
        delete window_;
        window_ = nullptr;
        tabs_ = nullptr;
        put_settings_file_back();
    }

    // `size`: not given, the window's own. `tools`: not valid, the window
    // checks for FFmpeg itself.
    // The one-time hint at Add/remove metrics counts as shown: it would take the keys.
    static void make_window(Settings settings, QSize size = {}, std::future<ToolsStatus> tools = tools_found()) {
        settings.metrics_hint_shown = true;
        // The stand-in tools report success. Do not warm up physical hardware
        // decoders for a nonexistent FFmpeg executable on any platform.
        if (tools.valid()) settings.default_gpu_decode = false;
        std::ifstream file(Settings::file(), std::ios::binary);
        settings_file_ = file ? std::optional(std::string(std::istreambuf_iterator<char>(file), {})) : std::nullopt;
        window_ = new MainWindow(settings, test_session(), std::move(tools));
        if (size.isValid()) {
            window_->resize(size);
        }
        window_->show();
        QApplication::processEvents();
        tabs_ = window_->findChild<QTabWidget*>();
        ASSERT_NE(tabs_, nullptr);
    }

    static void uncheck_metrics(RowData& row) {
        row.options = options_for_metrics(row.options, {});
        row.extra_metric_keys.clear();
    }
    // Only CPU PSNR, so a simulated run never waits on GPU probes.
    static auto add_psnr_row(const std::filesystem::path& path) {
        auto row = window_->default_row(path);
        window_->add_table_row(row);
        uncheck_metrics(*row);
        row->options.set_metric_enabled("psnr", true);
        test::put(row->options.devices, "vmaf", MetricDevice::cpu);
        test::put(row->options.devices, "psnr", MetricDevice::cpu);
        row->options.gpu_decode = false;
        return row;
    }

    static void clear_rows() { window_->remove_all_rows(); }
    static bool run_started() { return window_->run_controller_->running(); }
    static void finish_table_run(bool cancelled);
    static QString run_summary() { return window_->run_controller_->summary(); }
    static void finish_run() {
        if (!window_->run_controller_->running()) return;
        window_->run_controller_->cancel_if_running();
        join_run();
    }
    static void join_run() {
        ASSERT_TRUE(window_->run_controller_->running());
        window_->run_controller_->wait_if_running();
        QApplication::sendPostedEvents(window_, QEvent::MetaCall);
        EXPECT_FALSE(window_->run_controller_->running());
    }

    // settings.json, read once the window has saved its settings.
    static Settings saved_settings() {
        EXPECT_TRUE(window_->settings_writer_.wait_until_saved(std::chrono::seconds(30)));
        return Settings::load();
    }

    static inline MainWindow* window_ = nullptr;
    static inline QTabWidget* tabs_ = nullptr;

private:
    static void put_settings_file_back() {
        if (settings_file_) {
            std::ofstream(Settings::file(), std::ios::binary) << *settings_file_;
        } else {
            std::error_code ignored;
            std::filesystem::remove(Settings::file(), ignored);
        }
    }
    static inline std::optional<std::string> settings_file_;  // before the window; nothing: there was none
};

}  // namespace vml::app
