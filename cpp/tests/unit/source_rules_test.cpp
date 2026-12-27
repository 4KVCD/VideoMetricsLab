// Source policies in docs/ARCHITECTURE.md. Read each file once, including
// the window's sources in builds without Qt.
#include <gtest/gtest.h>

#include <algorithm>
#include <cctype>
#include <map>
#include <set>
#include <string>
#include <string_view>
#include <vector>

#include "source_files.h"
#include "vml/python_text.h"

namespace {

bool identifier_char(unsigned char c) {
    return std::isalnum(c) || c == '_';
}

// Skip comments as whitespace, even between words on different lines.
// Return one identifier or punctuation mark so QDialog::accept stays legal.
std::string_view next_token(std::string_view& code) {
    while (!code.empty()) {
        if (code.starts_with("//")) {
            code.remove_prefix(std::min(code.find('\n'), code.size()));
        } else if (code.starts_with("/*")) {
            const auto end = code.find("*/", 2);
            code.remove_prefix(end == code.npos ? code.size() : end + 2);
        } else if (std::isspace(static_cast<unsigned char>(code.front()))) {
            code.remove_prefix(1);
        } else {
            std::size_t length = 0;
            while (length < code.size() && identifier_char(code[length])) {
                ++length;
            }
            const auto token = code.substr(0, length ? length : 1);
            code.remove_prefix(token.size());
            return token;
        }
    }
    return {};
}

std::vector<std::string> dialog_errors(std::string_view file, std::string_view text) {
    std::vector<std::string> errors;
    if (text.find("Dialog") == text.npos && text.find("QMessageBox") == text.npos &&
        text.find("QErrorMessage") == text.npos) {
        return errors;
    }
    const auto name = file.substr(file.rfind('/') + 1);
    const bool wrapper = name == "app_dialog.h" || name == "app_dialog.cpp";
    auto code = text;
    std::string_view previous;
    while (!code.empty()) {
        const auto word = next_token(code);
        const auto report = [&](const char* suggestion) {
            const auto line = 1 + std::count(text.data(), word.data(), '\n');
            errors.push_back(std::to_string(line) + ": " + std::string(word) + ": " + suggestion);
        };
        if (word == "QFileDialog" && name != "dialogs.cpp") {
            report("Use Dialogs for file pickers");
        } else if (!wrapper && (word == "QMessageBox" || word == "QInputDialog" || word == "QProgressDialog" ||
                                word == "QColorDialog" || word == "QErrorMessage")) {
            report("Use the dialog helpers in app_dialog.h");
        } else if (!wrapper && word == "QDialog") {
            auto after = code;
            const auto variable = next_token(after);
            const auto init = next_token(after);
            if (previous == "public" || previous == "new" ||
                (!variable.empty() && identifier_char(variable.front()) && (init == "(" || init == "{" || init == ";"))) {
                report("Build dialogs on AppDialog");
            }
        }
        previous = word;
    }
    return errors;
}

// MSVC C2026 limits each raw literal before concatenation, in bytes.
std::vector<std::string> long_literals(std::string_view text, std::size_t limit) {
    std::vector<std::string> errors;
    for (auto at = text.find("R\""); at != text.npos; at = text.find("R\"", at + 2)) {
        const auto open = text.find('(', at + 2);
        if (open == text.npos || open - at - 2 > 16 || (at && identifier_char(text[at - 1]))) {
            continue;
        }
        const auto delimiter = text.substr(at + 2, open - at - 2);
        if (delimiter.find_first_of(" \\\")\n") != text.npos) {
            continue;
        }
        const auto close = text.find(")" + std::string(delimiter) + "\"", open + 1);
        if (close == text.npos) {
            continue;
        }
        const auto bytes = close - open - 1;
        if (bytes > limit) {
            const auto line = 1 + std::count(text.data(), text.data() + at, '\n');
            errors.push_back(std::to_string(line) + ": " + std::to_string(bytes) + " bytes");
        }
        at = close;
    }
    return errors;
}

struct Uses {
    int os = 0;
    int maker = 0;
    std::set<std::string_view> headers{};
};

bool shared_source(std::string_view file) {
    const auto stem = file.substr(0, file.rfind('.'));
    return !file.ends_with(".mm") && !stem.ends_with("_windows") && !stem.ends_with("_posix") &&
           !stem.ends_with("_linux") && !stem.ends_with("_mac") && file != "app/native_device.cpp" &&
           file != "app/native_presentation.cpp";
}

// Maker mentions count even in comments. PCI IDs are case-insensitive.
int maker_mentions(std::string_view text) {
    int count = 0;
    for (const std::string_view word : {"GpuVendor::nvidia", "GpuVendor::intel", "GpuVendor::amd"}) {
        for (auto at = text.find(word); at != text.npos; at = text.find(word, at + word.size())) {
            ++count;
        }
    }
    for (auto at = text.find('0'); at != text.npos; at = text.find('0', at + 1)) {
        if (at + 6 <= text.size() && (text[at + 1] == 'x' || text[at + 1] == 'X')) {
            const auto id = vml::ascii_lower(text.substr(at, 6));
            if (id == "0x10de" || id == "0x1002" || id == "0x8086" || id == "0x106b") {
                ++count;
            }
        }
    }
    return count;
}

Uses uses_in(std::string_view file, std::string_view text) {
    Uses uses;
    const bool branches = shared_source(file);
    const bool frontend = (file.starts_with("app/") || file.starts_with("cli/")) &&
                          file.find('/') == file.rfind('/') && !file.ends_with(".mm");
    if (branches) {
        uses.maker = maker_mentions(text);
    }
    constexpr std::string_view prefix = "#include \"vml/";
    for (auto at = text.find('#'); at != text.npos; at = text.find('#', at + 1)) {
        const auto start = text.rfind('\n', at) + 1;
        const auto line = text.substr(start, text.find('\n', at) - start);
        if (frontend && line.starts_with(prefix)) {
            const auto end = line.find(".h\"", prefix.size());
            const auto header = line.substr(prefix.size(), end - prefix.size());
            if (end != line.npos && (header == "ffprobe" || header == "crop_detect" || header == "metric_cache" ||
                                     header == "saved_index" || header == "job_runner" || header == "film_grain_detect")) {
                uses.headers.insert(header);
            }
        }
        if (!branches || line.find_first_not_of(" \t") != at - start) {
            continue;
        }
        const auto directive = vml::python_strip(line.substr(at - start + 1));
        if (!directive.starts_with("if") && !directive.starts_with("elif")) {
            continue;
        }
        for (const auto macro : {"_WIN32", "_WIN64", "__APPLE__", "__MACH__", "TARGET_OS_", "__linux__",
                                 "__unix__", "Q_OS_"}) {
            if (directive.find(macro) != directive.npos) {
                ++uses.os;
                break;
            }
        }
    }
    return uses;
}

TEST(SourceRules, ProjectSources) {
    const auto dialogs = "// QMessageBox\nQMessageBox::warning(); /* QFileDialog */\n"
                         "class X : public\nQDialog {}; new /* gap */ QDialog;\nQDialog dlg\n(this);";
    EXPECT_EQ(dialog_errors("x.cpp", dialogs).size(), 4u);
    EXPECT_TRUE(dialog_errors("app_dialog.cpp", dialogs).empty());
    EXPECT_TRUE(dialog_errors("dialogs.cpp", "QFileDialog QDialog::accept QDialogButtonBox MyQMessageBox").empty());
    EXPECT_EQ(dialog_errors("app_dialog.h", "QFileDialog").size(), 1u);
    EXPECT_EQ(long_literals("a = R\"(12345678901234567890)\";\nb = R\"x(short)x\";", 10),
              std::vector<std::string>{"1: 20 bytes"});

    constexpr auto sample = "#if defined(_WIN32)\n # elif __APPLE__\n#endif\n#ifdef _MSC_VER\n"
                            "GpuVendor::amd GpuVendor::intel // 0X10dE\n#include \"vml/ffprobe.h\"\n";
    const auto uses = uses_in("app/x.cpp", sample);
    EXPECT_EQ(uses.os, 2);
    EXPECT_EQ(uses.maker, 3);
    EXPECT_EQ(uses.headers, std::set<std::string_view>{"ffprobe"});
    const auto windows = uses_in("app/x_windows.cpp", sample);
    EXPECT_EQ(windows.os, 0);
    EXPECT_EQ(windows.maker, 0);
    EXPECT_EQ(windows.headers, uses.headers);
    EXPECT_TRUE(uses_in("cli/sub/x.h", sample).headers.empty());

    // Exact allowances in both directions. Move platform decisions behind
    // platform/ or the decoder table, and shared rules into core/application.
    // File, OS directive count, maker mentions, direct engine includes.
    std::map<std::string, Uses> remaining{
        {"app/app_dialog.cpp", {3, 0}},
        {"app/app_dialog.h", {1, 0}},
        {"app/bitrate_panel.cpp", {0, 0, {"ffprobe"}}},
        {"app/black_bars_ahead.cpp", {0, 0, {"crop_detect"}}},
        {"app/dialogs.cpp", {0, 0, {"ffprobe"}}},
        {"app/export_image.h", {1, 0}},
        {"app/exports.cpp", {0, 0, {"metric_cache"}}},
        {"app/ffmpeg_api.h", {2, 0}},
        {"app/ffmpeg_presence.cpp", {7, 0}},
        {"app/ffmpeg_setup_dialog.cpp", {1, 0}},
        {"app/formatting.cpp", {0, 0, {"film_grain_detect"}}},
        {"app/frame_compare_panel.cpp", {5, 0, {"crop_detect"}}},
        {"app/i18n.cpp", {1, 0}},
        {"app/key_bindings.cpp", {1, 0}},
        {"app/key_bindings.h", {1, 0}},
        {"app/keyboard.cpp", {2, 0}},
        {"app/main.cpp", {7, 0}},
        {"app/main_window.cpp", {7, 0, {"metric_cache"}}},
        {"app/main_window.h", {0, 0, {"job_runner"}}},
        {"app/main_window_options.cpp", {0, 0, {"crop_detect", "metric_cache"}}},
        {"app/main_window_rows.cpp", {0, 0, {"metric_cache"}}},
        {"app/main_window_run.cpp", {0, 0, {"metric_cache"}}},
        {"app/main_window_saved_scores.cpp", {0, 0, {"metric_cache"}}},
        {"app/native_decoder.cpp", {12, 0}},
        {"app/native_device.h", {3, 0}},
        {"app/native_frame.h", {2, 0}},
        {"app/native_presentation.h", {4, 0}},
        {"app/native_soundtrack.cpp", {21, 0}},
        {"app/native_soundtrack.h", {1, 0}},
        {"app/options_panel.cpp", {5, 3}},
        {"app/result_tabs.cpp", {0, 0, {"crop_detect"}}},
        {"app/row_cells.cpp", {0, 0, {"crop_detect"}}},
        {"app/row_metrics.cpp", {0, 0, {"metric_cache"}}},
        {"app/saved_results_panel.cpp", {1, 0, {"metric_cache"}}},
        {"app/saved_results_panel.h", {0, 0, {"metric_cache"}}},
        {"app/screen_frame_clock.cpp", {2, 0}},
        {"app/screen_frame_clock.h", {2, 0}},
        {"app/self_test.cpp", {3, 2}},
        {"app/series_colors.cpp", {1, 0}},
        {"app/settings_panel.cpp", {0, 0, {"crop_detect", "metric_cache", "saved_index"}}},
        {"app/shortcuts.cpp", {2, 0}},
        {"app/stream_records.cpp", {0, 0, {"metric_cache"}}},
        {"app/tab_widgets.cpp", {2, 0}},
        {"app/tab_widgets.h", {1, 0}},
        {"app/theme_colours.cpp", {2, 0}},
        {"app/title_bar.h", {1, 0}},
        {"app/title_buttons.cpp", {1, 0}},
        {"app/video_compare_view.cpp", {3, 0}},
        {"app/window_helpers.h", {2, 0}},
        {"app/window_reads.cpp", {0, 0, {"metric_cache"}}},
        {"app/window_run.h", {0, 0, {"job_runner"}}},
        {"cli/align.cpp", {0, 0, {"ffprobe"}}},
        {"cli/arguments.cpp", {0, 0, {"crop_detect", "ffprobe"}}},
        {"cli/bitrate.cpp", {0, 0, {"ffprobe", "metric_cache"}}},
        {"cli/common.cpp", {0, 0, {"metric_cache"}}},
        {"cli/compare.cpp", {2, 0, {"ffprobe", "job_runner", "metric_cache"}}},
        {"cli/compare_options.cpp", {1, 0}},
        {"cli/compare_options.h", {1, 0}},
        {"cli/compare_outputs.cpp", {0, 0, {"ffprobe", "metric_cache"}}},
        {"cli/compare_parts.h", {0, 0, {"job_runner"}}},
        {"cli/compare_reads.h", {0, 0, {"ffprobe"}}},
        {"cli/comparison_planner.cpp", {0, 0, {"crop_detect", "ffprobe", "metric_cache"}}},
        {"cli/inspect.cpp", {0, 0, {"ffprobe"}}},
        {"cli/main.cpp", {1, 0}},
        {"cli/path_arguments.cpp", {2, 0}},
        {"cli/saved.cpp", {0, 0, {"metric_cache", "saved_index"}}},
        {"core/include/vml/ffmpeg_tools.h", {1, 0}},
        {"core/include/vml/vmaf_vulkan.h", {0, 4}},
        {"core/src/app_log.cpp", {1, 0}},
        {"core/src/butteraugli.cpp", {2, 0}},
        {"core/src/decoder_choice.cpp", {2, 0}},
        {"core/src/direct_builtin.cpp", {1, 0}},
        {"core/src/ffmpeg_tools.cpp", {6, 0}},
        {"core/src/film_grain_scoring.cpp", {1, 0}},
        {"core/src/gpu_decoders.cpp", {0, 3}},
        {"core/src/gpu_frames_parts.h", {1, 0}},
        {"core/src/gpu_share.cpp", {0, 1}},
        {"core/src/hardware_decoding.cpp", {4, 8}},
        {"core/src/isolated.cpp", {1, 0}},
        {"core/src/job_run.cpp", {1, 0}},
        {"core/src/model_select.cpp", {1, 0}},
        {"core/src/python_text.cpp", {1, 0}},
        {"core/src/saved_relocation.cpp", {5, 0}},
        {"core/src/score_validity.cpp", {2, 0}},
        {"core/src/ssimulacra2.cpp", {1, 0}},
        {"core/src/structural_gpu.cpp", {0, 1}},
        {"core/src/temp_files.cpp", {1, 0}},
        {"core/src/time_format.cpp", {1, 0}},
        {"core/src/update_check.cpp", {2, 0}},
        {"core/src/video.cpp", {0, 7}},
        {"core/src/vmaf_cuda.cpp", {1, 0}},
        {"core/src/vship.cpp", {1, 1}},
        {"core/src/vship_builds.h", {0, 2}},
        {"core/src/vship_frames.h", {1, 0}},
        {"core/src/vulkan_loader.cpp", {5, 6}},
    };
    for (const std::string_view part : {"app", "cli", "core", "platform", "tests"}) {
        vml::test::visit_sources(part, [&](const std::string& file, std::string_view text) {
            constexpr std::size_t limit = 16380;
            if (text.size() > limit) {
                for (const auto& literal : long_literals(text, limit)) {
                    ADD_FAILURE() << file << ":" << literal << " exceeds MSVC's 16,380-byte limit (C2026)";
                }
            }
            if (part == "app") {
                for (const auto& error : dialog_errors(file, text)) {
                    ADD_FAILURE() << file << ":" << error;
                }
            }
            if (part == "app" || part == "cli" || part == "core") {
                const auto actual = uses_in(file, text);
                const auto entry = remaining.extract(file);
                const Uses allowed = entry.empty() ? Uses{} : entry.mapped();
                EXPECT_EQ(actual.os, allowed.os) << file << " OS branches";
                EXPECT_EQ(actual.maker, allowed.maker) << file << " GPU maker mentions";
                EXPECT_EQ(actual.headers, allowed.headers) << file << " direct engine includes";
            }
        });
    }
    for (const auto& entry : remaining) {
        ADD_FAILURE() << "Remove obsolete allowances for " << entry.first;
    }
}

}  // namespace
