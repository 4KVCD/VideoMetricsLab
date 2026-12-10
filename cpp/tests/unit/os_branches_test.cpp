// The shared code's branches on the OS and on the GPU's maker, held to the
// counts below. Code that branches on the OS or the maker reaches only that
// OS or maker: what one OS or maker does belongs behind the platform layer
// (platform/), in a file of its own (*_windows.cpp, *_posix.cpp, *_mac.mm) or
// in the decoder table (core/src/gpu_decoders.cpp), so that a feature
// written once reaches every OS and maker. Each file's count is exact both
// ways: a new branch fails, and so does one that is gone, so that the list
// shrinks.
//
// Not seen: the run-time branches one counted #if feeds (a constant set from
// it), and files compiled for one OS without a suffix but those named below.
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <filesystem>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <string_view>

namespace {

// The macros that name an OS; not the compiler's (_MSC_VER) nor the
// processor's (__aarch64__).
constexpr std::array<std::string_view, 8> os_macros{"_WIN32",     "_WIN64",    "__APPLE__", "__MACH__",
                                                    "TARGET_OS_", "__linux__", "__unix__",  "Q_OS_"};
// The makers by name, and their PCI ids (lower case: the text is lowered first).
constexpr std::array<std::string_view, 3> maker_names{"GpuVendor::nvidia", "GpuVendor::intel", "GpuVendor::amd"};
constexpr std::array<std::string_view, 4> maker_ids{"0x10de", "0x1002", "0x8086", "0x106b"};

// Compiled for Windows alone (app/CMakeLists.txt: WIN32 AND MSVC), without a
// suffix; their Mac twins are native_*_mac.mm.
constexpr std::array<std::string_view, 2> per_os_files{"app/native_device.cpp", "app/native_presentation.cpp"};

struct Branches {
    int count;
    std::string_view kind;  // "os": #if, #ifdef, #ifndef and #elif lines naming an OS; "maker": mentions, comments too
    std::string_view file;  // from cpp/
};

// Today's, in the files' order.
constexpr Branches listed[] = {
    {3, "os", "app/app_dialog.cpp"},
    {1, "os", "app/app_dialog.h"},
    {1, "os", "app/export_image.h"},
    {2, "os", "app/ffmpeg_api.h"},
    {7, "os", "app/ffmpeg_presence.cpp"},
    {1, "os", "app/ffmpeg_setup_dialog.cpp"},
    {5, "os", "app/frame_compare_panel.cpp"},
    {1, "os", "app/i18n.cpp"},
    {1, "os", "app/key_bindings.cpp"},
    {1, "os", "app/key_bindings.h"},
    {2, "os", "app/keyboard.cpp"},
    {7, "os", "app/main.cpp"},
    {7, "os", "app/main_window.cpp"},
    {13, "os", "app/native_decoder.cpp"},
    {2, "os", "app/native_decoder.h"},
    {3, "os", "app/native_device.h"},
    {4, "os", "app/native_presentation.h"},
    {21, "os", "app/native_soundtrack.cpp"},
    {1, "os", "app/native_soundtrack.h"},
    {3, "maker", "app/options_panel.cpp"},
    {6, "os", "app/options_panel.cpp"},
    {1, "os", "app/saved_results_panel.cpp"},
    {2, "os", "app/screen_frame_clock.cpp"},
    {2, "os", "app/screen_frame_clock.h"},
    {2, "maker", "app/self_test.cpp"},
    {3, "os", "app/self_test.cpp"},
    {1, "os", "app/series_colors.cpp"},
    {3, "os", "app/settings_appearance.cpp"},
    {1, "os", "app/settings_panel.cpp"},
    {2, "os", "app/shortcuts.cpp"},
    {2, "os", "app/tab_widgets.cpp"},
    {1, "os", "app/tab_widgets.h"},
    {1, "os", "app/theme_colours.cpp"},
    {1, "os", "app/title_bar.h"},
    {1, "os", "app/title_buttons.cpp"},
    {3, "os", "app/video_compare_view.cpp"},
    {2, "os", "app/window_helpers.h"},
    {2, "os", "cli/compare.cpp"},
    {1, "os", "cli/compare_options.cpp"},
    {1, "os", "cli/compare_options.h"},
    {1, "os", "cli/main.cpp"},
    {2, "os", "cli/path_arguments.cpp"},
    {1, "os", "core/include/vml/ffmpeg_tools.h"},
    {3, "maker", "core/include/vml/vmaf_vulkan.h"},
    {1, "os", "core/src/app_log.cpp"},
    {1, "os", "core/src/butteraugli.cpp"},
    {2, "os", "core/src/butteraugli_kernels.cpp"},
    {2, "os", "core/src/decoder_choice.cpp"},
    {6, "os", "core/src/ffmpeg_tools.cpp"},
    {1, "os", "core/src/film_grain_scoring.cpp"},
    {3, "maker", "core/src/gpu_decoders.cpp"},
    {1, "os", "core/src/gpu_frames_parts.h"},
    {2, "maker", "core/src/gpu_share.cpp"},
    {9, "maker", "core/src/hardware_decoding.cpp"},
    {5, "os", "core/src/hardware_decoding.cpp"},
    {1, "os", "core/src/isolated.cpp"},
    {1, "os", "core/src/job_run.cpp"},
    {1, "os", "core/src/model_select.cpp"},
    {1, "os", "core/src/python_text.cpp"},
    {5, "os", "core/src/saved_relocation.cpp"},
    {1, "os", "core/src/score_summary.cpp"},
    {2, "os", "core/src/score_validity.cpp"},
    {1, "os", "core/src/ssimulacra2.cpp"},
    {1, "os", "core/src/temp_files.cpp"},
    {1, "os", "core/src/time_format.cpp"},
    {2, "os", "core/src/update_check.cpp"},
    {7, "maker", "core/src/video.cpp"},
    {1, "os", "core/src/vmaf_cuda.cpp"},
    {3, "maker", "core/src/vship.cpp"},
    {1, "os", "core/src/vship.cpp"},
    {1, "os", "core/src/vship_frames.h"},
    {6, "maker", "core/src/vulkan_loader.cpp"},
    {5, "os", "core/src/vulkan_loader.cpp"},
};

// The #if, #ifdef, #ifndef and #elif lines of `text` that name an OS.
int os_branch_lines(std::string_view text) {
    int count = 0;
    for (std::size_t start = 0; start < text.size();) {
        const std::size_t end = std::min(text.find('\n', start), text.size());
        std::string_view line = text.substr(start, end - start);
        start = end + 1;
        const auto skip_blanks = [&line] { line.remove_prefix(std::min(line.find_first_not_of(" \t"), line.size())); };
        skip_blanks();
        if (!line.starts_with('#')) {
            continue;
        }
        line.remove_prefix(1);
        skip_blanks();
        if (!line.starts_with("if") && !line.starts_with("elif")) {
            continue;
        }
        if (std::ranges::any_of(
                os_macros, [line](std::string_view macro) { return line.find(macro) != std::string_view::npos; })) {
            ++count;
        }
    }
    return count;
}

int occurrences(std::string_view text, std::string_view word) {
    int count = 0;
    for (std::size_t at = text.find(word); at != std::string_view::npos; at = text.find(word, at + word.size())) {
        ++count;
    }
    return count;
}

// The makers named in `text`, by GpuVendor or by PCI id (in either case).
int maker_mentions(std::string_view text) {
    int count = 0;
    for (const std::string_view name : maker_names) {
        count += occurrences(text, name);
    }
    std::string lowered(text);
    std::ranges::transform(lowered, lowered.begin(),
                           [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    for (const std::string_view id : maker_ids) {
        count += occurrences(lowered, id);
    }
    return count;
}

bool per_os(const std::string& file) {
    const std::string stem = std::filesystem::path(file).stem().string();
    return std::ranges::any_of(std::array<std::string_view, 4>{"_windows", "_posix", "_linux", "_mac"},
                               [&stem](std::string_view suffix) { return stem.ends_with(suffix); }) ||
           std::ranges::find(per_os_files, file) != per_os_files.end();
}

TEST(OsBranches, SharedCodeBranchesOnlyWhereListed) {
    // The counters count: two OS lines (an #elif among them, not the #endif,
    // nor the compiler's), and three makers, one by its id in capitals.
    const std::string sample =
        "#if defined(_WIN32)\n#elif __APPLE__\n#endif\n#ifdef _MSC_VER\n"
        "if (v == GpuVendor::amd || v == GpuVendor::intel) {} // 0x10DE\n";
    EXPECT_EQ(os_branch_lines(sample), 2);
    EXPECT_EQ(maker_mentions(sample), 3);

    std::map<std::string, int> found;  // "<kind> <file>"
    const std::filesystem::path root(VML_SOURCE_DIR);
    for (const char* part : {"app", "cli", "core"}) {
        for (const auto& entry : std::filesystem::recursive_directory_iterator(root / part)) {
            const std::filesystem::path& path = entry.path();
            const std::string file = path.lexically_relative(root).generic_string();
            if (!entry.is_regular_file() || (path.extension() != ".cpp" && path.extension() != ".h") || per_os(file)) {
                continue;
            }
            std::ifstream stream(path, std::ios::binary);
            std::stringstream text;
            text << stream.rdbuf();
            const std::string content = text.str();
            if (const int os = os_branch_lines(content); os > 0) {
                found["os " + file] = os;
            }
            if (const int maker = maker_mentions(content); maker > 0) {
                found["maker " + file] = maker;
            }
        }
    }
    ASSERT_FALSE(found.empty());  // the sources were found

    std::map<std::string, int> expected;
    for (const Branches& branches : listed) {
        expected[std::string(branches.kind) + " " + std::string(branches.file)] = branches.count;
    }
    for (const auto& [key, count] : found) {
        const auto listed_count = expected.find(key);
        if (listed_count == expected.end() || listed_count->second != count) {
            ADD_FAILURE() << key << ": " << count << " branches on the "
                          << (key.starts_with("os") ? "OS" : "GPU's maker")
                          << ". Move them behind platform/, into a file of one OS or into the decoder table; or, on "
                             "purpose, list {"
                          << count << ", \"" << key.substr(0, key.find(' ')) << "\", \""
                          << key.substr(key.find(' ') + 1) << "\"} in os_branches_test.cpp";
        }
    }
    for (const auto& [key, count] : expected) {
        if (!found.contains(key)) {
            ADD_FAILURE() << key << " has no branches left: remove its line from os_branches_test.cpp";
        }
    }
}

}  // namespace
