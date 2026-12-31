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

// Keep engine-only dependencies out of new top-level GUI and CLI files.
using Headers = std::set<std::string_view>;

Headers engine_headers(std::string_view text) {
    static const Headers restricted{"ffprobe", "crop_detect", "metric_cache", "saved_index", "job_runner",
                                    "film_grain_detect"};
    constexpr std::string_view prefix = "#include \"vml/";
    Headers headers;
    for (auto at = text.find(prefix); at != text.npos; at = text.find(prefix, at)) {
        at += prefix.size();
        const auto end = text.find(".h\"", at);
        if (end == text.npos) break;
        const auto name = text.substr(at, end - at);
        if (restricted.contains(name)) headers.insert(name);
    }
    return headers;
}

TEST(SourceRules, ProjectSources) {
    std::map<std::string, Headers> remaining{
        {"app/bitrate_panel.cpp", {"ffprobe"}},
        {"app/black_bars_ahead.cpp", {"crop_detect"}},
        {"app/dialogs.cpp", {"ffprobe"}},
        {"app/exports.cpp", {"metric_cache"}},
        {"app/formatting.cpp", {"film_grain_detect"}},
        {"app/frame_compare_panel.cpp", {"crop_detect"}},
        {"app/main_window.cpp", {"metric_cache"}},
        {"app/main_window.h", {"job_runner"}},
        {"app/main_window_options.cpp", {"crop_detect", "metric_cache"}},
        {"app/main_window_rows.cpp", {"metric_cache"}},
        {"app/main_window_run.cpp", {"metric_cache"}},
        {"app/main_window_saved_scores.cpp", {"metric_cache"}},
        {"app/result_tabs.cpp", {"crop_detect"}},
        {"app/row_cells.cpp", {"crop_detect"}},
        {"app/row_metrics.cpp", {"metric_cache"}},
        {"app/saved_results_panel.cpp", {"metric_cache"}},
        {"app/saved_results_panel.h", {"metric_cache"}},
        {"app/settings_panel.cpp", {"metric_cache"}},
        {"app/settings_saved_results.cpp", {"crop_detect", "metric_cache", "saved_index"}},
        {"app/stream_records.cpp", {"metric_cache"}},
        {"app/window_reads.cpp", {"metric_cache"}},
        {"app/window_run.h", {"job_runner"}},
        {"cli/align.cpp", {"ffprobe"}},
        {"cli/arguments.cpp", {"crop_detect", "ffprobe"}},
        {"cli/bitrate.cpp", {"ffprobe", "metric_cache"}},
        {"cli/common.cpp", {"metric_cache"}},
        {"cli/compare.cpp", {"ffprobe", "job_runner", "metric_cache"}},
        {"cli/compare_outputs.cpp", {"ffprobe", "metric_cache"}},
        {"cli/compare_parts.h", {"job_runner"}},
        {"cli/compare_reads.h", {"ffprobe"}},
        {"cli/comparison_planner.cpp", {"crop_detect", "ffprobe", "metric_cache"}},
        {"cli/inspect.cpp", {"ffprobe"}},
        {"cli/saved.cpp", {"metric_cache", "saved_index"}},
    };
    for (const std::string_view part : {"app", "cli"}) {
        vml::test::visit_sources(part, [&](const std::string& file, std::string_view text) {
            if (part == "app") {
                for (const auto& error : dialog_errors(file, text)) ADD_FAILURE() << file << ":" << error;
            }
            if (file.find('/') != file.rfind('/') || file.ends_with(".mm")) return;
            const auto entry = remaining.extract(file);
            EXPECT_EQ(engine_headers(text), entry.empty() ? Headers{} : entry.mapped()) << file;
        });
    }
    for (const auto& entry : remaining) ADD_FAILURE() << "Remove obsolete allowances for " << entry.first;
}

}  // namespace
