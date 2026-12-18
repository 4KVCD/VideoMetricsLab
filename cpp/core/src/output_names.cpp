#include "vml/output_names.h"

#include <algorithm>
#include <cctype>
#include <cstddef>
#include <filesystem>
#include <functional>
#include <set>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

#include "vml/platform/paths.h"
#include "vml/python_text.h"

namespace vml {

std::string safe_filename_stem(const std::string& label) {
    std::string stem;
    for (std::size_t i = 0; i < label.size(); ++i) {
        const auto c = static_cast<unsigned char>(label[i]);
        if (c >= 0x80) {
            // Preserve multi-byte UTF-8 characters verbatim.
            stem += label[i];
        } else if (std::isalnum(c) != 0 || c == '-' || c == '_' || c == '.') {
            stem += static_cast<char>(c);
        } else {
            stem += '_';
        }
    }
    return stem;
}

std::string difference_label(const std::string& first, const std::string& second) {
    constexpr std::size_t longest = 60;  // Max characters per side.
    return first_characters(first, longest) + "_minus_" + first_characters(second, longest);
}

std::string output_stem(const std::string& label) {
    std::string stem = safe_filename_stem(label);
    return stem.empty() ? "run" : stem;
}

namespace {

// True if `name` is a Windows reserved device name (case-insensitive, ignoring extension, e.g. "nul.txt").
bool device_name(std::string_view name) {
    const std::string base = ascii_lower(name.substr(0, name.find('.')));
    if (base == "con" || base == "prn" || base == "aux" || base == "nul") {
        return true;
    }
    return base.size() == 4 && (base.starts_with("com") || base.starts_with("lpt")) && base[3] >= '1' && base[3] <= '9';
}

}  // namespace

std::string file_name_of(const std::string& name) {
    std::string safe;
    for (const char c : name) {
        // Preserve non-ASCII UTF-8 bytes (>= 0x80).
        const bool refused =
            static_cast<unsigned char>(c) < 0x20 || std::string_view("<>:\"/\\|?*").find(c) != std::string_view::npos;
        safe += refused ? '_' : c;
    }
    safe.erase(0, safe.find_first_not_of(' '));
    while (!safe.empty() && (safe.back() == ' ' || safe.back() == '.')) {
        safe.pop_back();
    }
    if (device_name(safe)) {
        safe.insert(safe.find('.') == std::string::npos ? safe.size() : safe.find('.'), "_");
    }
    return safe;
}

std::filesystem::path unique_output_path(const std::filesystem::path& folder, const std::string& label,
                                         const std::string& suffix, std::set<std::filesystem::path>& reserved) {
    return unique_output_paths(folder, label, {suffix}, reserved).front();
}

namespace {

// Finds the first suffix ("", "_2", "_3", ...) whose generated paths do not exist on disk or in `reserved`,
// then adds those paths to `reserved`.
std::vector<std::filesystem::path> first_free(
    const std::function<std::vector<std::filesystem::path>(const std::string&)>& paths_for,
    std::set<std::filesystem::path>& reserved) {
    // Normalize filenames for OS case-sensitivity so "Clip" and "clip" collide on Windows.
    const auto as_compared = [](const std::filesystem::path& path) {
        return path.parent_path() /
               platform::path_from_text(platform::name_as_compared(platform::path_text(path.filename())));
    };
    const auto taken = [&reserved, &as_compared](const std::vector<std::filesystem::path>& paths) {
        std::error_code error;
        return std::any_of(paths.begin(), paths.end(), [&](const std::filesystem::path& path) {
            return reserved.contains(as_compared(path)) || std::filesystem::exists(path, error);
        });
    };
    std::vector<std::filesystem::path> candidates = paths_for("");
    for (int counter = 2; taken(candidates); ++counter) {
        candidates = paths_for("_" + std::to_string(counter));
    }
    for (const std::filesystem::path& path : candidates) {
        reserved.insert(as_compared(path));
    }
    return candidates;
}

}  // namespace

std::vector<std::filesystem::path> unique_output_paths(const std::filesystem::path& folder, const std::string& label,
                                                       const std::vector<std::string>& suffixes,
                                                       std::set<std::filesystem::path>& reserved) {
    const std::string stem = output_stem(label);
    return first_free(
        [&](const std::string& number) {
            std::vector<std::filesystem::path> paths;
            for (const std::string& suffix : suffixes) {
                paths.push_back(folder / platform::path_from_text(stem + number + suffix));
            }
            return paths;
        },
        reserved);
}

std::vector<std::filesystem::path> unique_output_names(const std::filesystem::path& folder,
                                                       const std::vector<std::string>& names,
                                                       std::set<std::filesystem::path>& reserved) {
    return first_free(
        [&](const std::string& number) {
            std::vector<std::filesystem::path> paths;
            for (const std::string& name : names) {
                // Append the disambiguator to the filename stem (preserving any relative subdirectory prefix).
                const std::filesystem::path file = platform::path_from_text(name);
                std::filesystem::path path = folder / file;
                path.replace_filename(file.stem().native() + platform::path_from_text(number).native() +
                                      file.extension().native());
                paths.push_back(std::move(path));
            }
            return paths;
        },
        reserved);
}

}  // namespace vml
