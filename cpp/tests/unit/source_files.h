// The app's own sources, for the tests that hold them to a rule.
#pragma once

#include <filesystem>
#include <fstream>
#include <map>
#include <string>
#include <string_view>
#include <vector>

namespace vml::test {

struct SourceFile {
    std::string name;  // from cpp/: "app/main.cpp"
    std::string text;
};

// The C++ and Objective-C++ files of cpp/`part`, its folders' too: read once in a run of the tests.
inline const std::vector<SourceFile>& source_files(std::string_view part) {
    static std::map<std::string, std::vector<SourceFile>> read;
    const auto [entry, first] = read.try_emplace(std::string(part));
    if (first) {
        const std::filesystem::path root(VML_SOURCE_DIR);
        for (const auto& file : std::filesystem::recursive_directory_iterator(root / part)) {
            const std::filesystem::path kind = file.path().extension();
            if (file.is_regular_file() && (kind == ".cpp" || kind == ".h" || kind == ".mm")) {
                std::string text(file.file_size(), '\0');
                std::ifstream(file.path(), std::ios::binary).read(text.data(), static_cast<std::streamsize>(text.size()));
                entry->second.push_back({file.path().lexically_relative(root).generic_string(), std::move(text)});
            }
        }
    }
    return entry->second;
}

}  // namespace vml::test
