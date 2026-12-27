// Visit each source while its bytes are in memory. The engine and Qt tests
// run in separate processes, so neither needs a cache.
#pragma once

#include <gtest/gtest.h>

#include <filesystem>
#include <fstream>
#include <string>
#include <string_view>

namespace vml::test {

void visit_sources(std::string_view part, const auto& visit) {
    const std::filesystem::path root(VML_SOURCE_DIR);
    int count = 0;
    for (const auto& entry : std::filesystem::recursive_directory_iterator(root / part)) {
        const auto extension = entry.path().extension();
        if ((extension == ".cpp" || extension == ".h" || extension == ".mm") && entry.is_regular_file()) {
            const auto name = entry.path().lexically_relative(root).generic_string();
            std::string text(static_cast<std::size_t>(entry.file_size()), '\0');
            std::ifstream file(entry.path(), std::ios::binary);
            ASSERT_TRUE(file.read(text.data(), static_cast<std::streamsize>(text.size()))) << name;
            visit(name, text);
            ++count;
        }
    }
    EXPECT_GT(count, part == "app" ? 50 : 10) << part;
}

}  // namespace vml::test
