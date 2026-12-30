// Inspect the small archives produced by the export tests.
#pragma once

#include <map>
#include <string>
#include <string_view>

namespace vml::test {

struct ZipEntry {
    std::string bytes;
    bool deflated;
};

// Fails the test on an unreadable entry or a repeated filename.
std::map<std::string, ZipEntry> read_zip(std::string_view bytes);

}  // namespace vml::test
