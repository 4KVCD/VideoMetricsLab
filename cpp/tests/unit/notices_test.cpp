// docs/THIRD_PARTY.md, which the packages carry, held to what the scripts
// build and fetch (scripts/pins.json) and to the libvmaf-fast installed.
#include <gtest/gtest.h>
#include <nlohmann/json.hpp>

#include <filesystem>
#include <optional>
#include <string>

#include "vml/platform/system.h"

namespace vml {
namespace {

const std::filesystem::path repository = std::filesystem::path(VML_SOURCE_DIR).parent_path();

// A library updated without its notice would ship under another version's.
TEST(Notices, NameTheVersionsAndCommitsTheScriptsBuild) {
    const std::optional<std::string> pins = platform::read_file(repository / "scripts" / "pins.json");
    const std::optional<std::string> installed =
        platform::read_file(repository / "resources" / "tools" / "libvmaf" / "libvmaf-fast.json");
    const std::optional<std::string> notices = platform::read_file(repository / "docs" / "THIRD_PARTY.md");
    ASSERT_TRUE(pins && installed && notices);

    const auto expect_named = [&](const std::string& what, const std::string& value) {
        EXPECT_NE(notices->find(value), std::string::npos) << "THIRD_PARTY.md does not name " << what << " " << value;
    };
    constexpr std::size_t short_commit = 7;  // as the notices shorten one
    const nlohmann::json fields = nlohmann::json::parse(*pins);
    for (const auto& [name, value] : fields.items()) {
        // scripts/tools.sh reads one field per line.
        EXPECT_NE(pins->find("\n  \"" + name + "\": \""), std::string::npos) << name;
        if (name == "meson_version") {
            continue;  // builds dav1d, and is not shipped
        }
        if (name.ends_with("_commit")) {
            expect_named(name, value.get<std::string>().substr(0, short_commit));
        } else if (name.ends_with("_version") || name.ends_with("_release")) {
            expect_named(name, value.get<std::string>());
        }
    }
    expect_named("libvmaf-fast.json's commit",
                 nlohmann::json::parse(*installed).at("commit").get<std::string>().substr(0, short_commit));
}

}  // namespace
}  // namespace vml
