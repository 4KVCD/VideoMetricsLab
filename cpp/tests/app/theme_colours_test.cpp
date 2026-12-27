// Every colour the window asks theme::color for by name is one the theme
// has, light and dark: a name it lacks throws (std::map::at) from inside an
// event handler, which closes the app. ("danger" and "text_muted", which only
// VML Modern's style sheet has, did that to the Videos footer's note.)
#include <gtest/gtest.h>

#include <set>
#include <string>
#include <string_view>

#include "source_files.h"
#include "theme.h"

namespace vml::app {
namespace {

TEST(ThemeColours, EveryNameTheWindowAsksForIsOneTheThemeHas) {
    constexpr std::string_view asked = "theme::color(\"";
    std::set<std::string> names;
    test::visit_sources("app", [&](const std::string&, const std::string& code) {
        for (std::size_t at = code.find(asked); at != std::string::npos; at = code.find(asked, at)) {
            at += asked.size();
            names.insert(code.substr(at, code.find('"', at) - at));
        }
    });
    EXPECT_GT(names.size(), 3u);
    for (const std::string& name : names) {
        for (const bool dark : {false, true}) {
            // With `dark` given, only the theme's own table answers: no look's
            // colours stand in for a name it lacks.
            EXPECT_NO_THROW(theme::color(name.c_str(), dark)) << name << (dark ? " (dark)" : " (light)");
        }
    }
}

}  // namespace
}  // namespace vml::app
