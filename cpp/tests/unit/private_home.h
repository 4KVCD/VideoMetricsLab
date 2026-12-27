// The test programs run in a home folder of their own, so what their tests
// save or remove in the profile (settings.json, gpu_checks.json, the log,
// saved results) never touches the user's real one: a window test once
// overwrote the user's settings.json, and the perceptual routing tests'
// stand-in GPU failures deleted their gpu_checks.json.
#pragma once

#include "test_scopes.h"
#include "vml/platform/system.h"

namespace vml::testing {

// A new folder in TEMP, made the home (USERPROFILE, HOME) from its making to
// its end, for this program and the programs it starts; removed at its end.
// Made at the start of main, before anything reads the home.
class PrivateHome {
public:
    PrivateHome() {
        const auto path = platform::path_text(folder_.path());
        platform::set_environment_variable("USERPROFILE", path);
        platform::set_environment_variable("HOME", path);
        platform::set_environment_variable("VML_HOME", "");
    }

private:
    test::Folder folder_;
};

}  // namespace vml::testing
