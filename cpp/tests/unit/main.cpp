// The engine's and the command line's tests, in a home folder of their own
// (private_home.h).
#include <gtest/gtest.h>

#include <optional>
#include <string>
#include <vector>

#include "isolated_test_tasks.h"
#include "private_home.h"
#include "vml/isolated.h"
#include "vml/platform/console.h"
#include "vml/process_start.h"

int main(int argc, char** argv) {
    vml::prepare_process_environment();  // first: before any thread (process_start.h)
    // This program again, as the child of an isolated test (isolated_test.cpp): its task, not the tests.
    const std::vector<std::string> words = vml::platform::utf8_arguments(argc, argv);
    if (const std::optional<int> code = vml::run_if_isolated_task(words, vml::testing::isolated_test_tasks())) {
        return *code;
    }
    // The tests' work is done in this process unless a test chooses a program for it (isolated_test.cpp).
    vml::set_isolation_program(std::nullopt);
    const vml::testing::PrivateHome home;
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
