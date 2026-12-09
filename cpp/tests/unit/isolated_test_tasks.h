// The tests' own isolated tasks (isolated_test.cpp), which the tests' program runs as a child of its own: main()
// hands them to run_if_isolated_task, so that they are not in the app's programs.
#pragma once

#include <span>

#include "vml/isolated.h"

namespace vml::testing {

std::span<const IsolatedTask> isolated_test_tasks();

}  // namespace vml::testing
