// Shared random suffix helper for unique pipe names (defined in pipe.cpp).
#pragma once

#include <string>

namespace vml::platform {

// Returns 12 random lowercase hex digits to make a pipe name unique.
std::string random_part();

}  // namespace vml::platform
