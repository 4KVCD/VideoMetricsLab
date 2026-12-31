// Application-layer facade for saved-results index operations.
#pragma once

#include <filesystem>
#include <functional>
#include <optional>

namespace vml {

// Rebuilds the saved-results index in `base`, returning the number of records indexed
// or std::nullopt if cancelled via `stopped`.
std::optional<int> rebuild_saved_index(const std::filesystem::path& base,
                                       const std::function<bool()>& stopped = {});

}  // namespace vml
