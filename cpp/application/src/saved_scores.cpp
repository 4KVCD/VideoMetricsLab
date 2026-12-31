#include "vml/saved_scores.h"

#include "vml/saved_index.h"

namespace vml {

std::optional<int> rebuild_saved_index(const std::filesystem::path& base, const std::function<bool()>& stopped) {
    return saved_index::rebuild(base, stopped);
}

}  // namespace vml
