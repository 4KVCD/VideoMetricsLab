#include "kept_stills.h"

#include <algorithm>
#include <cstddef>

namespace vml::app {

namespace {

constexpr std::size_t most_images = 12;
constexpr qsizetype most_bytes = 192LL * 1024 * 1024;

}  // namespace

const QImage* KeptStills::find(const StillKey& key) const {
    const auto found = std::ranges::find(images_, key, &std::pair<StillKey, QImage>::first);
    return found == images_.end() ? nullptr : &found->second;
}

const QImage* KeptStills::use(const StillKey& key) {
    const auto found = std::ranges::find(images_, key, &std::pair<StillKey, QImage>::first);
    if (found == images_.end()) {
        return nullptr;
    }
    std::rotate(found, found + 1, images_.end());
    return &images_.back().second;
}

void KeptStills::keep(const StillKey& key, const QImage& image) {
    std::erase_if(images_, [&key](const auto& kept) { return kept.first == key; });
    images_.emplace_back(key, image);
    while (images_.size() > most_images || (images_.size() > 2 && bytes() > most_bytes)) {
        images_.pop_front();
    }
}

const QString* KeptStills::error(const StillKey& key) const {
    const auto found = errors_.find(key);
    return found == errors_.end() ? nullptr : &found->second;
}

qsizetype KeptStills::bytes() const {
    qsizetype total = 0;
    for (const auto& [key, image] : images_) {
        total += image.sizeInBytes();
    }
    return total;
}

}  // namespace vml::app
