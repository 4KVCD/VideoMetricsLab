#include "known_black_bars.h"

#include <utility>

namespace vml::app {

const DetectedCrops* KnownBlackBars::compared(const PairKey& key) const {
    const auto found = compared_.find(key);
    return found == compared_.end() ? nullptr : &found->second;
}

KnownBlackBars::OfFile KnownBlackBars::of_file(const std::string& file) const {
    const auto found = files_.find(file);
    return found == files_.end() ? OfFile() : OfFile(found->second);
}

void KnownBlackBars::set_files(const PairKey& key, const DetectedCrops& files) {
    files_[key.source_file] = files.source;
    files_[key.distorted_file] = files.distorted;
}

void KnownBlackBars::started(const PairKey& key, std::uint64_t number, CancelToken cancel) {
    detections_.insert_or_assign(key, Detection{std::move(cancel), number});
}

void KnownBlackBars::ended(const PairKey& key, std::uint64_t number) {
    const auto found = detections_.find(key);
    if (found != detections_.end() && found->second.number == number) {
        detections_.erase(found);
    }
}

void KnownBlackBars::cancel_detections(const std::optional<PairKey>& keep) {
    // Remove cancelled entries so revisiting the pair restarts detection instead of sticking on "detecting".
    std::erase_if(detections_, [&keep](auto& item) {
        if (keep && item.first == *keep) {
            return false;
        }
        item.second.cancel.cancel();
        return true;
    });
}

}  // namespace vml::app
