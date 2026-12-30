// Tracks cached black-bar crop boxes and in-flight black-bar detections for Video Compare pairs.
#pragma once

#include <compare>  // IWYU pragma: keep (the defaulted operator<=> below names nothing from it)
#include <cstdint>
#include <map>
#include <optional>
#include <string>

#include "vml/cancel.h"
#include "vml/video.h"

namespace vml::app {

// Detected black-bar crop boxes for a pair (std::nullopt = no crop).
struct DetectedCrops {
    std::optional<CropBox> source;
    std::optional<CropBox> distorted;
};

// Cache key for a pair's black bars: pair identity plus both file stamps (path, size, mtime).
// Including file stamps ensures changing the reference invalidates bars detected against the old one.
struct PairKey {
    std::string identity;
    std::string source_file;
    std::string distorted_file;
    bool test_full_frame = false;  // FrameComparison::test_full_frame: compared boxes differ
    auto operator<=>(const PairKey&) const = default;
};

class KnownBlackBars {
public:
    // Cached per-file bars: outer nullopt = not yet inspected, inner nullopt = no bars found.
    using OfFile = std::optional<std::optional<CropBox>>;

    // Returns the compared crop boxes for `key`, or nullptr if not yet known.
    const DetectedCrops* compared(const PairKey& key) const;
    void set_compared(const PairKey& key, const DetectedCrops& crops) { compared_[key] = crops; }
    // Cached per-file bars so other pairs sharing the same file skip re-detection.
    OfFile of_file(const std::string& file) const;
    void set_files(const PairKey& key, const DetectedCrops& files);

    // Tracks active detections by sequence number so cancelling and restarting a pair
    // ignores stale completions from the earlier attempt.
    std::uint64_t new_detection() { return next_detection_++; }
    void started(const PairKey& key, std::uint64_t number, CancelToken cancel);
    void ended(const PairKey& key, std::uint64_t number);
    bool detecting(const PairKey& key) const { return detections_.contains(key); }
    // Cancels and forgets all active detections except `keep` (if set).
    void cancel_detections(const std::optional<PairKey>& keep = std::nullopt);

private:
    struct Detection {
        CancelToken cancel;
        std::uint64_t number = 0;
    };
    std::map<PairKey, DetectedCrops> compared_;
    std::map<std::string, std::optional<CropBox>> files_;
    std::map<PairKey, Detection> detections_;
    std::uint64_t next_detection_ = 0;
};

}  // namespace vml::app
