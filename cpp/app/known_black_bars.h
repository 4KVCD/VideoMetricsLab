// What Video Compare knows of its pairs' black bars, and which pairs they are being detected for.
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

// A pair's key for its black bars: the pair, and its two files (each
// one's path, size and time). A pair keeps its identity when another
// reference is chosen, and the bars found against the old one are not
// the new one's.
struct PairKey {
    std::string identity;
    std::string source_file;
    std::string distorted_file;
    bool test_full_frame = false;  // FrameComparison::test_full_frame: the compared boxes differ
    auto operator<=>(const PairKey&) const = default;
};

class KnownBlackBars {
public:
    // A file's own bars: nothing while it was not looked at, an empty box where it has none.
    using OfFile = std::optional<std::optional<CropBox>>;

    // The boxes compared, the picture both files show; null while not known.
    const DetectedCrops* compared(const PairKey& key) const;
    void set_compared(const PairKey& key, const DetectedCrops& crops) { compared_[key] = crops; }
    // By file, so that another pair with the same file does not detect them again.
    OfFile of_file(const std::string& file) const;
    void set_files(const PairKey& key, const DetectedCrops& files);

    // Detections under way, each with a number: one cancelled no longer counts, so a pair shown again detects anew,
    // and the end of the first must not be taken for the second's.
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
