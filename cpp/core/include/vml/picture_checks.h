// Packet-to-picture integrity checks for in-app decoders (leading RASL/RADL
// handling, duplicate parameter-set stripping, and timestamp/count verification).
#pragma once

#include <cstddef>
#include <cstdint>
#include <mutex>
#include <optional>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace vml {

// Locates stale extradata (`size` bytes, Adler-32 `adler`) prepended by
// FFmpeg's hevc_mp4toannexb/vvc_mp4toannexb before random-access slices
// (issue #23), returning [start, end) or std::nullopt if absent.
std::optional<std::pair<std::size_t, std::size_t>> find_inserted_configuration(const std::vector<std::uint8_t>& packet,
                                                                               std::string_view codec,
                                                                               std::size_t size, std::uint32_t adler);

// Filters open-GOP leading RASL pictures at stream start to match FFmpeg's
// NoRaslOutputFlag / NoOutputBeforeRecoveryFlag behavior: skips HEVC RASL
// packets (refusing if they carry parameter sets), hides VVC RASL packets so
// VVdeC reads their APS without outputting pictures, and refuses VVC GDR starts.
class LeadingPictures {
public:
    enum class Verdict { feed, skip, hide, refuse };

    explicit LeadingPictures(std::string_view codec)
        : vvc_(codec == "vvc"), open_(codec == "hevc" || codec == "vvc") {}

    // Classifies the next Annex B packet in decode order.
    Verdict take(std::span<const std::uint8_t> packet);

    // Count of packets skipped or hidden so far.
    int skipped() const { return skipped_; }

private:
    bool vvc_;
    bool open_;  // true while inspecting the first picture and its leading RASL/RADL pictures
    bool first_ = true;
    int skipped_ = 0;
};

// Returns true if an FFmpeg stream-copy stderr line warns that timestamps were
// rewritten during muxing (excluding missing-timestamp notes handled elsewhere).
bool warns_of_changed_timestamps(std::string_view line);

// Verifies 1-to-1 ordered matching between fed packets and decoded pictures so
// dropped, duplicated, or reordered decoder output fails immediately.
class PictureChecks {
public:
    explicit PictureChecks(std::string decoder) : decoder_(std::move(decoder)) {}

    // Records a fed packet (called from feeder thread). `discard` marks edit-list
    // clipped frames dropped after decode; `optional` marks recovery-point
    // leading frames that decoders may omit without error.
    void fed(long long pts, bool discard, bool optional = false);

    // Verifies the next output picture's `pts` (returns true if it should be
    // discarded). Throws GpuDecodeFailedError (tagging timestamps_repeat on duplicates).
    bool take(long long pts);

    // Smallest unconsumed fed timestamp, or std::nullopt (used for DecodePlan::untimed).
    std::optional<long long> earliest_waiting();

    // Verifies at EOF that every required fed packet produced a picture; throws
    // GpuDecodeFailedError otherwise.
    void check_end();

private:
    std::string decoder_;
    std::mutex mutex_;  // guards state shared between feeder thread (fed) and consumer (take)
    std::multiset<long long> waiting_;   // pending fed packet timestamps (ascending)
    std::set<long long> repeated_;       // duplicate timestamps seen while waiting (damaged cut)
    long long fed_count_ = 0;
    std::set<long long> discard_;
    std::multiset<long long> optional_;  // pending optional packets that need not produce output
    long long dropped_count_ = 0;        // optional packets skipped without output
    long long shown_count_ = 0;
    std::optional<long long> last_shown_;
};

}  // namespace vml
