// Host-memory frame delivery from in-app decoders to scorers reading host
// planes (PairScorer::add_planes), used when GPU handover is not active.
#pragma once

#include <cstdint>
#include <span>
#include <vector>

#include "vml/gpu_frames.h"
#include "vml/pair_scorer.h"
#include "vml/threads.h"

namespace vml {

// Host-plane accessor for one GpuFrameStream: either lends software-decoder
// planes directly or downloads GPU frames into a page-locked/imported host
// buffer for fast DMA. Must be destroyed before its `stream`.
class HostFrames {
public:
    HostFrames(GpuFrameStream& stream, const DecodePlan& plan);
    ~HostFrames();
    HostFrames(const HostFrames&) = delete;
    HostFrames& operator=(const HostFrames&) = delete;

    // True if frames are downloaded into a buffer rather than lent in place.
    bool downloads() const { return !target_.empty(); }

    // Returns FramePlanes for `slot` (downloading if needed); valid until the
    // slot is released or the next take().
    FramePlanes take(int slot);

private:
    GpuFrameStream& stream_;
    PackedFrame packed_;
    bool luma_only_ = false;
    std::vector<std::uint8_t> buffer_;
    std::span<std::uint8_t> target_;  // download destination (buffer_ or stream's importable buffer)
    bool pinned_ = false;
};

// Paired host-frame downloader and scorer dispatcher: downloads both videos'
// frames at once (what two streams share, as AMD's Vulkan device, is locked),
// then feeds `gpu` and `beside` concurrently on a side thread.
class HostPairs {
public:
    HostPairs(GpuFrameStream& reference, const DecodePlan& reference_plan, GpuFrameStream& test,
              const DecodePlan& test_plan);

    // Fetches both slots and submits them to `gpu` and optional `beside`.
    // When `test_read` is false (unscored frame), skips fetching the test slot.
    void score(int reference_slot, int test_slot, PairScorer& gpu, PairScorer* beside, bool test_read = true);

private:
    HostFrames reference_;
    HostFrames test_;
    SideThread side_;  // declared last so it joins before frames are destroyed
};

}  // namespace vml
