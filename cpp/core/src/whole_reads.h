// Alignment read progress aggregation and whole-stretch prefetching (aligner.cpp).
// Private to vml_core.
#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <exception>
#include <functional>
#include <future>
#include <limits>
#include <mutex>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "alignment_parts.h"
#include "vml/alignment_reader.h"
#include "vml/cancel.h"

namespace vml::alignment_parts {

// Aggregates monotonic [0, 1] progress across concurrent/dynamic alignment reads.
class ReadProgress {
public:
    explicit ReadProgress(std::function<void(double)> tell, int planned) : tell_(std::move(tell)), planned_(planned) {}
    void plan_more(int reads) {
        const std::lock_guard lock(mutex_);
        planned_ += reads;
    }
    // Allocates a progress slot for a newly started read.
    int begin() {
        const std::lock_guard lock(mutex_);
        reading_.push_back(0.0);
        leader_.push_back(-1);
        return static_cast<int>(reading_.size()) - 1;
    }
    void at(int slot, double share) {
        const std::lock_guard lock(mutex_);
        reading_[static_cast<std::size_t>(slot)] = std::clamp(share, 0.0, 1.0);
        leader_[static_cast<std::size_t>(slot)] = -1;  // Reporting own progress; detach from any leader.
        for (std::size_t i = 0; i < leader_.size(); ++i) {
            if (leader_[i] == slot) {
                reading_[i] = reading_[static_cast<std::size_t>(slot)];
            }
        }
        send();
    }
    // Mirrors `leader`'s progress onto `slot` while `slot` waits on a shared whole-stretch read.
    void follow(int slot, int leader) {
        const std::lock_guard lock(mutex_);
        leader_[static_cast<std::size_t>(slot)] = leader;
        reading_[static_cast<std::size_t>(slot)] = reading_[static_cast<std::size_t>(leader)];
        send();
    }
    void done() {
        const std::lock_guard lock(mutex_);
        if (sent_ < 1.0 && tell_) {
            sent_ = 1.0;
            tell_(1.0);
        }
    }

private:
    void send() {
        if (!tell_) {
            return;
        }
        double sum = 0;
        for (const double share : reading_) {
            sum += share;
        }
        const double now = std::min(0.99, sum / std::max(1, std::max(planned_, static_cast<int>(reading_.size()))));
        if (now > sent_ + 0.005) {
            sent_ = now;
            tell_(now);
        }
    }
    std::function<void(double)> tell_;
    std::mutex mutex_;
    int planned_ = 0;
    std::vector<double> reading_;
    std::vector<int> leader_;  // Per-slot leader index being mirrored, or -1
    double sent_ = 0.0;
};

inline std::size_t side_index(AlignSide side) { return side == AlignSide::reference ? 0 : 1; }

// Prefetches short alignment stretches once per side in parallel so individual search
// windows can slice from memory instead of repeatedly re-decoding overlapping spans.
// Windows outside the prefetched stretch (or stretches longer than `limit`) read normally.
class WholeReads {
public:
    // Launches async reads for any side in `stretches` with max_frames <= `limit`.
    WholeReads(const FingerprintSpansReader& read_frames, const CancelToken& cancel, ReadProgress& reads, int width,
               int height, const std::array<FrameSpan, 2>& stretches, long long limit)
        : read_frames_(read_frames), cancel_(cancel.child()), reads_(reads), width_(width), height_(height) {
        for (const AlignSide side : {AlignSide::reference, AlignSide::test}) {
            const std::size_t i = side_index(side);
            if (stretches[i].max_frames <= limit) {
                reads_.plan_more(1);
                slots_[i] = reads_.begin();
                whole_[i] =
                    std::async(std::launch::async, &WholeReads::read_whole, this, side, stretches[i], slots_[i])
                        .share();
            }
        }
    }
    // Cancel in-flight reads before ~shared_future() waits for them so failures don't stall.
    ~WholeReads() { cancel(); }
    WholeReads(const WholeReads&) = delete;
    WholeReads& operator=(const WholeReads&) = delete;

    void cancel() { cancel_.cancel(); }

    // Progress slot of `side`'s whole read for follower windows, or -1 if not prefetched.
    int slot(AlignSide side) const { return slots_[side_index(side)]; }

    // Slices `spans` from `side`'s prefetched fingerprints if all spans are covered, else nullopt.
    std::optional<std::vector<Fingerprints>> cut(AlignSide side, const std::vector<FrameSpan>& spans,
                                                 const std::function<bool(const Fingerprints&)>& enough) const {
        // Copy shared_future by value so multiple threads can safely wait on it concurrently.
        const std::shared_future<std::optional<Fingerprints>> read = whole_[side_index(side)];
        if (!read.valid() || !read.get()) {
            return std::nullopt;
        }
        std::vector<Fingerprints> got;
        for (const FrameSpan& span : spans) {
            const long long end = span.max_frames >= std::numeric_limits<long long>::max() - span.first
                                      ? std::numeric_limits<long long>::max()
                                      : span.first + span.max_frames;
            std::optional<Fingerprints> part =
                cut_frames(*read.get(), span.first, end, spans.size() == 1 ? enough : nullptr);
            if (!part) {
                return std::nullopt;
            }
            got.push_back(std::move(*part));
        }
        return got;
    }

private:
    std::optional<Fingerprints> read_whole(AlignSide side, const FrameSpan& stretch, int progress_slot) {
        try {
            // Request one extra frame so exact-length videos are recognized as reaching EOF.
            std::vector<Fingerprints> got = read_frames_(
                side, {{stretch.first, stretch.max_frames + 1}}, width_, height_, nullptr,
                [this, progress_slot](double share) { reads_.at(progress_slot, share); }, cancel_);
            reads_.at(progress_slot, 1.0);
            return std::move(got.front());
        } catch (const std::exception& error) {
            reads_.at(progress_slot, 1.0);
            if (!cancel_.cancelled()) {
                logger.info(std::string("Alignment: the ") + (side == AlignSide::reference ? "reference" : "test") +
                            " video could not be read in one go (" + error.what() +
                            "); its windows are read one by one");
            }
            return std::nullopt;  // Fallback window reads will surface the real error or cancellation.
        }
    }

    const FingerprintSpansReader& read_frames_;
    // Declared before `whole_` so it outlives the async tasks waited on by ~shared_future().
    CancelToken cancel_;
    ReadProgress& reads_;
    const int width_;
    const int height_;
    std::array<int, 2> slots_{-1, -1};  // [0] reference, [1] test
    std::array<std::shared_future<std::optional<Fingerprints>>, 2> whole_;
};

}  // namespace vml::alignment_parts
