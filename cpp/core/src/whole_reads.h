// An alignment's reads (aligner.cpp): the progress of them all, and the short
// stretches read once, whose windows are cut from that read. Private to vml_core.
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

// The progress of the reads of an alignment: each read one share of the
// work planned so far, its own progress within it; never going back as more
// work is planned.
class ReadProgress {
public:
    explicit ReadProgress(std::function<void(double)> tell, int planned) : tell_(std::move(tell)), planned_(planned) {}
    void plan_more(int reads) {
        const std::lock_guard lock(mutex_);
        planned_ += reads;
    }
    // A read starting: its slot, whose progress it then tells.
    int begin() {
        const std::lock_guard lock(mutex_);
        reading_.push_back(0.0);
        leader_.push_back(-1);
        return static_cast<int>(reading_.size()) - 1;
    }
    void at(int slot, double share) {
        const std::lock_guard lock(mutex_);
        reading_[static_cast<std::size_t>(slot)] = std::clamp(share, 0.0, 1.0);
        leader_[static_cast<std::size_t>(slot)] = -1;  // telling its own progress: no longer another's
        for (std::size_t i = 0; i < leader_.size(); ++i) {
            if (leader_[i] == slot) {
                reading_[i] = reading_[static_cast<std::size_t>(slot)];
            }
        }
        send();
    }
    // A read waiting on another's frames (a window cut from a whole read): its progress is the other's.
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
    std::vector<int> leader_;  // per slot: the slot whose progress it follows, or -1
    double sent_ = 0.0;
};

inline std::size_t side_index(AlignSide side) { return side == AlignSide::reference ? 0 : 1; }

// The stretch of each video that the windows reach is read once where it is short, the two side by side, and the
// windows' fingerprints are cut from it: their own reads decode much of it again and again (a 60 s 4K reference
// was decoded from its start twice on the Mac, 2026-12-07; the minute and a half of a film around a clip of it,
// half of it twice). The frames the two have in common, and `reach` more on either side: all of a short video,
// the part of a film that a clip of it is looked for in. A window beyond is read as before; so is a longer
// stretch. The frames are the same either way.
class WholeReads {
public:
    // Starts the read of each of `stretches` (the reference's, the test's) of at most `limit` frames, each a slot
    // of `reads`.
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
    // Ended before the futures wait for them as they go: an alignment that fails does not wait them out.
    ~WholeReads() { cancel(); }
    WholeReads(const WholeReads&) = delete;
    WholeReads& operator=(const WholeReads&) = delete;

    void cancel() { cancel_.cancel(); }

    // The progress slot of `side`'s whole read, which the windows waiting on it follow; -1 where it is not read
    // whole.
    int slot(AlignSide side) const { return slots_[side_index(side)]; }

    // `spans` of `side` at the fingerprints' size cut from its whole read, where it holds them all.
    std::optional<std::vector<Fingerprints>> cut(AlignSide side, const std::vector<FrameSpan>& spans,
                                                 const std::function<bool(const Fingerprints&)>& enough) const {
        // A copy of its own: a shared_future is safe to wait on from several threads through their own copies.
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
            // A frame more than the length: a video of just that length is then seen to end there, and a
            // window going on past its end is cut from the read as well.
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
            return std::nullopt;  // its windows' own reads say why, or that it was cancelled
        }
    }

    const FingerprintSpansReader& read_frames_;
    // Declared before the futures: their reads use it, and as the futures end they wait for those reads.
    CancelToken cancel_;
    ReadProgress& reads_;
    const int width_;
    const int height_;
    std::array<int, 2> slots_{-1, -1};  // the reference's, the test's
    std::array<std::shared_future<std::optional<Fingerprints>>, 2> whole_;
};

}  // namespace vml::alignment_parts
