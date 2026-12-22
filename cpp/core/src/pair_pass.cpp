// Paired in-app decoding pass (pair_pass.h): builds decode plans, opens both
// decoders, skips pre-range frames, and feeds matched frame pairs to a scorer.

#include "vml/pair_pass.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstring>
#include <future>

#include "vml/app_log.h"
#include "vml/gpu_decoders.h"
#include "vml/number_format.h"
#include "vml/run_status.h"

namespace vml {

namespace {

// Shares the "vml.gpu_frames" logger name with gpu_frames.cpp.
const app_log::Logger logger("vml.gpu_frames");

}  // namespace

void require_same_range(const VideoInfo& source, const VideoInfo& distorted) {
    if (source.full_range() != distorted.full_range()) {
        throw GpuDecodeUnavailableError("one video is full range and the other limited, which FFmpeg converts");
    }
}

std::vector<DecodePlan> plan_pair(const VideoInfo& source, const VideoInfo& distorted,
                                  const std::optional<CropBox>& source_crop,
                                  const std::optional<CropBox>& distorted_crop, std::pair<int, int> size,
                                  int bit_depth, bool luma_only, const std::string& scale_algorithm,
                                  const std::pair<std::string, std::string>& decoders) {
    const bool twelve = bit_depth == 12;
    if (twelve && (!luma_only || decoders.first != apple_decoder || decoders.second != apple_decoder)) {
        throw GpuDecodeUnavailableError("FFmpeg converts this 12-bit pair");
    }
    std::vector<DecodePlan> plans;
    for (const bool test_video : {true, false}) {
        const VideoInfo& info = test_video ? distorted : source;
        DecodePlan plan =
            plan_decode(info, test_video ? distorted_crop : source_crop, twelve ? 4 : 6, luma_only, size, scale_algorithm);
        if (!twelve || plan.bit_depth == 8) {
            widen_to(plan, info, bit_depth);
        }
        const auto [supported, refusal] = decoder_supports(0, plan, test_video ? decoders.second : decoders.first);
        if (!supported) {
            throw GpuDecodeUnavailableError(refusal);
        }
        plans.push_back(plan);
    }
    return plans;
}

void widen_to(DecodePlan& plan, const VideoInfo& info, int bit_depth) {
    if (plan.bit_depth < bit_depth) {
        // FFmpeg repeats top bits for full-range 4:2:0 plane copies, while swscale
        // (used to convert other chroma layouts to 4:2:0) left-shifts every sample.
        plan.widen = info.full_range() && plan.chroma == ChromaLayout::yuv420 ? widen_repeat : widen_shift;
    }
    if (plan.bit_depth > bit_depth) {
        throw GpuDecodeUnavailableError("the videos are compared at " + std::to_string(bit_depth) +
                                        " bits and one is " + std::to_string(plan.bit_depth) + "-bit");
    }
}

namespace {

// Internal signal thrown in test.skip() when the reference stream stops or fails first.
struct ReferenceStopped {};

// Concurrently skips `test_count` frames on `test` and `reference_count` frames on
// `reference` (which differ when leads are set), reporting progress of the slower stream
// via `on_skipped`. Returns false if either video ends before its skip count; cancels
// the peer stream if either fails or is cancelled.
bool skip_both(GpuFrameStream& test, GpuFrameStream& reference, long long test_count, long long reference_count,
               const CancelToken& cancel, const std::function<void(long long)>& on_skipped) {
    // Report progress on the scale of the longer skip, shifting the shorter one to match.
    const long long count = std::max(test_count, reference_count);
    const auto scaled = [count](long long done, long long of) {
        return of >= count || of <= 0 ? done : done + (count - of);
    };
    std::atomic<long long> reference_skipped = 0;
    std::atomic<bool> reference_stopped = false;  // set if reference ends or fails early
    CancelToken reference_cancel;                 // cancelled if test stops or run is cancelled
    auto reference_skip = std::async(std::launch::async, [&] {
        try {
            const bool has = reference.skip(reference_count, reference_cancel,
                                            [&](long long done) { reference_skipped = scaled(done, reference_count); });
            reference_stopped = !has;
            return has;
        } catch (...) {
            reference_stopped = true;
            throw;
        }
    });
    bool test_has = false;
    try {
        test_has = test.skip(test_count, cancel, [&](long long done) {
            if (reference_stopped) {
                throw ReferenceStopped{};
            }
            if (on_skipped) {
                on_skipped(std::min(scaled(done, test_count), reference_skipped.load()));
            }
        });
    } catch (const ReferenceStopped&) {
        return reference_skip.get();  // returns false or rethrows reference's exception
    } catch (...) {
        reference_cancel.cancel();
        try {
            static_cast<void>(reference_skip.get());  // join before rethrowing test's error
        } catch (...) {
            // Prioritize the test video's error over the cancelled reference's.
        }
        throw;
    }
    if (!test_has) {
        reference_cancel.cancel();  // test ended early, so no pairs can be scored
    }
    while (reference_skip.wait_for(std::chrono::milliseconds(100)) != std::future_status::ready) {
        if (cancel.cancelled()) {
            reference_cancel.cancel();  // propagate cancellation while reference is still skipping
        } else if (test_has && on_skipped) {
            on_skipped(reference_skipped.load());  // report reference catching up
        }
    }
    try {
        return reference_skip.get() && test_has;
    } catch (const Cancelled&) {
        if (!test_has) {
            return false;
        }
        throw;
    }
}

// Computes steady-state FPS starting from the first delivered frame, excluding
// decoder startup latency (e.g. tens of seconds of GPU VVC shader compilation)
// that would otherwise skew early ETA estimates. Returns 0 until a second frame arrives.
class FrameRate {
public:
    using Clock = std::chrono::steady_clock;

    // Records the timestamp and frame count of the first frame; subsequent calls are no-ops.
    void first(Clock::time_point now, long long frames) {
        if (!first_) {
            first_ = {now, frames};
        }
    }

    double fps(Clock::time_point now, long long frames) const {
        if (!first_ || frames <= first_->second) {
            return 0.0;
        }
        const double seconds = std::chrono::duration<double>(now - first_->first).count();
        return seconds > 0 ? static_cast<double>(frames - first_->second) / seconds : 0.0;
    }

private:
    std::optional<std::pair<Clock::time_point, long long>> first_;
};

// Formats a duration as "1.2 s" for startup timing logs.
std::string seconds_text(std::chrono::steady_clock::duration span) {
    return format_fixed(std::chrono::duration<double>(span).count(), 1) + " s";
}

}  // namespace

void score_frame_pairs(GpuFrameStream& test, GpuFrameStream& reference, const FrameRange& range,
                       long long total_frames, const std::function<void(int, int)>& score,
                       const std::function<void(long long, long long, double)>& on_progress,
                       const CancelToken& cancel, const SlotReleases& releases) {
    SlotReleases release = releases;
    if (!release.test) {
        release.test = [&test](int slot) { test.release(slot); };
    }
    if (!release.reference) {
        release.reference = [&reference](int slot) { reference.release(slot); };
    }
    // Include decoded-and-skipped pre-range frames in progress totals (excluding
    // frames bypassed by seeking), accounting for each stream's lead offset.
    const long long test_skip = test_frames(range).decode_start;
    const long long reference_skip = source_frames(range).decode_start;
    const long long skipped = std::max(test_skip - test.seeked_over(), reference_skip - reference.seeked_over());
    const long long whole = total_frames + skipped;
    // Log startup milestones (first decoded frames, first scored pair, first progress tick)
    // to diagnose slow pass startups.
    auto started = std::chrono::steady_clock::now();
    FrameRate skip_rate;
    if ((test_skip > 0 || reference_skip > 0) &&
        !skip_both(test, reference, test_skip, reference_skip, cancel, [&](long long done) {
            if (on_progress) {
                const auto now = std::chrono::steady_clock::now();
                if (done > 0) {  // skip_both also invokes callback with 0 while waiting for first frame
                    skip_rate.first(now, done);
                }
                on_progress(done, whole, skip_rate.fps(now, done));
            }
        })) {
        return;  // at least one video ended before reaching the start of the range
    }
    if (range.decode_start > 0) {
        const auto now = std::chrono::steady_clock::now();
        logger.info("Passed over the frames before the range in " + seconds_text(now - started));
        started = now;
    }
    const std::optional<long long> limit =
        range.decode_end ? std::optional(*range.decode_end - range.decode_start) : std::nullopt;
    auto reported = std::chrono::steady_clock::now();
    FrameRate rate;
    std::chrono::steady_clock::time_point first_pair;  // timestamp of first decoded pair
    bool start_logged = false;  // whether the first post-pair progress milestone has been logged
    auto submitted = started;
    long long count = 0;
    while (!limit || count < *limit) {
        const std::optional<GpuFrameStream::Picture> test_picture = test.next(cancel);
        if (!test_picture) {
            break;
        }
        const std::optional<GpuFrameStream::Picture> reference_picture = reference.next(cancel);
        if (!reference_picture) {
            release.test(test_picture->slot);
            break;
        }
        if (count == 0) {
            first_pair = std::chrono::steady_clock::now();
            logger.info("First decoded pair ready, steady ns " +
                        std::to_string(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                           first_pair.time_since_epoch()).count()));
            if (on_progress) {
                // Emit an immediate 0-fps report when the first pair arrives so job_runner
                // anchors pass FPS timing here rather than missing the first 250 ms of frames.
                reported = first_pair;
                on_progress(skipped, whole, 0.0);
            }
        }
        score(test_picture->slot, reference_picture->slot);
        release.test(test_picture->slot);
        release.reference(reference_picture->slot);
        ++count;
        const auto now = std::chrono::steady_clock::now();
        if (count == 1) {
            submitted = now;
            rate.first(now, skipped + count);
            logger.info("The decoders gave their first pictures " + seconds_text(first_pair - started) +
                        (range.decode_start > 0 ? " after the frames before the range" : " after they started") +
                        "; the first pair was submitted in " + seconds_text(now - first_pair));
        }
        if (on_progress && now - reported >= std::chrono::milliseconds(250)) {
            if (!start_logged) {
                start_logged = true;
                logger.info(std::to_string(count) + " pairs scored in the " + seconds_text(now - first_pair) +
                            " after the first came");
            }
            reported = now;
            on_progress(skipped + count, whole_so_far(skipped + count, whole), rate.fps(now, skipped + count));
        }
    }
    if (count > 1) {
        const double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - submitted).count();
        if (elapsed > 0) {
            logger.info("Sustained pair submissions after the first pair: " +
                        std::to_string(static_cast<double>(count - 1) / elapsed) + " fps");
        }
    }
    // Emit a final progress report so passes shorter than 250 ms still report their count and FPS.
    if (on_progress && count > 0) {
        on_progress(skipped + count, skipped + count, rate.fps(std::chrono::steady_clock::now(), skipped + count));
    }
}

std::vector<DecodePlan> pair_plans(const PairRequest& request, bool luma_only) {
    require_same_range(request.source, request.distorted);
    std::vector<DecodePlan> plans =
        plan_pair(request.source, request.distorted, request.source_crop, request.distorted_crop, request.size,
                  request.bit_depth, luma_only, request.scale_algorithm, request.decoders);
    if (request.vship != nullptr) {  // VshipBeside needs each video's own chroma planes
        for (DecodePlan& plan : plans) {
            if (plan.chroma == ChromaLayout::yuv420) {
                plan.luma_only = false;
            } else {
                plan.keeps_own_chroma = !plan.scaled();  // VshipBeside does not accept scaled non-4:2:0 frames
            }
        }
    }
    const auto [width, height] = request.size;
    const std::size_t luma_bytes =
        static_cast<std::size_t>(width) * static_cast<std::size_t>(height) * bytes_per_sample(request.bit_depth);
    const std::size_t frame_bytes = PackedFrame(width, height, request.bit_depth).bytes();
    if (std::any_of(plans.begin(), plans.end(), [&](const DecodePlan& plan) {
            return plan.frame_bytes() != (plan.luma_only ? luma_bytes : frame_bytes);
        })) {
        throw GpuDecodeUnavailableError("the decoders' frames are not the size compared at");
    }
    return plans;
}

StreamChoice plain_streams(const std::vector<DecodePlan>& plans, bool want_vvdec, bool hand_over) {
    return {.pool = 4,
            .vvdec = {.test = vvdec_chosen(plans[0], want_vvdec),
                      .reference = vvdec_chosen(plans[1], want_vvdec),
                      .mixed = false},
            .vvdec_device = -1,
            .test_hands_over = hand_over,
            .reference_hands_over = hand_over,
            .cpu_side = std::nullopt};
}

namespace {

// Applies range seeking to `plans` (invoking on_vvdec_opening first if vvdec-vulkan
// will be used) before PairStreams opens either decoder.
std::vector<DecodePlan> sought_plans(const PairRequest& request, std::vector<DecodePlan> plans,
                                     const StreamChoice& choice) {
    if (choice.vvdec.any() && request.on_vvdec_opening) {
        request.on_vvdec_opening();
    }
    plan_pair_seek(plans, request.distorted, request.source, request.range, request.ffmpeg, request.ffprobe,
                   request.cancel);
    return plans;
}

}  // namespace

PairStreams::PairStreams(const PairRequest& request, std::vector<DecodePlan> plans, const StreamChoice& choice)
    : request_(request),
      plans_(sought_plans(request, std::move(plans), choice)),
      test_(open_pass_stream(request.distorted, plans_[0], choice.pool, request.decoders.second, choice.vvdec.test,
                             choice.vvdec_device, request.ffmpeg, request.ffprobe, choice.test_hands_over)),
      reference_(open_pass_stream(request.source, plans_[1], choice.pool, request.decoders.first,
                                  choice.vvdec.reference, choice.vvdec_device, request.ffmpeg, request.ffprobe,
                                  choice.reference_hands_over)) {}

void PairStreams::run(const std::function<void(int, int)>& score, const SlotReleases& releases) {
    test_.start();
    reference_.start();
    score_frame_pairs(test_, reference_, request_.range, request_.total_frames, score, request_.on_progress,
                      request_.cancel, releases);
}

}  // namespace vml
