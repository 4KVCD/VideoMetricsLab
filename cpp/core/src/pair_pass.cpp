// A pass over two videos' pictures, each decoded by the app (gpu_frames.h,
// pair_pass.h): the pair's decode plans and checks, its two decoders, and the
// loop that hands each pair of pictures to the scorer.

#include "vml/pair_pass.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstring>
#include <future>

#include "vml/app_log.h"
#include "vml/number_format.h"
#include "vml/run_status.h"

namespace vml {

namespace {

// The log of the decoding, as gpu_frames.cpp's (its name a constant: no state).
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
    std::vector<DecodePlan> plans;
    for (const bool test_video : {true, false}) {
        const VideoInfo& info = test_video ? distorted : source;
        DecodePlan plan =
            plan_decode(info, test_video ? distorted_crop : source_crop, 6, luma_only, size, scale_algorithm);
        widen_to(plan, info, bit_depth);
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
        // FFmpeg repeats full-range luma's top bits only where it copies the planes, 4:2:0's: its scaler, which
        // makes other chroma 4:2:0, shifts every sample
        plan.widen = info.full_range() && plan.chroma == ChromaLayout::yuv420 ? widen_repeat : widen_shift;
    }
    if (plan.bit_depth > bit_depth) {
        throw GpuDecodeUnavailableError("the videos are compared at " + std::to_string(bit_depth) +
                                        " bits and one is " + std::to_string(plan.bit_depth) + "-bit");
    }
}

namespace {

// Thrown into the test video's pass over its first pictures when the
// reference's ended or failed first: no pair can follow.
struct ReferenceStopped {};

// Passes over the test video's first `test_count` pictures and the
// reference's first `reference_count` (score_frame_pairs; they differ by the
// videos' leads), each on its own decoder at once, telling `on_skipped` how
// far the slower one is, in pictures short of its count. False when either
// video ends first. Should one fail or be cancelled, the other is stopped
// before the error goes on.
bool skip_both(GpuFrameStream& test, GpuFrameStream& reference, long long test_count, long long reference_count,
               const CancelToken& cancel, const std::function<void(long long)>& on_skipped) {
    // Progress counts the pictures of the longer pass over, the shorter one's
    // as far along it.
    const long long count = std::max(test_count, reference_count);
    const auto scaled = [count](long long done, long long of) {
        return of >= count || of <= 0 ? done : done + (count - of);
    };
    std::atomic<long long> reference_skipped = 0;
    std::atomic<bool> reference_stopped = false;  // it ended or failed before its count
    CancelToken reference_cancel;                 // the reference's own, stopped with the test video's pass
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
        return reference_skip.get();  // false, or the reference's error
    } catch (...) {
        reference_cancel.cancel();
        try {
            static_cast<void>(reference_skip.get());  // only to wait for it
        } catch (...) {
            // The test video's error is the one to report.
        }
        throw;
    }
    if (!test_has) {
        reference_cancel.cancel();  // the comparison ends with the test video
    }
    while (reference_skip.wait_for(std::chrono::milliseconds(100)) != std::future_status::ready) {
        if (cancel.cancelled()) {
            reference_cancel.cancel();  // a cancel of the run while the reference is still passing over
        } else if (test_has && on_skipped) {
            on_skipped(reference_skipped.load());  // the reference catching up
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

// The frames per second since the first frame came, for the speed and time
// left on the progress line. The wait for that frame is left out: it is the
// decoders' start-up (the GPU VVC decoder's first run compiles its shaders
// for tens of seconds), and spread over the few frames done it read as
// "0.0 fps, 1:13:30 remaining" on a run that then took seconds. 0 (nothing
// shown) until a frame has come after the first.
class FrameRate {
public:
    using Clock = std::chrono::steady_clock;

    // The first frame came at `now`, with `frames` counted; later calls do nothing.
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

// "1.2 s": a span of the pass's start for the log.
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
    // Progress counts the frames passed over to the range too, which can be
    // most of the time a range late in a long video takes; a seek's are not.
    // Each video passes over its own frames before the range: its lead too.
    const long long test_skip = test_frames(range).decode_start;
    const long long reference_skip = source_frames(range).decode_start;
    const long long skipped = std::max(test_skip - test.seeked_over(), reference_skip - reference.seeked_over());
    const long long whole = total_frames + skipped;
    // The start of the pass is logged in steps (the decoders' first pictures,
    // the first pair's scoring, the pairs until the first progress report
    // after it), for a slow start to show where its time went.
    auto started = std::chrono::steady_clock::now();
    FrameRate skip_rate;
    if ((test_skip > 0 || reference_skip > 0) &&
        !skip_both(test, reference, test_skip, reference_skip, cancel, [&](long long done) {
            if (on_progress) {
                const auto now = std::chrono::steady_clock::now();
                if (done > 0) {  // it is also called while the first frame is awaited
                    skip_rate.first(now, done);
                }
                on_progress(done, whole, skip_rate.fps(now, done));
            }
        })) {
        return;  // the videos end before the range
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
    std::chrono::steady_clock::time_point first_pair;  // when the first pair came
    bool start_logged = false;  // the pairs until the first report after the first pair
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
            if (on_progress) {
                // The first pair is decoded: scoring starts now. The run times the
                // pass's fps from its first report (job_runner), so this one must
                // not wait for the interval below, or the frames scored meanwhile
                // would count without their time.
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
            rate.first(now, skipped + count);
            logger.info("The decoders gave their first pictures " + seconds_text(first_pair - started) +
                        (range.decode_start > 0 ? " after the frames before the range" : " after they started") +
                        "; the first pair was scored in " + seconds_text(now - first_pair));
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
    // The last frame is in (whole_so_far), with the frames since the last report: without them a pass shorter than
    // the interval would end on the start's count, none scored, and no fps.
    if (on_progress && count > 0) {
        on_progress(skipped + count, skipped + count, rate.fps(std::chrono::steady_clock::now(), skipped + count));
    }
}

std::vector<DecodePlan> pair_plans(const PairRequest& request, bool luma_only) {
    require_same_range(request.source, request.distorted);
    std::vector<DecodePlan> plans =
        plan_pair(request.source, request.distorted, request.source_crop, request.distorted_crop, request.size,
                  request.bit_depth, luma_only, request.scale_algorithm, request.decoders);
    if (request.vship != nullptr) {  // which reads each video's own chroma, whatever the others read
        for (DecodePlan& plan : plans) {
            if (plan.chroma == ChromaLayout::yuv420) {
                plan.luma_only = false;
            } else {
                plan.keeps_own_chroma = !plan.scaled();  // of a scaled one VshipBeside takes nothing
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

// The plans of a pass about to open its decoders, sought (plan_pair_seek) once on_vvdec_opening is called where
// vvdec-vulkan decodes a video: PairStreams' first step, before either decoder opens.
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
