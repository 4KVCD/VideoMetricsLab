#include "vml/sample_place.h"

#include <algorithm>
#include <cmath>
#include <future>

#include "film_keyframes.h"
#include "keyframe_places.h"
#include "vml/alignment.h"
#include "vml/alignment_reader.h"
#include "vml/cancel.h"

namespace vml {

using namespace alignment_parts;

bool may_be_a_sample(double fps, long long reference_frames, long long test_frames, const AlignmentOptions& options) {
    // Further from both ends than the offsets looked at can reach: only then could it be anywhere else.
    const auto reach = static_cast<long long>(std::llround(options.max_offset_seconds * fps));
    // And at most half its length: a cut or a truncated encode, close to the reference's length, isn't
    // searched for across a film.
    return fps > 0 && test_frames > 0 && reference_frames > 0 && test_frames + 2 * reach < reference_frames &&
           2 * test_frames <= reference_frames;
}

SamplePlaces find_in_reference(const std::string& ffmpeg, const VideoInfo& reference,
                               const std::optional<CropBox>& reference_crop, const FingerprintSpansReader& read,
                               const FrameSpan& part, double fps, const AlignmentOptions& options,
                               const CancelToken& cancel, const std::function<void(double)>& progress) {
    // Three keyframes asked for in the part's length; on one grid, so that the film's next clip needs few others.
    const double length = static_cast<double>(part.max_frames) / fps;
    double every = KeyframePlaces::finest;
    while (every < 20.0 && 2 * every <= length / 3) {
        every *= 2;
    }
    std::vector<double> times;
    for (int i = 0; i * every < reference.length_seconds(); ++i) {
        times.push_back(i * every);
    }
    // The test's pictures meanwhile: the keyframes are decoded on the CPU. A frame more than the part's: the stretch
    // of a short test that its proof reads (WholeReads), so that its frames are decoded once.
    std::future<Fingerprints> part_read = std::async(std::launch::async, [&] {
        const FrameSpan one_more{part.first, part.max_frames + 1};
        return read(AlignSide::test, {one_more}, keyframe_print_width, keyframe_print_height, nullptr, {}, cancel)
            .front();
    });
    const auto keyframes = [&](const std::vector<double>& at, double from) {
        return film_keyframes(ffmpeg, reference, reference_crop, at, cancel, [&progress, from](double done) {
            if (progress) {
                progress(from + 0.5 * done);
            }
        });
    };
    const KeyframePrints coarse = keyframes(times, 0.0);
    const Fingerprints pictures = part_read.get();
    cancel.throw_if_cancelled();
    const long long film_frames = reference.estimated_frame_count();
    KeyframePlaces places(pictures, coarse, film_frames, fps);
    if (places.any_open() && !coarse.no_index) {
        places = KeyframePlaces(pictures, keyframes(places.would_tell(), 0.5), film_frames, fps);
    }
    SamplePlaces found;
    found.all_judged = !places.any_open();
    found.no_index = coarse.no_index;
    // (less the second a place may be wrong by)
    for (const long long place : places.best(std::max(0.0, options.max_offset_seconds - 1.0))) {
        found.offsets.push_back(part.first - place);
    }
    return found;
}

}  // namespace vml
