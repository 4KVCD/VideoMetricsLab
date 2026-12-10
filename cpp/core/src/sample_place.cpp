#include "vml/sample_place.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <future>
#include <thread>
#include <vector>

#include "vml/alignment.h"
#include "vml/alignment_reader.h"
#include "vml/cancel.h"

namespace vml {

namespace {

// A frame at the search's size, its mean taken out and scaled to a set energy, as small integers: the
// dot product of two is their correlation (times sample_scale squared), cheap enough for every place in
// a film. Flat frames (black, a still card) are all zeros: they say nothing.
constexpr int sample_width = 16;
constexpr int sample_height = 9;
constexpr int sample_pixels = sample_width * sample_height;
constexpr double sample_scale = 32.0;
constexpr double sample_least_spread = 2.0;  // 8-bit levels: below, a frame says nothing (black, flat)

std::vector<std::int8_t> normalized_frames(const Fingerprints& prints, std::vector<bool>& flat) {
    const long long count = prints.count();
    std::vector<std::int8_t> out(static_cast<std::size_t>(count) * sample_pixels, 0);
    flat.assign(static_cast<std::size_t>(count), true);
    for (long long f = 0; f < count; ++f) {
        const std::uint8_t* frame = prints.frame(prints.first + f);
        double mean = 0;
        for (int i = 0; i < sample_pixels; ++i) {
            mean += frame[i];
        }
        mean /= sample_pixels;
        double energy = 0;
        for (int i = 0; i < sample_pixels; ++i) {
            energy += (frame[i] - mean) * (frame[i] - mean);
        }
        const double spread = std::sqrt(energy / sample_pixels);
        if (spread < sample_least_spread) {
            continue;
        }
        flat[static_cast<std::size_t>(f)] = false;
        const double scale = sample_scale / spread;
        std::int8_t* to = out.data() + f * sample_pixels;
        for (int i = 0; i < sample_pixels; ++i) {
            to[i] = static_cast<std::int8_t>(std::clamp(std::lround((frame[i] - mean) * scale), -127L, 127L));
        }
    }
    return out;
}

}  // namespace

bool may_be_a_sample(double fps, long long reference_frames, long long test_frames, const AlignmentOptions& options) {
    // Further from both ends than the offsets looked at can reach: only then could it be anywhere else.
    const auto reach = static_cast<long long>(std::llround(options.max_offset_seconds * fps));
    // And at most half its length: a cut or a truncated encode, close to the reference's length, isn't
    // searched for across a film.
    return fps > 0 && test_frames > 0 && reference_frames > 0 && test_frames + 2 * reach < reference_frames &&
           2 * test_frames <= reference_frames;
}

std::vector<long long> find_in_reference(const FingerprintSpansReader& read, double fps, long long reference_frames,
                                         long long test_frames, const CancelToken& cancel,
                                         const std::function<void(double)>& progress) {
    if (fps <= 0 || reference_frames <= 0 || test_frames <= 0) {
        return {};
    }
    const auto frames_of = [fps](double seconds) { return std::max(1LL, std::llround(seconds * fps)); };
    // The test's first minute (or all of it), past what says nothing: the frames looked for.
    const Fingerprints test = read(AlignSide::test, {{0, std::min(test_frames, frames_of(60.0))}}, sample_width,
                                   sample_height, nullptr, {}, cancel)
                                  .front();
    cancel.throw_if_cancelled();
    std::vector<bool> test_flat;
    const std::vector<std::int8_t> test_frames_n = normalized_frames(test, test_flat);
    // Every third frame with something in it, up to 20 s of them: enough to tell a place, few enough to
    // look at every place in a film.
    std::vector<long long> picked;
    const long long step = 3;
    const long long span = frames_of(20.0);
    long long first_content = -1;
    for (long long f = 0; f < test.count(); ++f) {
        if (!test_flat[static_cast<std::size_t>(f)]) {
            first_content = f;
            break;
        }
    }
    if (first_content < 0) {
        return {};  // nothing but black or stills
    }
    for (long long f = first_content; f < test.count() && f < first_content + span; f += step) {
        if (!test_flat[static_cast<std::size_t>(f)]) {
            picked.push_back(f);
        }
    }
    if (picked.size() < 8) {
        return {};
    }
    // The reference, whole, from its start: its frames' places are counted as they come.
    const Fingerprints reference =
        read(AlignSide::reference, {{0, reference_frames + frames_of(60.0)}}, sample_width, sample_height, nullptr,
             [&progress](double share) {
                 if (progress) {
                     progress(0.9 * share);
                 }
             },
             cancel)
            .front();
    cancel.throw_if_cancelled();
    std::vector<bool> reference_flat;
    const std::vector<std::int8_t> reference_n = normalized_frames(reference, reference_flat);
    const long long last = picked.back();
    const long long places = reference.count() - last;
    if (places <= 0) {
        return {};
    }
    // Each place R (the test's frame t on the reference's t + R): the mean correlation of the picked frames.
    std::vector<float> score(static_cast<std::size_t>(places), 0.0F);
    const unsigned threads = std::max(1U, std::min(8U, std::thread::hardware_concurrency()));
    std::atomic<long long> next{0};
    const long long chunk = 4096;
    const double full = sample_scale * sample_scale * sample_pixels * static_cast<double>(picked.size());
    {
        std::vector<std::future<void>> workers;
        for (unsigned i = 0; i < threads; ++i) {
            workers.push_back(std::async(std::launch::async, [&] {
                for (long long from = next.fetch_add(chunk); from < places && !cancel.cancelled();
                     from = next.fetch_add(chunk)) {
                    const long long to = std::min(places, from + chunk);
                    for (long long place = from; place < to; ++place) {
                        long long sum = 0;
                        for (const long long t : picked) {
                            const std::int8_t* a = test_frames_n.data() + t * sample_pixels;
                            const std::int8_t* b = reference_n.data() + (place + t) * sample_pixels;
                            int dot = 0;
                            for (int k = 0; k < sample_pixels; ++k) {
                                dot += a[k] * b[k];
                            }
                            sum += dot;
                        }
                        score[static_cast<std::size_t>(place)] = static_cast<float>(static_cast<double>(sum) / full);
                    }
                }
            }));
        }
        for (std::future<void>& worker : workers) {
            worker.get();
        }
    }
    cancel.throw_if_cancelled();
    // The best places, a few seconds apart, that stand out: a true place correlates near 1, other scenes far
    // below.
    std::vector<long long> order(static_cast<std::size_t>(places));
    for (long long i = 0; i < places; ++i) {
        order[static_cast<std::size_t>(i)] = i;
    }
    const std::size_t wanted = 4;
    std::partial_sort(order.begin(), order.begin() + std::min<long long>(places, 4096), order.end(),
                      [&score](long long a, long long b) {
                          return score[static_cast<std::size_t>(a)] > score[static_cast<std::size_t>(b)];
                      });
    std::vector<long long> found;
    const long long apart = frames_of(5.0);
    for (long long i = 0; i < std::min<long long>(places, 4096) && found.size() < wanted; ++i) {
        const long long place = order[static_cast<std::size_t>(i)];
        if (score[static_cast<std::size_t>(place)] < 0.5F) {
            break;
        }
        if (std::ranges::none_of(found, [&](long long other) { return std::llabs(-other - place) < apart; })) {
            found.push_back(-place);  // as an offset: test minus reference
        }
    }
    if (progress) {
        progress(1.0);
    }
    return found;
}

}  // namespace vml
