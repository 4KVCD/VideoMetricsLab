#include "alignment_matching.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <optional>
#include <thread>
#include <vector>

#include "alignment_parts.h"
#include "vml/alignment.h"
#include "vml/alignment_reader.h"
#include "vml/joining_thread.h"

namespace vml {

namespace alignment_parts {

// Frames [first, end) of `whole`, as a read of them alone hands them over: the frames, whether the video ended
// before `end`, and stopped where `enough` says (asked after each frame, as the readers ask it; not the video's
// end then). Nothing where `whole` does not hold them: they start before it or past its end, or go on past an
// end it did not reach.
std::optional<Fingerprints> cut_frames(const Fingerprints& whole, long long first, long long end,
                                       const std::function<bool(const Fingerprints&)>& enough) {
    if (first < whole.first || first > whole.end() || (end > whole.end() && !whole.reached_end)) {
        return std::nullopt;
    }
    Fingerprints cut;
    cut.width = whole.width;
    cut.height = whole.height;
    cut.first = first;
    const long long to = std::min(end, whole.end());
    const auto frame = [&whole](long long number) {
        return whole.luma.begin() + (number - whole.first) * static_cast<long long>(whole.width) * whole.height;
    };
    if (!enough) {
        cut.luma.assign(frame(first), frame(to));
    } else {
        for (long long number = first; number < to; ++number) {
            cut.luma.insert(cut.luma.end(), frame(number), frame(number + 1));
            if (enough(cut)) {
                return cut;
            }
        }
    }
    cut.reached_end = whole.reached_end && end > whole.end();
    return cut;
}

}  // namespace alignment_parts

namespace {

// A block's fingerprints as vectors: each frame less its mean, and each
// frame's difference from the one before (none for the block's first).
struct Prepared {
    long long first = 0;
    long long count = 0;
    std::size_t size = 0;
    std::vector<float> picture;  // count x size
    std::vector<float> picture_energy;
    std::vector<float> motion;   // count x size; frame 0's is zero
    std::vector<float> motion_energy;
    bool has_motion(long long number) const { return number > first; }
};

Prepared prepare(const Fingerprints& prints) {
    Prepared prepared;
    prepared.first = prints.first;
    prepared.count = prints.count();
    prepared.size = static_cast<std::size_t>(prints.width) * static_cast<std::size_t>(prints.height);
    const std::size_t n = prepared.size;
    prepared.picture.resize(static_cast<std::size_t>(prepared.count) * n);
    prepared.motion.resize(static_cast<std::size_t>(prepared.count) * n);
    prepared.picture_energy.resize(static_cast<std::size_t>(prepared.count));
    prepared.motion_energy.resize(static_cast<std::size_t>(prepared.count));
    for (long long k = 0; k < prepared.count; ++k) {
        const std::uint8_t* luma = prints.luma.data() + static_cast<std::size_t>(k) * n;
        double sum = 0;
        for (std::size_t i = 0; i < n; ++i) {
            sum += luma[i];
        }
        const auto mean = static_cast<float>(sum / static_cast<double>(n));
        float* picture = prepared.picture.data() + static_cast<std::size_t>(k) * n;
        double energy = 0;
        for (std::size_t i = 0; i < n; ++i) {
            picture[i] = static_cast<float>(luma[i]) - mean;
            energy += static_cast<double>(picture[i]) * picture[i];
        }
        prepared.picture_energy[static_cast<std::size_t>(k)] = static_cast<float>(energy);
        float* motion = prepared.motion.data() + static_cast<std::size_t>(k) * n;
        double motion_energy = 0;
        if (k > 0) {
            const std::uint8_t* before = luma - n;
            for (std::size_t i = 0; i < n; ++i) {
                motion[i] = static_cast<float>(luma[i]) - static_cast<float>(before[i]);
                motion_energy += static_cast<double>(motion[i]) * motion[i];
            }
        }
        prepared.motion_energy[static_cast<std::size_t>(k)] = static_cast<float>(motion_energy);
    }
    return prepared;
}

float dot(const float* a, const float* b, std::size_t n) {
    float sum0 = 0, sum1 = 0, sum2 = 0, sum3 = 0;
    std::size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        sum0 += a[i] * b[i];
        sum1 += a[i + 1] * b[i + 1];
        sum2 += a[i + 2] * b[i + 2];
        sum3 += a[i + 3] * b[i + 3];
    }
    for (; i < n; ++i) {
        sum0 += a[i] * b[i];
    }
    return (sum0 + sum1) + (sum2 + sum3);
}

struct OffsetScore {
    double combined = -2.0;  // below any real score: not enough overlap
    double spatial = 0.0;
    double temporal = 0.0;
    long long overlap = 0;
};

OffsetScore score_offset(const Prepared& test, long long test_first, long long test_end, const Prepared& reference,
                         long long offset, long long needed, double still_energy) {
    double picture_num = 0, picture_den = 0, motion_num = 0, motion_den = 0;
    long long overlap = 0, motion_frames = 0;
    const std::size_t n = test.size;
    for (long long t = test_first; t < test_end; ++t) {
        const long long r = t - offset;
        if (r < reference.first || r >= reference.first + reference.count) {
            continue;
        }
        ++overlap;
        const auto tk = static_cast<std::size_t>(t - test.first);
        const auto rk = static_cast<std::size_t>(r - reference.first);
        picture_num += 2.0 * dot(test.picture.data() + tk * n, reference.picture.data() + rk * n, n);
        picture_den += static_cast<double>(test.picture_energy[tk]) + reference.picture_energy[rk];
        if (test.has_motion(t) && reference.has_motion(r)) {
            motion_num += 2.0 * dot(test.motion.data() + tk * n, reference.motion.data() + rk * n, n);
            motion_den += static_cast<double>(test.motion_energy[tk]) + reference.motion_energy[rk];
            ++motion_frames;
        }
    }
    OffsetScore score;
    score.overlap = overlap;
    if (overlap < needed || picture_den <= 0) {
        return score;
    }
    score.spatial = picture_num / picture_den;
    // Motion counts where there is some: a still window's differences are
    // its noise, which says nothing of where it is.
    const bool moves = motion_frames > 0 && motion_den / (2.0 * static_cast<double>(motion_frames) *
                                                          static_cast<double>(n)) >= still_energy;
    score.temporal = moves ? motion_num / motion_den : score.spatial;
    score.combined = (score.spatial + score.temporal) / 2;
    return score;
}

}  // namespace

std::vector<bool> content_frames(const Fingerprints& prints, const AlignmentOptions& options) {
    const Prepared prepared = prepare(prints);
    const auto n = static_cast<double>(prepared.size);
    std::vector<bool> content(static_cast<std::size_t>(prepared.count));
    for (long long k = 0; k < prepared.count; ++k) {
        const double detail = std::sqrt(prepared.picture_energy[static_cast<std::size_t>(k)] / n);
        // The first frame's motion is the second's.
        const long long m = k == 0 ? std::min(1LL, prepared.count - 1) : k;
        const double motion = m > 0 ? std::sqrt(prepared.motion_energy[static_cast<std::size_t>(m)] / n) : 0.0;
        content[static_cast<std::size_t>(k)] = detail >= options.detail && motion >= options.motion;
    }
    return content;
}

std::optional<long long> content_start(const Fingerprints& prints, long long run, const AlignmentOptions& options) {
    const std::vector<bool> content = content_frames(prints, options);
    const auto count = static_cast<long long>(content.size());
    run = std::max(1LL, std::min(run, count));
    long long in_run = 0;
    for (long long k = 0; k < count; ++k) {
        in_run += content[static_cast<std::size_t>(k)] ? 1 : 0;
        if (k >= run) {
            in_run -= content[static_cast<std::size_t>(k - run)] ? 1 : 0;
        }
        if (k + 1 >= run && 2 * in_run >= run) {
            for (long long j = k + 1 - run; j <= k; ++j) {
                if (content[static_cast<std::size_t>(j)]) {
                    return prints.first + j;
                }
            }
        }
    }
    return std::nullopt;
}

std::optional<long long> content_end(const Fingerprints& prints, long long run, const AlignmentOptions& options) {
    const std::vector<bool> content = content_frames(prints, options);
    const auto count = static_cast<long long>(content.size());
    run = std::max(1LL, std::min(run, count));
    long long in_run = 0;
    for (long long k = count - 1; k >= 0; --k) {
        in_run += content[static_cast<std::size_t>(k)] ? 1 : 0;
        if (k + run < count) {
            in_run -= content[static_cast<std::size_t>(k + run)] ? 1 : 0;
        }
        if (count - k >= run && 2 * in_run >= run) {
            for (long long j = k + run - 1; j >= k; --j) {
                if (content[static_cast<std::size_t>(j)]) {
                    return prints.first + j + 1;
                }
            }
        }
    }
    return std::nullopt;
}

std::vector<signed char> frame_states(const Fingerprints& test, const Fingerprints& reference, long long offset,
                                      const AlignmentOptions& options) {
    std::vector<signed char> states(static_cast<std::size_t>(std::max(0LL, test.count())), 0);
    if (test.width != reference.width || test.height != reference.height || test.count() == 0) {
        return states;
    }
    const Prepared t = prepare(test);
    const Prepared r = prepare(reference);
    const std::vector<bool> test_content = content_frames(test, options);
    const std::vector<bool> reference_content = content_frames(reference, options);
    const std::size_t n = t.size;
    // Detail enough to tell pictures apart: a dim scene's or a fade's fingerprint is mostly an encode's noise.
    const double clear = options.frame_detail * options.frame_detail * static_cast<double>(n);
    for (long long frame = test.first; frame < test.end(); ++frame) {
        const long long other = frame - offset;
        if (other < reference.first || other >= reference.end()) {
            continue;  // nothing of the reference's there
        }
        const auto tk = static_cast<std::size_t>(frame - test.first);
        const auto rk = static_cast<std::size_t>(other - reference.first);
        signed char& state = states[tk];
        if (test_content[tk] != reference_content[rk]) {
            // A still card or a held picture against the film's moving pictures, or the other way.
            const bool moving_clear = test_content[tk] ? t.picture_energy[tk] >= clear : r.picture_energy[rk] >= clear;
            state = moving_clear ? -1 : 0;
            continue;
        }
        if (!test_content[tk] || t.picture_energy[tk] < clear || r.picture_energy[rk] < clear) {
            continue;  // black, stills, or too little detail on either side: says nothing
        }
        const double energy = static_cast<double>(t.picture_energy[tk]) + r.picture_energy[rk];
        const double spatial = 2.0 * dot(t.picture.data() + tk * n, r.picture.data() + rk * n, n) / energy;
        state = spatial >= options.frame_match ? 1 : -1;
    }
    return states;
}

WindowMatch match_window(const Fingerprints& test, long long test_first, long long test_end,
                         const Fingerprints& reference, long long offset_min, long long offset_max,
                         const AlignmentOptions& options) {
    WindowMatch match;
    test_first = std::max(test_first, test.first);
    test_end = std::min(test_end, test.end());
    match.test_first = test_first;
    match.test_end = test_end;
    match.reference_first = reference.first;
    match.reference_end = reference.end();
    match.offset_min = offset_min;
    match.offset_max = offset_max;
    match.offset = offset_min;
    match.runner_up_offset = offset_min;
    match.confirm_first = test_first;
    if (test_end <= test_first || offset_max < offset_min || test.width != reference.width ||
        test.height != reference.height) {
        match.verdict = WindowMatch::Verdict::no_content;
        return match;
    }
    if (reference.count() == 0) {
        match.verdict = WindowMatch::Verdict::no_match;  // looked for past the reference's end: not there
        return match;
    }
    {
        const std::vector<bool> content = content_frames(test, options);
        long long counted = 0;
        for (long long t = test_first; t < test_end; ++t) {
            counted += content[static_cast<std::size_t>(t - test.first)] ? 1 : 0;
        }
        match.content_share = static_cast<double>(counted) / static_cast<double>(test_end - test_first);
    }
    const Prepared t = prepare(test);
    const Prepared r = prepare(reference);
    const long long needed = std::max(1LL, (test_end - test_first) / 2);
    const double still_energy = options.motion * options.motion / 4;
    std::vector<OffsetScore> scores(static_cast<std::size_t>(offset_max - offset_min + 1));
    // The offsets shared among threads: each is a few hundred thousand dot products.
    const unsigned threads = std::max(1U, std::min(8U, std::thread::hardware_concurrency()));
    std::atomic<long long> next{offset_min};
    {
        const std::vector<JoiningThread> workers = start_threads(
            threads,
            [&] {
                for (long long offset = next++; offset <= offset_max; offset = next++) {
                    scores[static_cast<std::size_t>(offset - offset_min)] =
                        score_offset(t, test_first, test_end, r, offset, needed, still_energy);
                }
            },
            "Alignment");
    }  // waits for them
    std::size_t best = 0;
    for (std::size_t i = 1; i < scores.size(); ++i) {
        if (scores[i].combined > scores[best].combined) {
            best = i;
        }
    }
    const OffsetScore& top = scores[best];
    match.offset = offset_min + static_cast<long long>(best);
    match.score = std::max(0.0, top.combined);
    match.spatial = top.spatial;
    match.temporal = top.temporal;
    match.overlap = top.overlap;
    match.runner_up = 0.0;
    match.runner_up_offset = match.offset;
    for (std::size_t i = 0; i < scores.size(); ++i) {
        const long long apart = std::llabs(static_cast<long long>(i) - static_cast<long long>(best));
        if (apart >= options.far_frames && scores[i].combined > match.runner_up) {
            match.runner_up = scores[i].combined;
            match.runner_up_offset = offset_min + static_cast<long long>(i);
        }
        if (apart == 1) {
            match.neighbour = std::max(match.neighbour, scores[i].combined);
        }
    }
    {
        // The PSNR check's frames: those of the window with the most motion, where a wrong offset shows
        // (a still has the same PSNR at every offset), among those the reference has at this offset and the
        // ones beside it.
        const long long span = std::min<long long>(options.confirm_frames, test_end - test_first);
        const long long low = std::max(test_first, reference.first + match.offset + 1);
        const long long high = std::min(test_end, reference.end() + match.offset - 1);
        match.confirm_first = std::max(test_first, (test_first + test_end - span) / 2);
        double moving = 0, best_moving = -1;
        for (long long k = low; k < high; ++k) {
            moving += t.motion_energy[static_cast<std::size_t>(k - t.first)];
            if (k - span >= low) {
                moving -= t.motion_energy[static_cast<std::size_t>(k - span - t.first)];
            }
            if (k + 1 - span >= low && moving > best_moving) {
                best_moving = moving;
                match.confirm_first = k + 1 - span;
            }
        }
    }
    if (top.combined < -1.0) {
        match.verdict = WindowMatch::Verdict::no_match;
    } else if (match.score >= options.good && match.score - match.runner_up >= options.margin) {
        match.verdict = WindowMatch::Verdict::trusted;
    } else if (match.content_share < 0.25) {
        match.verdict = WindowMatch::Verdict::no_content;
    } else if (match.score >= options.promising) {
        match.verdict = WindowMatch::Verdict::ambiguous;
    } else {
        match.verdict = WindowMatch::Verdict::no_match;
    }
    return match;
}

std::optional<double> luma_psnr(const Fingerprints& test, const Fingerprints& reference, long long test_first,
                                long long frames, long long offset) {
    if (test.width != reference.width || test.height != reference.height) {
        return std::nullopt;
    }
    const auto n = static_cast<std::size_t>(test.width) * static_cast<std::size_t>(test.height);
    double squares = 0;
    long long counted = 0;
    for (long long t = test_first; t < test_first + frames; ++t) {
        const long long r = t - offset;
        if (t < test.first || t >= test.end() || r < reference.first || r >= reference.end()) {
            continue;
        }
        const std::uint8_t* a = test.frame(t);
        const std::uint8_t* b = reference.frame(r);
        long long sum = 0;
        for (std::size_t i = 0; i < n; ++i) {
            const int d = static_cast<int>(a[i]) - static_cast<int>(b[i]);
            sum += d * d;
        }
        squares += static_cast<double>(sum) / static_cast<double>(n);
        ++counted;
    }
    if (counted == 0) {
        return std::nullopt;
    }
    const double mse = squares / static_cast<double>(counted);
    return mse <= 0 ? 100.0 : 10.0 * std::log10(255.0 * 255.0 / mse);
}

}  // namespace vml
