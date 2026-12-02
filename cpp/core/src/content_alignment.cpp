#include "vml/content_alignment.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <fstream>
#include <future>
#include <limits>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <thread>

#include "vml/app_log.h"
#include "vml/ffmpeg_tools.h"
#include "vml/frame_range.h"
#include "vml/geometry.h"
#include "vml/gpu_frames.h"
#include "vml/number_format.h"
#include "vml/platform/process.h"
#include "vml/platform/system.h"
#include "vml/python_json.h"
#include "vml/python_text.h"
#include "vml/range_seek.h"
#include "vml/sha256.h"
#include "vml/temp_files.h"
#include "vml/time_format.h"

namespace vml {

namespace {

using Clock = std::chrono::steady_clock;

const app_log::Logger logger("vml.content_alignment");

std::string with_thousands(long long number) {
    std::string digits = std::to_string(std::llabs(number));
    for (auto at = static_cast<long long>(digits.size()) - 3; at > 0; at -= 3) {
        digits.insert(static_cast<std::size_t>(at), ",");
    }
    return (number < 0 ? "-" : "") + digits;
}

double seconds_since(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
}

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

std::string time_text(long long frame, double fps) {
    return fps > 0 ? format_hms(static_cast<double>(frame) / fps) : std::to_string(frame);
}

std::string signed_frames(long long frames) { return (frames > 0 ? "+" : "") + std::to_string(frames); }

// How long `frames` last: to a tenth of a second from a second ("13.6 s"), to the millisecond below
// ("0.042 s": a frame or two).
std::string seconds_text(long long frames, double fps) {
    const double seconds = fps > 0 ? static_cast<double>(std::llabs(frames)) / fps : 0.0;
    return format_fixed(seconds, seconds >= 1.0 ? 1 : 3) + " s";
}

bool trusted(const WindowMatch& match) { return match.verdict == WindowMatch::Verdict::trusted; }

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
        return static_cast<int>(reading_.size()) - 1;
    }
    void at(int slot, double share) {
        const std::lock_guard lock(mutex_);
        reading_[static_cast<std::size_t>(slot)] = std::clamp(share, 0.0, 1.0);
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
    double sent_ = 0.0;
};

}  // namespace

std::string_view outcome_word(Alignment::Outcome outcome) {
    switch (outcome) {
        case Alignment::Outcome::aligned:
            return "aligned";
        case Alignment::Outcome::offset:
            return "offset";
        case Alignment::Outcome::drift:
            return "drift";
        case Alignment::Outcome::uncertain:
            return "uncertain";
        case Alignment::Outcome::no_match:
            return "no_match";
    }
    return "no_match";
}

std::string_view verdict_word(WindowMatch::Verdict verdict) {
    switch (verdict) {
        case WindowMatch::Verdict::trusted:
            return "trusted";
        case WindowMatch::Verdict::ambiguous:
            return "ambiguous";
        case WindowMatch::Verdict::no_match:
            return "no_match";
        case WindowMatch::Verdict::no_content:
            return "no_content";
    }
    return "no_match";
}

// ------------------------------------------------------------ decisions

bool lengths_alone_differ(const VideoInfo& reference, const VideoInfo& test) {
    if (reference.duration <= 0 || test.duration <= 0 || reference.fps <= 0 || test.fps <= 0 ||
        reference.is_raw_stream() || test.is_raw_stream() || durations_match(reference, test)) {
        return false;
    }
    // Whatever else pair_problem says first (the rates) is its answer, not an alignment's.
    const std::optional<std::string> problem = pair_problem(reference, test, ComparedRange{});
    return problem && problem->starts_with("Durations do not match");
}

bool common_length_safe(const Alignment& alignment) {
    if (alignment.outcome == Alignment::Outcome::aligned) {
        return true;
    }
    if (alignment.outcome != Alignment::Outcome::uncertain) {
        return false;
    }
    bool at_zero = false;
    for (const WindowMatch& match : alignment.windows) {
        if (trusted(match)) {
            if (match.offset != 0) {
                return false;
            }
            at_zero = true;
        }
    }
    for (const AlignmentCheck& check : alignment.checks) {
        if (!check.passed || check.offset != 0) {
            return false;
        }
    }
    return at_zero && !alignment.checks.empty();
}

std::optional<ComparedRange> common_length_range(const Alignment& alignment, const VideoInfo& reference,
                                                 const VideoInfo& test) {
    if (!common_length_safe(alignment)) {
        return std::nullopt;
    }
    const long long shorter = std::min(reference.estimated_frame_count(), test.estimated_frame_count());
    const long long found = alignment.common_frames > 0
                                ? alignment.common_frames
                                : std::min(alignment.reference_frames, alignment.test_frames);
    // Never past the frames found: a run expects every frame of its range.
    const long long end = std::min(found, shorter);
    if (end <= 0) {
        return std::nullopt;
    }
    return ComparedRange{0, end, true};
}

std::optional<AlignmentLeads> alignment_leads(const Alignment& alignment) {
    if (alignment.outcome == Alignment::Outcome::aligned) {
        return AlignmentLeads{};
    }
    if (alignment.outcome != Alignment::Outcome::offset || alignment.offset == 0) {
        return std::nullopt;
    }
    return AlignmentLeads{std::max(0LL, -alignment.offset), std::max(0LL, alignment.offset)};
}

std::optional<ComparedRange> aligned_range(const Alignment& alignment, const VideoInfo& reference,
                                           const VideoInfo& test) {
    const std::optional<AlignmentLeads> leads = alignment_leads(alignment);
    if (!leads) {
        return std::nullopt;
    }
    const long long shorter = std::min(reference.estimated_frame_count() - leads->source,
                                       test.estimated_frame_count() - leads->test);
    const long long found = alignment.common_frames > 0
                                ? alignment.common_frames
                                : std::min(alignment.reference_frames - leads->source,
                                           alignment.test_frames - leads->test);
    // Never past the frames found: a run expects every frame of its range. The range counts the
    // reference's frames (frame_range.h): from its lead.
    const long long common = std::min(found, shorter);
    if (common <= 0) {
        return std::nullopt;
    }
    return ComparedRange{leads->source, leads->source + common, true};
}

std::string alignment_message(const Alignment& alignment) {
    // Times and numbers only in what changes, so that the window finds each sentence among its
    // translations (tr_message); the frames are in the JSON.
    const double fps = alignment.fps;
    switch (alignment.outcome) {
        case Alignment::Outcome::aligned: {
            const long long tail = alignment.reference_frames - alignment.test_frames;
            const std::string common =
                format_hms(fps > 0 ? static_cast<double>(alignment.common_frames) / fps : 0.0, 3);
            if (tail > 0) {
                return "Lines up with the reference from the start; the reference goes on " + seconds_text(tail, fps) +
                       " longer. The common length is scored: " + common + ".";
            }
            if (tail < 0) {
                return "Lines up with the reference from the start, and goes on " + seconds_text(tail, fps) +
                       " longer than it. The common length is scored: " + common + ".";
            }
            return "Lines up with the reference from the start. The common length is scored: " + common + ".";
        }
        case Alignment::Outcome::offset: {
            const std::string common =
                format_hms(fps > 0 ? static_cast<double>(alignment.common_frames) / fps : 0.0, 3);
            if (alignment.offset > 0) {
                return "Starts " + seconds_text(alignment.offset, fps) +
                       " later than the reference: its first frames are passed over, and the rest lines up. The "
                       "common length is scored: " + common + ".";
            }
            return "Starts " + seconds_text(alignment.offset, fps) +
                   " earlier than the reference: the reference's first frames are passed over, and the rest lines "
                   "up. The common length is scored: " + common + ".";
        }
        case Alignment::Outcome::drift: {
            const long long change = alignment.end_offset.value_or(alignment.offset) - alignment.offset;
            const long long from = alignment.drift_between ? alignment.drift_between->first : 0;
            const long long to = alignment.drift_between ? alignment.drift_between->second : alignment.test_frames;
            return std::string(change < 0 ? "Frames dropped" : "Frames added") + " in the test video between " +
                   time_text(from, fps) + " and " + time_text(to, fps) +
                   ": the two no longer line up after that. Not scored.";
        }
        case Alignment::Outcome::uncertain:
            if (common_length_safe(alignment)) {
                return "Not sure these line up: one end matched from the start, the other could not be told "
                       "(black, credits or a still). Not scored unless you score the common length anyway.";
            }
            // The pictures matched, but a frame-by-frame check said otherwise: not "nothing was found".
            if (std::ranges::any_of(alignment.checks, [](const AlignmentCheck& check) { return !check.passed; })) {
                return "Not sure how these line up: the pictures matched, but the frame-by-frame check did not "
                       "confirm it. Not scored.";
            }
            return "Not sure how these line up: no offset was found at both ends. Not scored.";
        case Alignment::Outcome::no_match:
            break;
    }
    return "Couldn't line these up: the test video's pictures are not found in the reference. Not scored.";
}

// ------------------------------------------------------------ the pieces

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
        std::vector<std::thread> workers;
        for (unsigned i = 0; i < threads; ++i) {
            workers.emplace_back([&] {
                for (long long offset = next++; offset <= offset_max; offset = next++) {
                    scores[static_cast<std::size_t>(offset - offset_min)] =
                        score_offset(t, test_first, test_end, r, offset, needed, still_energy);
                }
            });
        }
        for (std::thread& worker : workers) {
            worker.join();
        }
    }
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

// ------------------------------------------------------------ the alignment

FingerprintSpansReader read_each(FingerprintReader read) {
    return [read = std::move(read)](AlignSide side, const std::vector<FrameSpan>& spans, int width, int height,
                                    const std::function<bool(const Fingerprints&)>& enough,
                                    const std::function<void(double)>& progress, const CancelToken&) {
        std::vector<Fingerprints> got;
        for (std::size_t i = 0; i < spans.size(); ++i) {
            got.push_back(read(side, spans[i].first, spans[i].max_frames, width, height,
                               spans.size() == 1 ? enough : nullptr,
                               [&](double share) {
                                   if (progress) {
                                       progress((static_cast<double>(i) + share) / static_cast<double>(spans.size()));
                                   }
                               }));
        }
        return got;
    };
}

Alignment align_with(const FingerprintSpansReader& read_frames, double fps, long long reference_frames,
                     long long test_frames, int confirm_width, int confirm_height, const AlignmentOptions& options,
                     const CancelToken& cancel, const std::function<void(const std::string&)>& say,
                     const std::function<void(double)>& progress) {
    const Clock::time_point began = Clock::now();
    Alignment alignment;
    alignment.fps = fps;
    if (test_frames <= 0 || reference_frames <= 0 || fps <= 0) {
        throw std::runtime_error("the videos' lengths are not known");
    }
    const auto tell = [&say](const std::string& text) {
        if (say) {
            say(text);
        }
    };
    const auto frames_of = [fps](double seconds) { return std::max(1LL, std::llround(seconds * fps)); };
    const long long window = frames_of(options.window_seconds);
    const long long reach = frames_of(options.max_offset_seconds);
    const long long skip = frames_of(options.skip_seconds);
    const long long run = frames_of(1.0);
    const int w = options.fingerprint_width;
    const int h = options.fingerprint_height;
    // The windows are placed in the length both videos have, as estimated: a test running far past the
    // reference's end is looked for where the reference has pictures.
    const long long shorter = std::min(reference_frames, test_frames);
    // A read at each end of each video, one of the middle windows of each, and one of the PSNR checks'
    // frames of each: more are planned as they are needed.
    ReadProgress reads(progress, 6);

    // Each video's end, where a read reached it with frames (a read starting past the end says only that
    // the end is before it); the furthest such.
    std::mutex ends_mutex;
    std::optional<long long> reference_end;
    std::optional<long long> test_end;
    // `token`: `cancel`, or the end chain's own (end_cancel).
    const auto read_spans = [&](const CancelToken& token, AlignSide side, std::vector<FrameSpan> spans, int width,
                                int height, const std::function<bool(const Fingerprints&)>& enough) {
        token.throw_if_cancelled();
        for (FrameSpan& span : spans) {
            span.first = std::max(0LL, span.first);
            span.max_frames = std::max(1LL, span.max_frames);
        }
        const int slot = reads.begin();
        std::vector<Fingerprints> got = read_frames(
            side, spans, width, height, enough, [&reads, slot](double share) { reads.at(slot, share); }, token);
        reads.at(slot, 1.0);
        token.throw_if_cancelled();
        const std::lock_guard lock(ends_mutex);
        for (const Fingerprints& prints : got) {
            if (prints.reached_end && prints.count() > 0) {
                std::optional<long long>& end = side == AlignSide::reference ? reference_end : test_end;
                end = std::max(end.value_or(0), prints.end());
            }
        }
        return got;
    };
    const auto read = [&](const CancelToken& token, AlignSide side, long long first, long long max_frames, int width,
                          int height, const std::function<bool(const Fingerprints&)>& enough) {
        return read_spans(token, side, {{first, max_frames}}, width, height, enough).front();
    };
    // The reference's frames a test window [t0, t1) is looked for in, around `center`, `range` either way.
    const auto reference_span = [](long long t0, long long t1, long long center, long long range) {
        const long long first = std::max(0LL, t0 - center - range);
        return FrameSpan{first, std::max(1LL, t1 - center + range - first)};
    };
    const auto match_in = [&](const std::string& place, const Fingerprints& block, long long t0, long long t1,
                              const Fingerprints& reference, long long center, long long range) {
        WindowMatch match = match_window(block, t0, t1, reference, center - range, center + range, options);
        match.place = place;
        return match;
    };
    const auto match_at = [&](const std::string& place, const Fingerprints& block, long long t0, long long t1,
                              long long center, long long range) {
        const FrameSpan span = reference_span(t0, t1, center, range);
        const Fingerprints reference = read(cancel, AlignSide::reference, span.first, span.max_frames, w, h, nullptr);
        return match_in(place, block, t0, t1, reference, center, range);
    };

    // The start: past black and stills to content, then a window.
    const auto start_chain = [&] {
        std::optional<long long> found;
        const Fingerprints block = read(cancel, AlignSide::test, 0, skip + window, w, h, [&](const Fingerprints& so_far) {
            if (so_far.count() % run != 0) {  // once a second of frames: each look prepares the block again
                return false;
            }
            found = content_start(so_far, run, options);
            return found && so_far.end() >= *found + window;
        });
        if (!found) {
            found = content_start(block, run, options);
        }
        const long long t0 = found.value_or(0);
        const long long t1 = std::min(t0 + window, block.end());
        return match_at("start", block, t0, t1, 0, reach);
    };
    // The end (back past black and stills from the shorter length's end), and the middle windows, each video
    // read once for all of them: a video read from its start for want of a seek is decoded once.
    std::vector<WindowMatch> interior;
    // Its own token: where the start chain fails, its reads are ended, not waited for to the end.
    CancelToken end_cancel = cancel.child();
    const auto end_chain = [&] {
        // Bounded: an estimate far too short does not read the rest of a film into memory; a test longer
        // than the reference is read to the reference's length, where the two have pictures in common.
        const long long end_reach = 4 * (window + skip);
        long long first = std::max(0LL, shorter - window - skip);
        const long long end_frames = test_frames > shorter ? std::max(1LL, shorter - first) : end_reach;
        std::vector<FrameSpan> spans{{first, end_frames}};
        std::vector<std::pair<std::string, long long>> middles;
        for (const double share : options.interior_probes) {
            const long long t0 = std::llround(share * static_cast<double>(shorter));
            if (t0 + window <= shorter) {
                middles.emplace_back(format_fixed(share * 100, 0) + "% (middle)", t0);
                spans.push_back({t0, window});
            }
        }
        std::vector<Fingerprints> blocks = read_spans(end_cancel, AlignSide::test, spans, w, h, nullptr);
        if (blocks.front().count() < window && first > 0) {  // the estimate was long: from further back
            reads.plan_more(1);
            first = std::max(0LL, first - window - skip);
            blocks.front() = read(end_cancel, AlignSide::test, first,
                                  test_frames > shorter ? shorter - first : end_reach, w, h, nullptr);
        }
        const Fingerprints& block = blocks.front();
        const long long t1 = content_end(block, run, options).value_or(block.end());
        const long long t0 = std::max(block.first, t1 - window);
        std::vector<FrameSpan> wanted{reference_span(t0, t1, 0, reach)};
        for (std::size_t i = 1; i < blocks.size(); ++i) {
            wanted.push_back(reference_span(blocks[i].first, blocks[i].end(), 0, reach));
        }
        const std::vector<Fingerprints> references = read_spans(end_cancel, AlignSide::reference, wanted, w, h, nullptr);
        for (std::size_t i = 1; i < blocks.size(); ++i) {
            interior.push_back(match_in(middles[i - 1].first, blocks[i], blocks[i].first, blocks[i].end(),
                                        references[i], 0, reach));
        }
        return match_in("end", block, t0, t1, references.front(), 0, reach);
    };
    tell("Looking for the test video's start and end in the reference (" + format_fixed(options.window_seconds, 0) +
         " s windows, offsets up to " + format_fixed(options.max_offset_seconds, 0) + " s either way)");
    std::future<WindowMatch> end_future = std::async(std::launch::async, end_chain);
    WindowMatch start;
    try {
        start = start_chain();
    } catch (...) {
        end_cancel.cancel();  // its FFmpeg ended: an error here is not waited out for the end's reads
        try {
            static_cast<void>(end_future.get());
        } catch (...) {
        }
        throw;
    }
    WindowMatch end = end_future.get();
    alignment.windows = {start, end};
    const auto describe = [&](const WindowMatch& match) {
        return match.place + " (test " + time_text(match.test_first, fps) + "): " +
               std::string(verdict_word(match.verdict)) + ", offset " + signed_frames(match.offset) + ", score " +
               format_fixed(match.score, 3) + " against " + format_fixed(match.runner_up, 3) + " at " +
               signed_frames(match.runner_up_offset);
    };
    tell(describe(start));
    tell(describe(end));

    const long long shorter_now = std::min(reference_end.value_or(reference_frames), test_end.value_or(test_frames));
    // Further windows, by a share of the running time, for an end that is not trusted, whatever the
    // other end found: credits, logos or black at both ends say nothing, while the middle does.
    const auto probe = [&](const std::string& place, double share, long long center) {
        reads.plan_more(2);
        const long long t0 = std::llround(share * static_cast<double>(shorter_now));
        const Fingerprints block = read(cancel, AlignSide::test, t0, window, w, h, nullptr);
        WindowMatch match = match_at(place, block, block.first, block.end(), center, reach);
        alignment.windows.push_back(match);
        tell(describe(match));
        return match;
    };
    std::optional<WindowMatch> start_found = trusted(start) ? std::optional(start) : std::nullopt;
    std::optional<WindowMatch> end_found = trusted(end) ? std::optional(end) : std::nullopt;
    if (!start_found) {
        for (const double share : options.start_probes) {
            const WindowMatch match = probe(format_fixed(share * 100, 0) + "%", share,
                                            end_found ? end_found->offset : 0);
            if (trusted(match)) {
                start_found = match;
                break;
            }
        }
    }
    if (!end_found) {
        for (const double share : options.end_probes) {
            const WindowMatch match = probe(format_fixed(share * 100, 0) + "%", share,
                                            start_found ? start_found->offset : 0);
            if (trusted(match)) {
                end_found = match;
                break;
            }
        }
    }
    // The middle windows, in order, once the ends are known: where both ends agree, a middle one trusted at
    // another offset is where the two part (frames dropped, then as many added back).
    for (const WindowMatch& match : interior) {
        alignment.windows.push_back(match);
        tell(describe(match));
    }
    std::optional<WindowMatch> apart;  // the first middle window trusted at another offset than the ends'
    if (start_found && end_found && start_found->offset == end_found->offset) {
        for (const WindowMatch& match : interior) {
            if (trusted(match) && match.offset != start_found->offset) {
                apart = match;
                break;
            }
        }
    }

    alignment.reference_frames = reference_end.value_or(reference_frames);
    alignment.test_frames = test_end.value_or(test_frames);
    alignment.reference_counted = reference_end.has_value();
    alignment.test_counted = test_end.has_value();

    // Where the offset changes: windows between the last place in step and the first out of it, halving.
    std::optional<WindowMatch> left;
    std::optional<WindowMatch> right;
    if (start_found && apart) {
        left = start_found;
        for (const WindowMatch& match : interior) {  // the last middle window before it still in step
            if (match.test_first < apart->test_first && trusted(match) && match.offset == start_found->offset) {
                left = match;
            }
        }
        right = apart;
    } else if (start_found && end_found && start_found->offset != end_found->offset) {
        left = start_found;
        right = end_found;
    }
    if (left && right) {
        // The change is after `low` (a window there still had the left offset) and before `high_end` (the
        // end of a window at the right one).
        long long low = left->test_first;
        long long high = right->test_first;
        long long high_end = right->test_end;
        const long long center = (left->offset + right->offset) / 2;
        const long long range = std::llabs(left->offset - right->offset) / 2 + run;
        const long long short_window = std::max(run, window / 2);
        for (int i = 0; i < options.drift_probes && high - low > 2 * short_window; ++i) {
            reads.plan_more(2);
            const long long middle = (low + high) / 2;
            const Fingerprints block = read(cancel, AlignSide::test, middle, short_window, w, h, nullptr);
            WindowMatch match =
                match_at("drift " + time_text(middle, fps), block, block.first, block.end(), center, range);
            alignment.windows.push_back(match);
            tell(describe(match));
            if (trusted(match) && match.offset == left->offset) {
                low = middle;
            } else if (trusted(match) && match.offset == right->offset) {
                high = middle;
                high_end = match.test_end;
            } else {
                break;  // a third offset, or nothing sure: as far as it goes
            }
        }
        alignment.drift_between = std::pair(low, high_end);
    }

    // The PSNR at each offset found, and beside it: each video's frames read once for all the checks.
    std::vector<WindowMatch> to_confirm;
    const auto confirming = [&to_confirm](const std::optional<WindowMatch>& match) {
        if (match && std::ranges::none_of(to_confirm, [&match](const WindowMatch& other) {
                return other.offset == match->offset && other.test_first == match->test_first;
            })) {
            to_confirm.push_back(*match);
        }
    };
    confirming(start_found);
    confirming(end_found);
    confirming(apart);
    bool confirmed = true;
    bool apart_confirmed = false;
    if (!to_confirm.empty()) {
        const long long frames = options.confirm_frames;
        std::vector<FrameSpan> test_spans;
        std::vector<FrameSpan> reference_spans;
        for (const WindowMatch& match : to_confirm) {
            test_spans.push_back({match.confirm_first, frames});
            reference_spans.push_back({match.confirm_first - match.offset - 1, frames + 2});
        }
        const std::vector<Fingerprints> tests = read_spans(cancel, AlignSide::test, test_spans, confirm_width,
                                                           confirm_height, nullptr);
        const std::vector<Fingerprints> references = read_spans(cancel, AlignSide::reference, reference_spans,
                                                                confirm_width, confirm_height, nullptr);
        for (std::size_t i = 0; i < to_confirm.size(); ++i) {
            const WindowMatch& match = to_confirm[i];
            AlignmentCheck check;
            check.place = match.place;
            check.offset = match.offset;
            check.test_first = match.confirm_first;
            check.frames = tests[i].count();
            check.psnr = luma_psnr(tests[i], references[i], check.test_first, frames, match.offset).value_or(0.0);
            check.psnr_before = luma_psnr(tests[i], references[i], check.test_first, frames, match.offset - 1);
            check.psnr_after = luma_psnr(tests[i], references[i], check.test_first, frames, match.offset + 1);
            const double beside = std::max(check.psnr_before.value_or(0.0), check.psnr_after.value_or(0.0));
            check.passed = check.psnr >= options.confirm_psnr && check.psnr >= beside + options.confirm_peak;
            tell("Confirmed at " + match.place + ": PSNR " + format_fixed(check.psnr, 2) + " dB at " +
                 signed_frames(match.offset) + " (" +
                 (check.psnr_before ? format_fixed(*check.psnr_before, 2) : std::string("-")) + " at -1, " +
                 (check.psnr_after ? format_fixed(*check.psnr_after, 2) : std::string("-")) + " at +1)" +
                 (check.passed ? "" : ": not confirmed"));
            alignment.checks.push_back(check);
            if (apart && match.place == apart->place && match.test_first == apart->test_first) {
                apart_confirmed = check.passed;
            } else {
                confirmed = confirmed && check.passed;
            }
        }
    }

    const bool any_hope = std::ranges::any_of(alignment.windows, [](const WindowMatch& match) {
        return match.verdict == WindowMatch::Verdict::trusted || match.verdict == WindowMatch::Verdict::ambiguous ||
               match.verdict == WindowMatch::Verdict::no_content;
    });
    if (start_found && end_found && confirmed && apart && apart_confirmed) {
        // In step at both ends, out of step in the middle.
        alignment.outcome = Alignment::Outcome::drift;
        alignment.offset = left->offset;
        alignment.end_offset = apart->offset;
    } else if (start_found && end_found && confirmed && !apart) {
        alignment.offset = start_found->offset;
        if (start_found->offset == end_found->offset) {
            alignment.outcome = start_found->offset == 0 ? Alignment::Outcome::aligned : Alignment::Outcome::offset;
        } else {
            alignment.outcome = Alignment::Outcome::drift;
            alignment.end_offset = end_found->offset;
        }
    } else if (any_hope) {
        // Nothing sure, or a middle window at another offset that its check did not confirm.
        alignment.outcome = Alignment::Outcome::uncertain;
        if (const WindowMatch* found = start_found ? &*start_found : end_found ? &*end_found : nullptr) {
            alignment.offset = found->offset;
        }
    } else {
        alignment.outcome = Alignment::Outcome::no_match;
    }
    if (common_length_safe(alignment)) {
        alignment.common_frames = std::max(0LL, std::min(alignment.reference_frames, alignment.test_frames));
    } else if (const std::optional<AlignmentLeads> leads = alignment_leads(alignment)) {
        alignment.common_frames = std::max(
            0LL, std::min(alignment.reference_frames - leads->source, alignment.test_frames - leads->test));
    }
    tell(alignment_message(alignment));
    alignment.seconds = seconds_since(began);
    reads.done();
    return alignment;
}

// ------------------------------------------------------------ FFmpeg

namespace {

constexpr long long to_the_end = std::numeric_limits<long long>::max();

// [first, end) of a run of frames; `end` to_the_end: to the video's end.
struct FrameRun {
    long long first = 0;
    long long end = to_the_end;
    long long length() const { return end == to_the_end ? to_the_end : end - first; }
};

// One FFmpeg process handing over the frames of `runs` (in order, apart) of `info`, as Fingerprints each:
// from `seek` (one run alone, proved: its pictures kept by their timestamps), else from the start, the frames
// between the runs dropped by number. A process that ends with an error has not reached the video's end.
std::vector<Fingerprints> read_runs(const std::string& ffmpeg, const VideoInfo& info,
                                    const std::optional<CropBox>& crop, const std::vector<FrameRun>& runs,
                                    const std::optional<RangeSeek>& seek,
                                    int width, int height, const std::function<bool(const Fingerprints&)>& enough,
                                    const std::function<void(double)>& progress, const CancelToken& cancel) {
    std::string filters;
    long long wanted = 0;  // the frames handed over, to_the_end where a run is
    for (const FrameRun& run : runs) {
        wanted = run.end == to_the_end || wanted == to_the_end ? to_the_end : wanted + run.length();
    }
    if (seek) {
        FrameRange range;
        range.start = range.decode_start = runs.front().first;
        filters += *range_trim_filter(range, seek) + ",";
    } else if (runs.size() > 1 || runs.front().first > 0) {
        std::string select;
        for (const FrameRun& run : runs) {
            select += (select.empty() ? "" : "+") +
                      (run.end == to_the_end ? "gte(n\\," + std::to_string(run.first) + ")"
                                             : "between(n\\," + std::to_string(run.first) + "\\," +
                                                   std::to_string(run.end - 1) + ")");
        }
        filters += "select='" + select + "',";
    }
    if (crop && !crop->is_noop(info.width, info.height)) {
        filters += crop->as_filter() + ",";
    }
    filters += "scale=" + std::to_string(width) + ":" + std::to_string(height) + ":flags=area,format=gray";
    std::vector<std::string> command = ffmpeg_command_start(ffmpeg, {"-loglevel", "error"});
    const std::vector<std::string> input = with_seek({as_stored}, seek);
    command.insert(command.end(), input.begin(), input.end());
    command.insert(command.end(), {"-i", input_path(info.path), "-map", "0:" + std::string(video_stream), "-an",
                                   "-sn", "-dn", "-vf", filters});
    if (wanted != to_the_end) {
        command.insert(command.end(), {"-frames:v", std::to_string(wanted)});
    }
    // Every decoded picture once: FFmpeg would otherwise fill gaps in the timestamps with copies.
    command.insert(command.end(), {"-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", "gray", "-"});
    logger.info("Alignment (" + std::string(seek ? "from a proved seek" : "from the start") +
                "): " + python_list2cmdline(command));
    std::vector<Fingerprints> got(runs.size());
    for (std::size_t i = 0; i < runs.size(); ++i) {
        got[i].width = width;
        got[i].height = height;
        got[i].first = runs[i].first;
    }
    // What the process decodes, for its progress: from the start up to the last run's end.
    const long long last = runs.back().end == to_the_end ? info.estimated_frame_count() : runs.back().end;
    const long long total = std::max(1LL, seek ? (wanted == to_the_end ? last - runs.front().first : wanted) : last);
    const auto frame_bytes = static_cast<std::size_t>(width) * static_cast<std::size_t>(height);
    platform::ChildProcess process = platform::ChildProcess::start(command);
    bool stopped = false;
    std::size_t at = 0;  // the run being filled
    long long handed = 0;
    {
        const CancelToken::Attached attached = cancel.attach(process);
        std::vector<std::uint8_t> frame(frame_bytes);
        long long told = 0;
        while (at < runs.size()) {
            if (got[at].count() >= runs[at].length()) {
                ++at;
                continue;
            }
            if (process.read_full(frame.data(), frame_bytes) < frame_bytes) {
                break;
            }
            got[at].luma.insert(got[at].luma.end(), frame.begin(), frame.end());
            ++handed;
            if (enough && runs.size() == 1 && enough(got[at])) {
                stopped = true;
                process.terminate();
                break;
            }
            if (progress && handed - told >= 24) {
                told = handed;
                // From the start, the frames before each run are decoded too: the share is of the frames up
                // to the one just handed over.
                const long long done = seek ? handed : got[at].end();
                progress(std::min(1.0, static_cast<double>(done) / static_cast<double>(total)));
            }
        }
        const int code = stopped ? (process.wait_untold(), 0) : process.wait();
        cancel.throw_if_cancelled();
        if (code != 0 && handed == 0) {
            throw std::runtime_error("FFmpeg could not decode " + platform::path_text(info.path.filename()) + ": " +
                                     std::string(python_strip(process.standard_error())));
        }
        if (code != 0) {
            // Ended by an error partway: what was read stands, but it is not the video's end.
            logger.warning("Alignment: FFmpeg ended with an error after " + std::to_string(handed) +
                           " frames of " + platform::path_text(info.path.filename()) + ": " +
                           std::string(python_strip(process.standard_error())));
            return got;
        }
    }
    if (!stopped) {
        for (std::size_t i = 0; i < runs.size(); ++i) {
            got[i].reached_end = got[i].count() < runs[i].length();
        }
    }
    return got;
}

}  // namespace

FingerprintSpansReader ffmpeg_fingerprints(const std::string& ffmpeg, const std::string& ffprobe,
                                           const VideoInfo& reference, const VideoInfo& test,
                                           const std::optional<CropBox>& reference_crop,
                                           const std::optional<CropBox>& test_crop) {
    return [=](AlignSide side, const std::vector<FrameSpan>& spans, int width, int height,
               const std::function<bool(const Fingerprints&)>& enough, const std::function<void(double)>& progress,
               const CancelToken& cancel) {
        const VideoInfo& info = side == AlignSide::reference ? reference : test;
        const std::optional<CropBox>& crop = side == AlignSide::reference ? reference_crop : test_crop;
        if (info.is_raw_stream()) {
            throw std::runtime_error("a raw stream's frames cannot be lined up by content");
        }
        // The runs asked for, put together where they meet or overlap.
        std::vector<FrameRun> asked;
        for (const FrameSpan& span : spans) {
            const long long first = std::max(0LL, span.first);
            asked.push_back({first, span.max_frames >= to_the_end - first ? to_the_end : first + span.max_frames});
        }
        std::vector<FrameRun> merged = asked;
        std::ranges::sort(merged, {}, &FrameRun::first);
        std::vector<FrameRun> runs;
        for (const FrameRun& run : merged) {
            if (!runs.empty() && run.first <= runs.back().end) {
                runs.back().end = std::max(runs.back().end, run.end);
            } else {
                runs.push_back(run);
            }
        }
        // Each run read from a seek where the file proves its pictures' numbers, as a ranged run reads;
        // the others in one pass from the start.
        std::vector<Fingerprints> read(runs.size());
        std::vector<std::size_t> from_start;
        std::vector<std::pair<std::size_t, RangeSeek>> sought;
        for (std::size_t i = 0; i < runs.size(); ++i) {
            std::optional<RangeSeek> seek =
                runs[i].first > 0 ? ffmpeg_range_seek(info, runs[i].first, ffmpeg, ffprobe, cancel) : std::nullopt;
            if (seek) {
                sought.emplace_back(i, *seek);
            } else {
                from_start.push_back(i);
            }
        }
        const double passes = static_cast<double>(sought.size() + (from_start.empty() ? 0 : 1));
        double pass = 0;
        const auto part = [&](double share) {
            if (progress) {
                progress((pass + share) / passes);
            }
        };
        for (const auto& [i, seek] : sought) {
            read[i] = read_runs(ffmpeg, info, crop, {runs[i]}, seek, width, height,
                                spans.size() == 1 ? enough : nullptr, part, cancel)
                          .front();
            ++pass;
        }
        if (!from_start.empty()) {
            std::vector<FrameRun> together;
            for (const std::size_t i : from_start) {
                together.push_back(runs[i]);
            }
            std::vector<Fingerprints> got = read_runs(ffmpeg, info, crop, together, std::nullopt, width, height,
                                                      spans.size() == 1 ? enough : nullptr, part, cancel);
            for (std::size_t k = 0; k < from_start.size(); ++k) {
                read[from_start[k]] = std::move(got[k]);
            }
        }
        // Each span asked for, cut from the run that holds it.
        std::vector<Fingerprints> answers;
        const auto bytes = static_cast<long long>(width) * height;
        for (const FrameRun& want : asked) {
            Fingerprints answer;
            answer.width = width;
            answer.height = height;
            answer.first = want.first;
            for (std::size_t i = 0; i < runs.size(); ++i) {
                if (want.first < runs[i].first || want.first >= runs[i].end) {
                    continue;
                }
                const Fingerprints& whole = read[i];
                const long long from = std::min(want.first, whole.end());
                const long long to = std::min(want.end, whole.end());
                answer.luma.assign(whole.luma.begin() + (from - whole.first) * bytes,
                                   whole.luma.begin() + (to - whole.first) * bytes);
                answer.reached_end = whole.reached_end && want.end > whole.end();
                break;
            }
            answers.push_back(std::move(answer));
        }
        return answers;
    };
}

Alignment align_pair(const std::string& ffmpeg, const std::string& ffprobe, const VideoInfo& reference,
                     const VideoInfo& test, const std::optional<CropBox>& reference_crop,
                     const std::optional<CropBox>& test_crop, const AlignmentOptions& options,
                     const CancelToken& cancel, const std::function<void(const std::string&)>& say,
                     const std::function<void(double)>& progress) {
    const double fps = reference.fps > 0 ? reference.fps : test.fps;
    if (fps <= 0) {
        throw std::runtime_error("the videos' frame rate is not known");
    }
    // The confirming PSNR at the test's picture shape, at most confirm_width wide.
    int width = test_crop ? test_crop->w : test.frame_size().first;
    int height = test_crop ? test_crop->h : test.frame_size().second;
    if (width > options.confirm_width) {
        height = static_cast<int>(std::lround(static_cast<double>(height) * options.confirm_width / width));
        width = options.confirm_width;
    }
    width = std::max(16, width / 2 * 2);
    height = std::max(16, height / 2 * 2);
    return align_with(ffmpeg_fingerprints(ffmpeg, ffprobe, reference, test, reference_crop, test_crop), fps,
                      reference.estimated_frame_count(), test.estimated_frame_count(), width, height, options, cancel,
                      say, progress);
}

// ------------------------------------------------------------ JSON

nlohmann::ordered_json alignment_json(const Alignment& alignment) {
    using Json = nlohmann::ordered_json;
    const auto rounded = [](double value, int decimals) {
        const double scale = std::pow(10.0, decimals);
        return std::round(value * scale) / scale;
    };
    Json windows = Json::array();
    for (const WindowMatch& match : alignment.windows) {
        windows.push_back(Json{{"place", match.place},
                               {"test_frames", Json::array({match.test_first, match.test_end})},
                               {"reference_frames", Json::array({match.reference_first, match.reference_end})},
                               {"offsets", Json::array({match.offset_min, match.offset_max})},
                               {"verdict", verdict_word(match.verdict)},
                               {"offset", match.offset},
                               {"score", rounded(match.score, 4)},
                               {"spatial", rounded(match.spatial, 4)},
                               {"temporal", rounded(match.temporal, 4)},
                               {"runner_up", rounded(match.runner_up, 4)},
                               {"runner_up_offset", match.runner_up_offset},
                               {"neighbour", rounded(match.neighbour, 4)},
                               {"overlap", match.overlap},
                               {"content_share", rounded(match.content_share, 3)}});
    }
    Json checks = Json::array();
    for (const AlignmentCheck& check : alignment.checks) {
        const auto optional = [&rounded](const std::optional<double>& value) {
            return value ? Json(rounded(*value, 3)) : Json(nullptr);
        };
        checks.push_back(Json{{"place", check.place},
                              {"offset", check.offset},
                              {"test_first", check.test_first},
                              {"frames", check.frames},
                              {"psnr_y", rounded(check.psnr, 3)},
                              {"psnr_y_offset_minus_1", optional(check.psnr_before)},
                              {"psnr_y_offset_plus_1", optional(check.psnr_after)},
                              {"passed", check.passed}});
    }
    return Json{{"outcome", outcome_word(alignment.outcome)},
                {"message", alignment_message(alignment)},
                {"common_length_safe", common_length_safe(alignment)},
                {"offset", alignment.offset},
                {"end_offset", alignment.end_offset ? Json(*alignment.end_offset) : Json(nullptr)},
                {"drift_between_test_frames",
                 alignment.drift_between
                     ? Json::array({alignment.drift_between->first, alignment.drift_between->second})
                     : Json(nullptr)},
                {"fps", alignment.fps},
                {"reference_frames", alignment.reference_frames},
                {"reference_frames_counted", alignment.reference_counted},
                {"test_frames", alignment.test_frames},
                {"test_frames_counted", alignment.test_counted},
                {"common_frames", alignment.common_frames},
                {"windows", windows},
                {"checks", checks},
                {"seconds", rounded(alignment.seconds, 3)}};
}

std::optional<Alignment> alignment_from_json(const nlohmann::json& json) {
    if (!json.is_object()) {
        return std::nullopt;
    }
    try {
        Alignment alignment;
        const std::string outcome = json.at("outcome").get<std::string>();
        bool known = false;
        for (const Alignment::Outcome each :
             {Alignment::Outcome::aligned, Alignment::Outcome::offset, Alignment::Outcome::drift,
              Alignment::Outcome::uncertain, Alignment::Outcome::no_match}) {
            if (outcome_word(each) == outcome) {
                alignment.outcome = each;
                known = true;
            }
        }
        if (!known) {
            return std::nullopt;
        }
        alignment.offset = json.at("offset").get<long long>();
        if (!json.at("end_offset").is_null()) {
            alignment.end_offset = json.at("end_offset").get<long long>();
        }
        if (const nlohmann::json& between = json.at("drift_between_test_frames"); between.is_array()) {
            alignment.drift_between = std::pair(between.at(0).get<long long>(), between.at(1).get<long long>());
        }
        alignment.fps = json.at("fps").get<double>();
        alignment.reference_frames = json.at("reference_frames").get<long long>();
        alignment.reference_counted = json.at("reference_frames_counted").get<bool>();
        alignment.test_frames = json.at("test_frames").get<long long>();
        alignment.test_counted = json.at("test_frames_counted").get<bool>();
        alignment.common_frames = json.at("common_frames").get<long long>();
        for (const nlohmann::json& item : json.at("windows")) {
            WindowMatch match;
            match.place = item.at("place").get<std::string>();
            match.test_first = item.at("test_frames").at(0).get<long long>();
            match.test_end = item.at("test_frames").at(1).get<long long>();
            match.reference_first = item.at("reference_frames").at(0).get<long long>();
            match.reference_end = item.at("reference_frames").at(1).get<long long>();
            match.offset_min = item.at("offsets").at(0).get<long long>();
            match.offset_max = item.at("offsets").at(1).get<long long>();
            const std::string verdict = item.at("verdict").get<std::string>();
            match.verdict = WindowMatch::Verdict::no_match;
            for (const WindowMatch::Verdict each : {WindowMatch::Verdict::trusted, WindowMatch::Verdict::ambiguous,
                                                    WindowMatch::Verdict::no_content}) {
                if (verdict_word(each) == verdict) {
                    match.verdict = each;
                }
            }
            match.offset = item.at("offset").get<long long>();
            match.score = item.at("score").get<double>();
            match.spatial = item.at("spatial").get<double>();
            match.temporal = item.at("temporal").get<double>();
            match.runner_up = item.at("runner_up").get<double>();
            match.runner_up_offset = item.at("runner_up_offset").get<long long>();
            match.neighbour = item.at("neighbour").get<double>();
            match.overlap = item.at("overlap").get<long long>();
            match.content_share = item.at("content_share").get<double>();
            alignment.windows.push_back(match);
        }
        for (const nlohmann::json& item : json.at("checks")) {
            AlignmentCheck check;
            check.place = item.at("place").get<std::string>();
            check.offset = item.at("offset").get<long long>();
            check.test_first = item.at("test_first").get<long long>();
            check.frames = item.at("frames").get<long long>();
            check.psnr = item.at("psnr_y").get<double>();
            if (!item.at("psnr_y_offset_minus_1").is_null()) {
                check.psnr_before = item.at("psnr_y_offset_minus_1").get<double>();
            }
            if (!item.at("psnr_y_offset_plus_1").is_null()) {
                check.psnr_after = item.at("psnr_y_offset_plus_1").get<double>();
            }
            check.passed = item.at("passed").get<bool>();
            alignment.checks.push_back(check);
        }
        return alignment;
    } catch (const nlohmann::json::exception&) {
        return std::nullopt;
    }
}

// ------------------------------------------------------------ the saved result

std::string alignment_key(const std::string& reference_hash, const std::string& test_hash, const CropChoice& crops,
                          const AlignmentOptions& options) {
    // Everything that changes what an alignment finds: the files' content, how they are cut, the rules
    // and their thresholds.
    std::ostringstream text;
    const auto edges = [&text](const CropEdges& edge) {
        text << edge.top << "," << edge.bottom << "," << edge.left << "," << edge.right << ";";
    };
    text << "alignment-" << alignment_rules_version << "|" << reference_hash << "|" << test_hash << "|"
         << static_cast<int>(crops.mode) << ";";
    edges(crops.source);
    edges(crops.test);
    text << format_fixed(options.window_seconds, 3) << "|" << format_fixed(options.max_offset_seconds, 3) << "|"
         << format_fixed(options.skip_seconds, 3) << "|" << options.fingerprint_width << "x"
         << options.fingerprint_height << "|";
    for (const double share : options.start_probes) {
        text << format_fixed(share, 4) << ",";
    }
    text << "|";
    for (const double share : options.end_probes) {
        text << format_fixed(share, 4) << ",";
    }
    text << "|";
    for (const double share : options.interior_probes) {
        text << format_fixed(share, 4) << ",";
    }
    text << "|" << options.drift_probes << "|" << options.confirm_frames << "|" << options.confirm_width << "|"
         << format_fixed(options.good, 4) << "|" << format_fixed(options.margin, 4) << "|"
         << format_fixed(options.promising, 4) << "|" << options.far_frames << "|" << format_fixed(options.detail, 4)
         << "|" << format_fixed(options.motion, 4) << "|" << format_fixed(options.confirm_psnr, 4) << "|"
         << format_fixed(options.confirm_peak, 4);
    const std::string bytes = text.str();
    Sha256 hash;
    hash.update(bytes.data(), bytes.size());
    return hash.hexdigest();
}

std::filesystem::path alignment_store_folder(const std::filesystem::path& base) { return base / "alignment"; }

std::optional<Alignment> load_saved_alignment(const std::filesystem::path& base, const std::string& key) {
    if (key.empty()) {
        return std::nullopt;
    }
    std::ifstream file(alignment_store_folder(base) / (key + ".json"), std::ios::binary);
    if (!file) {
        return std::nullopt;
    }
    const nlohmann::json document = nlohmann::json::parse(file, nullptr, false);
    if (!document.is_object() || document.value("format", "") != "alignment-1" || !document.contains("alignment")) {
        return std::nullopt;
    }
    std::optional<Alignment> alignment = alignment_from_json(document.at("alignment"));
    if (alignment) {
        alignment->seconds = 0;  // read, not found now
    }
    return alignment;
}

void save_alignment(const std::filesystem::path& base, const std::string& key, const Alignment& alignment) {
    const nlohmann::ordered_json document{{"format", "alignment-1"},
                                          {"rules", alignment_rules_version},
                                          {"alignment", alignment_json(alignment)}};
    write_file_whole(alignment_store_folder(base) / (key + ".json"), python_json_dumps(document) + "\n");
}

}  // namespace vml
