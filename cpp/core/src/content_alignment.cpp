#include "vml/content_alignment.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <deque>
#include <cmath>
#include <fstream>
#include <future>
#include <limits>
#include <memory>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <thread>

#include "vml/app_log.h"
#include "vml/ffmpeg_log.h"
#include "vml/ffmpeg_tools.h"
#include "vml/frame_range.h"
#include "vml/frame_sync.h"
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

// Frames [first, end) of `whole`, as a read of them alone hands them over: the frames, whether the video ended
// before `end`, and stopped where `enough` says (asked after each frame, as the readers ask it; not the video's
// end then). Nothing where `whole` does not hold them: they start before it or past its end, or go on past an
// end it did not reach.
std::optional<Fingerprints> cut_frames(const Fingerprints& whole, long long first, long long end,
                                       const std::function<bool(const Fingerprints&)>& enough = nullptr) {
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
    if (!common_length_safe(alignment) || alignment.head_frames > 0 || alignment.tail_frames > 0) {
        return std::nullopt;  // a part left out: the leads' range (aligned_range)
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
    return ComparedRange{0, end, RangeUnit::frames};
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
    // From the leads, or past an opening left out: the test's frame `first`, the reference's beside it.
    const long long first = std::max(leads->test, alignment.head_frames);
    const long long reference_first = first - leads->test + leads->source;
    const long long shorter = std::min(reference.estimated_frame_count() - reference_first,
                                       test.estimated_frame_count() - first - alignment.tail_frames);
    const long long found =
        alignment.common_frames > 0
            ? alignment.common_frames
            : std::min(alignment.reference_frames - reference_first, alignment.test_frames - first);
    // Never past the frames found: a run expects every frame of its range. The range counts the
    // reference's frames (frame_range.h).
    const long long common = std::min(found, shorter);
    if (common <= 0) {
        return std::nullopt;
    }
    return ComparedRange{reference_first, reference_first + common, RangeUnit::frames};
}

bool part_of_reference(const Alignment& alignment) {
    return alignment.outcome == Alignment::Outcome::offset && alignment.offset < 0 && alignment.fps > 0 &&
           alignment.reference_frames - (alignment.test_frames - alignment.offset) > std::llround(alignment.fps);
}

bool compares_masters(const Alignment& alignment) {
    const bool lined_up =
        alignment.outcome == Alignment::Outcome::aligned || alignment.outcome == Alignment::Outcome::offset;
    const auto at_offset = [&alignment](const AlignmentCheck& check) { return check.offset == alignment.offset; };
    return lined_up && std::ranges::any_of(alignment.checks, [&](const AlignmentCheck& check) {
               return at_offset(check) && check.by_agreement;
           }) && std::ranges::none_of(alignment.checks, [&](const AlignmentCheck& check) {
               return at_offset(check) && check.passed && !check.by_agreement;
           });
}

std::string alignment_message(const Alignment& alignment) {
    // Times and numbers only in what changes, so that the window finds each sentence among its
    // translations (tr_message); the frames are in the JSON.
    const double fps = alignment.fps;
    const bool lined_up =
        alignment.outcome == Alignment::Outcome::aligned || alignment.outcome == Alignment::Outcome::offset;
    const std::string scored = format_hms(fps > 0 ? static_cast<double>(alignment.common_frames) / fps : 0.0, 3);
    // A part left out (another opening or ending): said first, the offset is in the leads.
    const std::optional<AlignmentLeads> leads = alignment_leads(alignment);
    const long long head_left = leads && alignment.head_frames > leads->test ? alignment.head_frames : 0;
    const long long tail_left = lined_up ? alignment.tail_frames : 0;
    // Another release with a part left out: both said, the part first.
    const std::string masters_said =
        compares_masters(alignment) ? " Its pictures differ more than an encode's would: another release, it "
                                      "seems, so the scores compare the two masters."
                                    : "";
    // A part's edge to a tenth of a second: half a second of other pictures is not "0:00:00".
    const auto tenths = [fps](long long frame) {
        return format_hms(fps > 0 ? static_cast<double>(frame) / fps : 0.0, 1);
    };
    if (lined_up && head_left > 0 && tail_left > 0) {
        return "Its opening, up to " + tenths(head_left) + ", and its ending, from " +
               tenths(alignment.test_frames - tail_left) +
               ", don't line up with the reference's and are left out; between them it lines up with the "
               "reference. The rest is scored: " + scored + "." + masters_said;
    }
    if (lined_up && head_left > 0) {
        return "Its opening, up to " + tenths(head_left) +
               ", doesn't line up with the reference's (another logo, or frames added or dropped) and is left "
               "out; after it, it lines up with the reference. The rest is scored: " + scored + "." + masters_said;
    }
    if (lined_up && tail_left > 0) {
        return "Its ending, from " + tenths(alignment.test_frames - tail_left) +
               ", doesn't line up with the reference's (another ending, or frames added or dropped) and is left "
               "out; before it, it lines up with the reference. The rest is scored: " + scored + "." + masters_said;
    }
    // Confirmed by the windows agreeing, below an encode's PSNR: two releases' masters, said plainly.
    if (lined_up && compares_masters(alignment)) {
        const std::string masters = "its pictures differ more than an encode's would: another release, it seems, "
                                    "so the scores compare the two masters. The common length is scored: " +
                                    scored + ".";
        if (alignment.offset > 0) {
            return "Starts " + seconds_text(alignment.offset, fps) +
                   " later than the reference and lines up after that, but " + masters;
        }
        if (alignment.offset < 0) {
            return "Starts " + seconds_text(alignment.offset, fps) +
                   " earlier than the reference and lines up after that, but " + masters;
        }
        return "Lines up with the reference from the start, but " + masters;
    }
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
            // A part of the reference (a sample cut from it): the reference goes on past the test's end too.
            if (part_of_reference(alignment)) {
                return "A part of the reference, from its " + format_hms(static_cast<double>(-alignment.offset) / fps, 3) +
                       " (frame " + std::to_string(-alignment.offset) + "): that part is scored: " + common + ".";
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

namespace {

std::size_t side_index(AlignSide side) { return side == AlignSide::reference ? 0 : 1; }

// A short video is read once, whole, the two side by side, and the windows' fingerprints are cut from it:
// their own reads decode much of it again and again (a 60 s 4K reference was decoded from its start twice
// on the Mac, 2026-12-07). Only as far as the windows reach: each video `reach` past the frames the two
// have in common (the look at the ending goes that far). A window beyond is read as before; so is a longer
// video. The frames are the same either way.
class WholeReads {
public:
    // Starts the read of each video whose `frames` (the reference's, the test's) are at most `limit`, each a slot
    // of `reads`.
    WholeReads(const FingerprintSpansReader& read_frames, const CancelToken& cancel, ReadProgress& reads, int width,
               int height, const std::array<long long, 2>& frames, long long limit)
        : read_frames_(read_frames), cancel_(cancel.child()), reads_(reads), width_(width), height_(height) {
        for (const AlignSide side : {AlignSide::reference, AlignSide::test}) {
            const std::size_t i = side_index(side);
            if (frames[i] <= limit) {
                reads_.plan_more(1);
                slots_[i] = reads_.begin();
                whole_[i] =
                    std::async(std::launch::async, &WholeReads::read_whole, this, side, frames[i], slots_[i]).share();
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
    std::optional<Fingerprints> read_whole(AlignSide side, long long frames, int progress_slot) {
        try {
            // A frame more than the length: a video of just that length is then seen to end there, and a
            // window going on past its end is cut from the read as well.
            std::vector<Fingerprints> got = read_frames_(
                side, {{0, frames + 1}}, width_, height_, nullptr,
                [this, progress_slot](double share) { reads_.at(progress_slot, share); }, cancel_);
            reads_.at(progress_slot, 1.0);
            return std::move(got.front());
        } catch (const std::exception& error) {
            reads_.at(progress_slot, 1.0);
            if (!cancel_.cancelled()) {
                logger.info(std::string("Alignment: the ") + (side == AlignSide::reference ? "reference" : "test") +
                            " video could not be read whole (" + error.what() + "); its windows are read one by one");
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

// One alignment (align_with): its inputs, what it derives from them, what it has found so far, and its steps.
class Aligner {
public:
    Aligner(const FingerprintSpansReader& read_frames, double fps, long long reference_frames, long long test_frames,
            int confirm_width, int confirm_height, const AlignmentOptions& options, const CancelToken& cancel,
            const std::function<void(const std::string&)>& say, const std::function<void(double)>& progress,
            long long center)
        : read_frames_(read_frames),
          fps_(fps),
          reference_frames_(reference_frames),
          test_frames_(test_frames),
          confirm_width_(confirm_width),
          confirm_height_(confirm_height),
          options_(options),
          cancel_(cancel),
          say_(say),
          center_(center),
          window_(frames_of(options.window_seconds)),
          reach_(frames_of(options.max_offset_seconds)),
          skip_(frames_of(options.skip_seconds)),
          second_(frames_of(1.0)),
          w_(options.fingerprint_width),
          h_(options.fingerprint_height),
          test_lo_(std::clamp(center, 0LL, std::max(0LL, test_frames - 1))),
          shorter_(std::max(test_lo_ + 1, std::min(test_frames, reference_frames + center))),
          reads_(progress, 6),
          whole_(read_frames, cancel, reads_, w_, h_,
                 {std::min(reference_frames, std::max(1LL, shorter_ - center + reach_)),
                  std::min(test_frames, shorter_ + reach_)},  // `shorter_` counts the test's frames
                 options.whole_read_seconds > 0 ? frames_of(options.whole_read_seconds) : 0) {
        alignment_.fps = fps;
    }
    Aligner(const Aligner&) = delete;
    Aligner& operator=(const Aligner&) = delete;

    Alignment run();

private:
    // The ends' windows trusted: the start's, or the first further one trusted instead, and the same for the end.
    struct Ends {
        std::optional<WindowMatch> start;
        std::optional<WindowMatch> end;
    };
    // Where the offset changes: the last window found in step (`left`) and the first out of it (`right`), and the
    // change's edges as halving found them: the first frame of the last window still at the left offset, and of
    // the first at the right one.
    struct Drift {
        std::optional<WindowMatch> left;
        std::optional<WindowMatch> right;
        long long change_after = 0;
        long long change_before = 0;
    };
    // Another opening or ending: the middle windows all trusted at one offset (the body's), and the start's (or the
    // end's) at another. The part before (after) the body is left out once it is found frame by frame, and the
    // rest, in step, is what the checks confirm and what is scored.
    struct Body {
        std::optional<long long> middle_offset;  // the middle windows' trusted offset, where they agree on one
        bool head_differs = false;
        bool tail_differs = false;
        bool part_differs = false;
        long long body_offset = 0;
        // The windows that agree on the body's offset are enough, and none trusted disagrees.
        bool agreement = false;
        long long first_middle = std::numeric_limits<long long>::max();  // the middle windows' first frames
        long long last_middle = std::numeric_limits<long long>::min();

        // A window of the part left out: trusted at another offset than the body's, before the middle (the
        // opening) or after it (the ending).
        bool in_part(const WindowMatch& match) const {
            return part_differs && match.offset != body_offset &&
                   ((head_differs && match.test_first < first_middle) ||
                    (tail_differs && match.test_first > last_middle));
        }
    };
    struct Confirmation {
        bool confirmed = false;        // the body's checks confirm its offset
        bool apart_confirmed = false;  // the check of the middle window apart passed
    };
    struct Edge {
        long long frame = 0;   // the first frame of the body (an opening's end), or the end of it (an ending's start)
        bool settled = false;  // the frames matched for `settle` frames after (before) it
    };

    long long frames_of(double seconds) const { return std::max(1LL, std::llround(seconds * fps_)); }
    void tell(const std::string& text) const;
    std::string describe(const WindowMatch& match) const;
    std::vector<Fingerprints> read_spans(const CancelToken& token, AlignSide side, std::vector<FrameSpan> spans,
                                         int width, int height, const std::function<bool(const Fingerprints&)>& enough);
    Fingerprints read(const CancelToken& token, AlignSide side, long long first, long long max_frames, int width,
                      int height, const std::function<bool(const Fingerprints&)>& enough);
    WindowMatch match_in(const std::string& place, const Fingerprints& block, long long t0, long long t1,
                         const Fingerprints& reference, long long center, long long range) const;
    WindowMatch match_at(const std::string& place, const Fingerprints& block, long long t0, long long t1,
                         long long center, long long range);
    WindowMatch start_chain();
    WindowMatch end_chain(const CancelToken& end_cancel);
    std::pair<WindowMatch, WindowMatch> find_ends();
    WindowMatch probe(const std::string& place, double share, long long center);
    Ends probe_ends(const WindowMatch& start, const WindowMatch& end);
    std::optional<WindowMatch> find_apart(const Ends& ends);
    Drift halve_drift(const Ends& ends, const std::optional<WindowMatch>& apart);
    Body find_body(const Ends& ends) const;
    Confirmation confirm(const Body& body, const Ends& ends, const std::optional<WindowMatch>& apart);
    bool middle_at_an_end(const Ends& ends) const;
    void drift_of_the_ends(const Ends& ends);
    void decide_outcome(const Ends& ends, const std::optional<WindowMatch>& apart, const Drift& drift, const Body& body,
                        const Confirmation& confirmation);
    std::pair<Fingerprints, Fingerprints> read_pair(long long first, long long count, long long offset);
    long long part_frames() const { return std::llround(options_.part_share * static_cast<double>(shorter_now_)); }
    long long least() const {
        return std::max(3LL, second_ / 2);
    }  // a run of mismatches: not a flash or damaged frames
    long long settle() const { return std::max(2 * second_, window_ / 2); }  // matching that long: the film, in step
    Edge opening(long long from, long long offset);
    Edge ending(long long to, long long offset);
    void trim_opening_ending(const Ends& ends, const Drift& drift, const Body& body);
    void count_common_frames();

    // The inputs
    const FingerprintSpansReader& read_frames_;
    const double fps_;
    const long long reference_frames_;
    const long long test_frames_;
    const int confirm_width_;
    const int confirm_height_;
    const AlignmentOptions& options_;
    const CancelToken& cancel_;
    const std::function<void(const std::string&)>& say_;
    const long long center_;
    const Clock::time_point began_ = Clock::now();

    // What it derives from them, in frames
    const long long window_;
    const long long reach_;
    const long long skip_;
    const long long second_;  // a second's frames
    const int w_;             // the fingerprints' size
    const int h_;
    // The windows are placed in the test's frames both videos have at `center` (test minus reference), as
    // estimated: from the test's frame `center` (0 for one that starts with the reference or later) to where
    // the shorter ends. A test running far past the reference's end is looked for where the reference has
    // pictures; a sample of the reference (center well below 0) all through.
    const long long test_lo_;
    const long long shorter_;
    // The same once the ends' reads have counted the videos' frames (find_ends).
    long long shorter_now_ = 0;

    // A read at each end of each video, one of the middle windows of each, and one of the PSNR checks'
    // frames of each: more are planned as they are needed. Declared before `whole_`, whose reads tell it their
    // progress until they end.
    ReadProgress reads_;
    WholeReads whole_;

    // Each video's end, where a read reached it with frames (a read starting past the end says only that
    // the end is before it); the furthest such. Written by the reads of both chains, under ends_mutex_.
    std::mutex ends_mutex_;
    std::optional<long long> reference_end_;
    std::optional<long long> test_end_;
    // The start chain's window's fingerprints (this thread): the first frames' pictures are checked one by one
    // once the offset is known (frame_states).
    Fingerprints start_test_;
    Fingerprints start_reference_;
    // Written by the end chain on its own thread, read once find_ends has waited for it: the end's read, kept as
    // the start's is, and the middle windows.
    Fingerprints end_test_;
    Fingerprints end_reference_;
    std::vector<WindowMatch> interior_;

    Alignment alignment_;  // as found so far (this thread)
};

void Aligner::tell(const std::string& text) const {
    if (say_) {
        say_(text);
    }
}

std::string Aligner::describe(const WindowMatch& match) const {
    return match.place + " (test " + time_text(match.test_first, fps_) +
           "): " + std::string(verdict_word(match.verdict)) + ", offset " + signed_frames(match.offset) + ", score " +
           format_fixed(match.score, 3) + " against " + format_fixed(match.runner_up, 3) + " at " +
           signed_frames(match.runner_up_offset);
}

// `token`: `cancel`, or the end chain's own (end_chain's `end_cancel`).
std::vector<Fingerprints> Aligner::read_spans(const CancelToken& token, AlignSide side, std::vector<FrameSpan> spans,
                                              int width, int height,
                                              const std::function<bool(const Fingerprints&)>& enough) {
    token.throw_if_cancelled();
    for (FrameSpan& span : spans) {
        span.first = std::max(0LL, span.first);
        span.max_frames = std::max(1LL, span.max_frames);
    }
    const int slot = reads_.begin();
    std::optional<std::vector<Fingerprints>> cut;
    const int leader = whole_.slot(side);
    if (width == w_ && height == h_ && leader >= 0) {
        reads_.follow(slot, leader);  // its frames come with the whole read's
        cut = whole_.cut(side, spans, enough);
        token.throw_if_cancelled();
    }
    std::vector<Fingerprints> got =
        cut ? std::move(*cut)
            : read_frames_(
                  side, spans, width, height, enough, [this, slot](double share) { reads_.at(slot, share); }, token);
    reads_.at(slot, 1.0);
    token.throw_if_cancelled();
    const std::lock_guard lock(ends_mutex_);
    for (const Fingerprints& prints : got) {
        if (prints.reached_end && prints.count() > 0) {
            std::optional<long long>& end = side == AlignSide::reference ? reference_end_ : test_end_;
            end = std::max(end.value_or(0), prints.end());
        }
    }
    return got;
}

Fingerprints Aligner::read(const CancelToken& token, AlignSide side, long long first, long long max_frames, int width,
                           int height, const std::function<bool(const Fingerprints&)>& enough) {
    return read_spans(token, side, {{first, max_frames}}, width, height, enough).front();
}

// The reference's frames a test window [t0, t1) is looked for in, around `center`, `range` either way.
FrameSpan reference_span(long long t0, long long t1, long long center, long long range) {
    const long long first = std::max(0LL, t0 - center - range);
    return FrameSpan{first, std::max(1LL, t1 - center + range - first)};
}

WindowMatch Aligner::match_in(const std::string& place, const Fingerprints& block, long long t0, long long t1,
                              const Fingerprints& reference, long long center, long long range) const {
    WindowMatch match = match_window(block, t0, t1, reference, center - range, center + range, options_);
    match.place = place;
    return match;
}

WindowMatch Aligner::match_at(const std::string& place, const Fingerprints& block, long long t0, long long t1,
                              long long center, long long range) {
    const FrameSpan span = reference_span(t0, t1, center, range);
    const Fingerprints reference = read(cancel_, AlignSide::reference, span.first, span.max_frames, w_, h_, nullptr);
    return match_in(place, block, t0, t1, reference, center, range);
}

// The start: past black and stills to content, then a window. Its fingerprints are kept: the first
// frames' pictures are checked one by one once the offset is known (frame_states).
WindowMatch Aligner::start_chain() {
    std::optional<long long> found;
    const Fingerprints block =
        read(cancel_, AlignSide::test, test_lo_, skip_ + window_, w_, h_, [&](const Fingerprints& so_far) {
            if (so_far.count() % second_ != 0) {  // once a second of frames: each look prepares the block again
                return false;
            }
            found = content_start(so_far, second_, options_);
            return found && so_far.end() >= *found + window_;
        });
    if (!found) {
        found = content_start(block, second_, options_);
    }
    const long long t0 = found.value_or(test_lo_);
    const long long t1 = std::min(t0 + window_, block.end());
    const FrameSpan span = reference_span(t0, t1, center_, reach_);
    start_reference_ = read(cancel_, AlignSide::reference, span.first, span.max_frames, w_, h_, nullptr);
    start_test_ = block;
    return match_in("start", block, t0, t1, start_reference_, center_, reach_);
}

// The end (back past black and stills from the shorter length's end), and the middle windows, each video
// read once for all of them: a video read from its start for want of a seek is decoded once. On a thread of its
// own, its reads by `end_cancel`.
WindowMatch Aligner::end_chain(const CancelToken& end_cancel) {
    // Bounded: an estimate far too short does not read the rest of a film into memory; a test longer
    // than the reference is read to the reference's length, where the two have pictures in common.
    const long long end_reach = 4 * (window_ + skip_);
    long long first = std::max(0LL, shorter_ - window_ - skip_);
    const long long end_frames = test_frames_ > shorter_ ? std::max(1LL, shorter_ - first) : end_reach;
    std::vector<FrameSpan> spans{{first, end_frames}};
    std::vector<std::pair<std::string, long long>> middles;
    for (const double share : options_.interior_probes) {
        const long long t0 = test_lo_ + std::llround(share * static_cast<double>(shorter_ - test_lo_));
        if (t0 + window_ <= shorter_) {
            middles.emplace_back(format_fixed(share * 100, 0) + "% (middle)", t0);
            spans.push_back({t0, window_});
        }
    }
    std::vector<Fingerprints> blocks = read_spans(end_cancel, AlignSide::test, spans, w_, h_, nullptr);
    if (blocks.front().count() < window_ && first > 0) {  // the estimate was long: from further back
        reads_.plan_more(1);
        first = std::max(0LL, first - window_ - skip_);
        blocks.front() = read(end_cancel, AlignSide::test, first,
                              test_frames_ > shorter_ ? shorter_ - first : end_reach, w_, h_, nullptr);
    }
    const Fingerprints& block = blocks.front();
    const long long t1 = content_end(block, second_, options_).value_or(block.end());
    const long long t0 = std::max(block.first, t1 - window_);
    std::vector<FrameSpan> wanted{reference_span(t0, t1, center_, reach_)};
    for (std::size_t i = 1; i < blocks.size(); ++i) {
        wanted.push_back(reference_span(blocks[i].first, blocks[i].end(), center_, reach_));
    }
    const std::vector<Fingerprints> references = read_spans(end_cancel, AlignSide::reference, wanted, w_, h_, nullptr);
    end_test_ = block;
    end_reference_ = references.front();
    for (std::size_t i = 1; i < blocks.size(); ++i) {
        interior_.push_back(match_in(middles[i - 1].first, blocks[i], blocks[i].first, blocks[i].end(), references[i],
                                     center_, reach_));
    }
    return match_in("end", block, t0, t1, references.front(), center_, reach_);
}

// The start's and the end's windows, the two chains side by side; the end's reads also the middle windows.
std::pair<WindowMatch, WindowMatch> Aligner::find_ends() {
    tell("Looking for the test video's start and end in the reference (" + format_fixed(options_.window_seconds, 0) +
         " s windows, offsets up to " + format_fixed(options_.max_offset_seconds, 0) + " s either way" +
         (center_ != 0 ? " of the test starting at the reference's " + time_text(-center_, fps_) : std::string()) +
         ")");
    // Its own token: where the start chain fails, its reads are ended, not waited for to the end.
    CancelToken end_cancel = cancel_.child();
    std::future<WindowMatch> end_future =
        std::async(std::launch::async, [this, &end_cancel] { return end_chain(end_cancel); });
    WindowMatch start;
    try {
        start = start_chain();
    } catch (...) {
        end_cancel.cancel();  // its FFmpeg ended: an error here is not waited out for the end's reads
        whole_.cancel();      // nor for a whole read the end's chain is waiting on
        try {
            static_cast<void>(end_future.get());
        } catch (...) {
        }
        throw;
    }
    WindowMatch end = end_future.get();
    alignment_.windows = {start, end};
    tell(describe(start));
    tell(describe(end));
    return {std::move(start), std::move(end)};
}

WindowMatch Aligner::probe(const std::string& place, double share, long long center) {
    reads_.plan_more(2);
    const long long t0 = test_lo_ + std::llround(share * static_cast<double>(shorter_now_ - test_lo_));
    const Fingerprints block = read(cancel_, AlignSide::test, t0, window_, w_, h_, nullptr);
    WindowMatch match = match_at(place, block, block.first, block.end(), center, reach_);
    alignment_.windows.push_back(match);
    tell(describe(match));
    return match;
}

// Further windows, by a share of the running time, for an end that is not trusted, whatever the
// other end found: credits, logos or black at both ends say nothing, while the middle does.
Aligner::Ends Aligner::probe_ends(const WindowMatch& start, const WindowMatch& end) {
    Ends ends{trusted(start) ? std::optional(start) : std::nullopt, trusted(end) ? std::optional(end) : std::nullopt};
    if (!ends.start) {
        for (const double share : options_.start_probes) {
            const WindowMatch match =
                probe(format_fixed(share * 100, 0) + "%", share, ends.end ? ends.end->offset : center_);
            if (trusted(match)) {
                ends.start = match;
                break;
            }
        }
    }
    if (!ends.end) {
        for (const double share : options_.end_probes) {
            const WindowMatch match =
                probe(format_fixed(share * 100, 0) + "%", share, ends.start ? ends.start->offset : center_);
            if (trusted(match)) {
                ends.end = match;
                break;
            }
        }
    }
    return ends;
}

// The middle windows, in order, once the ends are known: where both ends agree, a middle one trusted at
// another offset is where the two part (frames dropped, then as many added back). Returns the first middle window
// trusted at another offset than the ends'.
std::optional<WindowMatch> Aligner::find_apart(const Ends& ends) {
    for (const WindowMatch& match : interior_) {
        alignment_.windows.push_back(match);
        tell(describe(match));
    }
    if (ends.start && ends.end && ends.start->offset == ends.end->offset) {
        for (const WindowMatch& match : interior_) {
            if (trusted(match) && match.offset != ends.start->offset) {
                return match;
            }
        }
    }
    return std::nullopt;
}

// Where the offset changes: windows between the last place in step and the first out of it, halving.
Aligner::Drift Aligner::halve_drift(const Ends& ends, const std::optional<WindowMatch>& apart) {
    Drift drift;
    if (ends.start && apart) {
        drift.left = ends.start;
        for (const WindowMatch& match : interior_) {  // the last middle window before it still in step
            if (match.test_first < apart->test_first && trusted(match) && match.offset == ends.start->offset) {
                drift.left = match;
            }
        }
        drift.right = apart;
    } else if (ends.start && ends.end && ends.start->offset != ends.end->offset) {
        drift.left = ends.start;
        drift.right = ends.end;
    }
    if (!drift.left || !drift.right) {
        return drift;
    }
    const WindowMatch& left = *drift.left;
    const WindowMatch& right = *drift.right;
    // The change is after `low` (a window there still had the left offset) and before `high_end` (the
    // end of a window at the right one).
    long long low = left.test_first;
    long long high = right.test_first;
    long long high_end = right.test_end;
    const long long between = (left.offset + right.offset) / 2;
    const long long range = std::llabs(left.offset - right.offset) / 2 + second_;
    const long long short_window = std::max(second_, window_ / 2);
    for (int i = 0; i < options_.drift_probes && high - low > 2 * short_window; ++i) {
        reads_.plan_more(2);
        const long long middle = (low + high) / 2;
        const Fingerprints block = read(cancel_, AlignSide::test, middle, short_window, w_, h_, nullptr);
        WindowMatch match =
            match_at("drift " + time_text(middle, fps_), block, block.first, block.end(), between, range);
        alignment_.windows.push_back(match);
        tell(describe(match));
        if (trusted(match) && match.offset == left.offset) {
            low = middle;
        } else if (trusted(match) && match.offset == right.offset) {
            high = middle;
            high_end = match.test_end;
        } else {
            break;  // a third offset, or nothing sure: as far as it goes
        }
    }
    alignment_.drift_between = std::pair(low, high_end);
    drift.change_after = low;
    drift.change_before = high;
    return drift;
}

Aligner::Body Aligner::find_body(const Ends& ends) const {
    Body body;
    int middles_at = 0;
    bool middles_apart = false;
    for (const WindowMatch& match : interior_) {
        body.first_middle = std::min(body.first_middle, match.test_first);
        body.last_middle = std::max(body.last_middle, match.test_first);
        if (trusted(match)) {
            middles_apart = middles_apart || (body.middle_offset && *body.middle_offset != match.offset);
            body.middle_offset = body.middle_offset.value_or(match.offset);
            ++middles_at;
        }
    }
    const bool middles_agree = body.middle_offset && !middles_apart;
    body.head_differs = middles_agree && ends.start && ends.start->offset != *body.middle_offset &&
                        ends.start->test_first < body.first_middle;
    body.tail_differs =
        middles_agree && ends.end && ends.end->offset != *body.middle_offset && ends.end->test_first > body.last_middle;
    // Both apart from the middle: two middle windows say where the body is, not one.
    body.part_differs =
        (body.head_differs || body.tail_differs) && (middles_at >= 2 || !(body.head_differs && body.tail_differs));
    body.body_offset = body.part_differs ? *body.middle_offset
                       : ends.start      ? ends.start->offset
                       : ends.end        ? ends.end->offset
                                         : center_;
    // The windows that agree on the body's offset, each place once (the 25 % and 75 % windows may be tried
    // both as an end's further windows and as the middle's), and whether one is trusted at another.
    std::vector<std::pair<long long, long long>> agreeing_at;
    bool disagreeing = false;
    for (const WindowMatch& match : alignment_.windows) {
        if (!trusted(match) || body.in_part(match)) {
            continue;
        }
        if (match.offset != body.body_offset) {
            disagreeing = true;
        } else if (std::ranges::none_of(agreeing_at, [&match](const std::pair<long long, long long>& seen) {
                       return match.test_first < seen.second && seen.first < match.test_end;
                   })) {
            agreeing_at.emplace_back(match.test_first, match.test_end);
        }
    }
    body.agreement =
        !disagreeing && static_cast<long long>(agreeing_at.size()) >= static_cast<long long>(options_.agreeing_windows);
    return body;
}

// The PSNR at each offset found, and beside it: each video's frames read once for all the checks.
Aligner::Confirmation Aligner::confirm(const Body& body, const Ends& ends, const std::optional<WindowMatch>& apart) {
    std::vector<WindowMatch> to_confirm;
    const auto confirming = [&to_confirm](const std::optional<WindowMatch>& match) {
        if (match && std::ranges::none_of(to_confirm, [&match](const WindowMatch& other) {
                return other.offset == match->offset && other.test_first == match->test_first;
            })) {
            to_confirm.push_back(*match);
        }
    };
    confirming(ends.start);
    confirming(ends.end);
    confirming(apart);
    // An end's window outside the part left out, checked above, says where the body is.
    const bool end_in_body = (ends.start && !body.in_part(*ends.start)) || (ends.end && !body.in_part(*ends.end));
    if (body.part_differs && !end_in_body) {
        // No end in the body (both ends apart from it, or one apart and the other found nothing): a middle
        // window confirms it (#369's review: one end apart and the other empty confirmed it by no check).
        for (const WindowMatch& match : interior_) {
            if (trusted(match)) {
                confirming(match);
                break;
            }
        }
    }
    Confirmation confirmation;
    std::vector<std::size_t> body_checks;  // alignment_.checks of the body's windows
    if (!to_confirm.empty()) {
        const long long frames = options_.confirm_frames;
        std::vector<FrameSpan> test_spans;
        std::vector<FrameSpan> reference_spans;
        for (const WindowMatch& match : to_confirm) {
            test_spans.push_back({match.confirm_first, frames});
            reference_spans.push_back({match.confirm_first - match.offset - 1, frames + 2});
        }
        // The two videos read side by side; a failure of one ends the other's read rather than waiting it out.
        CancelToken tests_cancel = cancel_.child();
        std::future<std::vector<Fingerprints>> reading_tests = std::async(std::launch::async, [&] {
            return read_spans(tests_cancel, AlignSide::test, test_spans, confirm_width_, confirm_height_, nullptr);
        });
        std::vector<Fingerprints> references;
        try {
            references =
                read_spans(cancel_, AlignSide::reference, reference_spans, confirm_width_, confirm_height_, nullptr);
        } catch (...) {
            tests_cancel.cancel();
            try {
                static_cast<void>(reading_tests.get());
            } catch (...) {
            }
            throw;
        }
        const std::vector<Fingerprints> tests = reading_tests.get();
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
            check.passed = check.psnr >= options_.confirm_psnr &&
                           check.psnr >= std::max(check.psnr_before.value_or(0.0), check.psnr_after.value_or(0.0)) +
                                             options_.confirm_peak;
            alignment_.checks.push_back(check);
            if (apart && match.place == apart->place && match.test_first == apart->test_first) {
                confirmation.apart_confirmed = check.passed;
            } else if (!body.in_part(match)) {
                body_checks.push_back(alignment_.checks.size() - 1);
            }
            // A check of the part left out (another opening or ending) says only how that part lines up.
        }
    }
    // The windows agreeing, a check under an encode's PSNR passes on a clear peak: another release's master
    // (compares_masters, where none passed at an encode's), or the check's frames on damage the comparison is
    // made to find. A check with no peak either way (a logo, a still) then says nothing. Frames out of step
    // near an end are the opening's and ending's frame by frame look's, below.
    for (const std::size_t i : body_checks) {
        AlignmentCheck& check = alignment_.checks[i];
        const double beside = std::max(check.psnr_before.value_or(0.0), check.psnr_after.value_or(0.0));
        if (!check.passed && body.agreement && check.offset == body.body_offset &&
            check.psnr >= beside + options_.agreeing_peak) {
            check.passed = true;
            check.by_agreement = true;
        }
    }
    for (AlignmentCheck& check : alignment_.checks) {
        const double beside = std::max(check.psnr_before.value_or(0.0), check.psnr_after.value_or(0.0));
        check.flat = !check.passed && std::abs(check.psnr - beside) < options_.confirm_peak;
        tell("Confirmed at " + check.place + ": PSNR " + format_fixed(check.psnr, 2) + " dB at " +
             signed_frames(check.offset) + " (" +
             (check.psnr_before ? format_fixed(*check.psnr_before, 2) : std::string("-")) + " at -1, " +
             (check.psnr_after ? format_fixed(*check.psnr_after, 2) : std::string("-")) + " at +1)" +
             (check.by_agreement ? ": by its peak, the windows agreeing"
              : check.passed     ? ""
              : check.flat       ? ": not confirmed (no peak either way)"
                                 : ": not confirmed"));
    }
    // The body confirmed: each of its checks passed, or, with the windows agreeing, says nothing while
    // another passed.
    const bool any_passed =
        std::ranges::any_of(body_checks, [this](std::size_t i) { return alignment_.checks[i].passed; });
    // No check of the body at all confirms nothing.
    confirmation.confirmed = !body_checks.empty() && std::ranges::all_of(body_checks, [&](std::size_t i) {
        const AlignmentCheck& check = alignment_.checks[i];
        return check.passed || (body.agreement && check.flat && any_passed);
    });
    return confirmation;
}

// A middle window trusted at one of the ends' offsets: the same film between them (two films sharing a
// studio's logos match at their ends alone, at offsets apart, and are no drift).
bool Aligner::middle_at_an_end(const Ends& ends) const {
    return ends.start && ends.end && std::ranges::any_of(interior_, [&ends](const WindowMatch& match) {
               return trusted(match) && (match.offset == ends.start->offset || match.offset == ends.end->offset);
           });
}

void Aligner::drift_of_the_ends(const Ends& ends) {
    alignment_.outcome = Alignment::Outcome::drift;
    alignment_.offset = ends.start->offset;
    alignment_.end_offset = ends.end->offset;
}

void Aligner::decide_outcome(const Ends& ends, const std::optional<WindowMatch>& apart, const Drift& drift,
                             const Body& body, const Confirmation& confirmation) {
    const bool any_hope = std::ranges::any_of(alignment_.windows, [](const WindowMatch& match) {
        return match.verdict == WindowMatch::Verdict::trusted || match.verdict == WindowMatch::Verdict::ambiguous ||
               match.verdict == WindowMatch::Verdict::no_content;
    });
    if (ends.start && ends.end && confirmation.confirmed && apart && confirmation.apart_confirmed) {
        // In step at both ends, out of step in the middle.
        alignment_.outcome = Alignment::Outcome::drift;
        alignment_.offset = drift.left->offset;
        alignment_.end_offset = apart->offset;
    } else if (body.part_differs && confirmation.confirmed) {
        // Another opening or ending, the rest in step: the rest is scored, once the part is found.
        alignment_.offset = body.body_offset;
        alignment_.outcome = body.body_offset == 0 ? Alignment::Outcome::aligned : Alignment::Outcome::offset;
    } else if (ends.start && ends.end && confirmation.confirmed && !apart) {
        alignment_.offset = ends.start->offset;
        if (ends.start->offset == ends.end->offset) {
            alignment_.outcome = ends.start->offset == 0 ? Alignment::Outcome::aligned : Alignment::Outcome::offset;
        } else if (middle_at_an_end(ends)) {
            drift_of_the_ends(ends);
        } else {
            alignment_.outcome = Alignment::Outcome::uncertain;
        }
    } else if (ends.start && ends.end && ends.start->offset != ends.end->offset && middle_at_an_end(ends)) {
        // Drift outranks "not sure": trusted at both ends, at offsets apart, a middle window at one of them,
        // the two don't line up all through, whatever the checks said (a drift is not scored either way).
        drift_of_the_ends(ends);
    } else if (any_hope) {
        // Nothing sure, or a middle window at another offset that its check did not confirm.
        alignment_.outcome = Alignment::Outcome::uncertain;
        if (const WindowMatch* found = ends.start ? &*ends.start : ends.end ? &*ends.end : nullptr) {
            alignment_.offset = found->offset;
        }
    } else {
        alignment_.outcome = Alignment::Outcome::no_match;
    }
}

std::pair<Fingerprints, Fingerprints> Aligner::read_pair(long long first, long long count, long long offset) {
    Fingerprints test_part = read(cancel_, AlignSide::test, first, count, w_, h_, nullptr);
    Fingerprints reference_part =
        read(cancel_, AlignSide::reference, std::max(0LL, first - offset), count, w_, h_, nullptr);
    return std::pair(std::move(test_part), std::move(reference_part));
}

// The opening (opening) and the ending (ending), frame by frame at the offset found, on every pair that lines up:
// the frames up to the last run of frames whose pictures differ (another logo, a card, other pictures), until
// the two have matched for long enough to be the film's; the same from the end back. Read further than
// the ends' windows where it goes on, as far as part_share of the video: past that it is no opening.
// Where nothing was known to differ (no halving found a part), a look whose first window (the start's,
// or the end's) saw no run of differing frames stops there: an opening that is dim, a fade or low in
// detail says nothing frame by frame and never settles, and reading on window after window could take a
// tenth of the film, each window a read of its own (#369's review).
Aligner::Edge Aligner::opening(long long from, long long offset) {
    const long long part = part_frames();
    const long long least_run = least();
    const long long settling = settle();
    Edge edge{from, false};
    long long missing = 0;
    long long matching = 0;
    long long at = from;
    bool first_read = true;
    while (at < std::max(from, part) + settling) {
        if (!first_read && from == 0 && edge.frame == from) {
            break;  // nothing differed through the first window
        }
        Fingerprints test_part;
        Fingerprints reference_part;
        if (first_read && start_test_.count() > 0 && at >= start_test_.first && at < start_test_.end()) {
            test_part = start_test_;
            reference_part = start_reference_;
        } else {
            reads_.plan_more(2);
            std::tie(test_part, reference_part) = read_pair(at, window_, offset);
        }
        first_read = false;
        if (test_part.end() <= at) {
            break;  // the video's end
        }
        const std::vector<signed char> states = frame_states(test_part, reference_part, offset, options_);
        for (long long frame = at; frame < test_part.end(); ++frame) {
            const signed char state = states[static_cast<std::size_t>(frame - test_part.first)];
            if (state > 0) {
                missing = 0;
                if (++matching >= settling) {
                    edge.settled = true;
                    return edge;
                }
            } else if (state < 0) {
                matching = 0;
                if (++missing >= least_run) {
                    edge.frame = frame + 1;
                }
            }
        }
        at = test_part.end();
    }
    return edge;
}

Aligner::Edge Aligner::ending(long long to, long long offset) {
    const long long least_run = least();
    const long long settling = settle();
    Edge edge{to, false};
    long long missing = 0;
    long long matching = 0;
    long long at = to;
    bool first_read = true;
    const long long lowest = std::min(to, shorter_now_ - part_frames()) - settling;
    while (at > std::max(0LL, lowest)) {
        if (!first_read && to == alignment_.test_frames && edge.frame == to) {
            break;  // nothing differed through the first window
        }
        Fingerprints test_part;
        Fingerprints reference_part;
        if (first_read && end_test_.count() > 0 && at > end_test_.first && at <= end_test_.end()) {
            test_part = end_test_;
            reference_part = end_reference_;
        } else {
            reads_.plan_more(2);
            const long long first = std::max(0LL, at - window_);
            std::tie(test_part, reference_part) = read_pair(first, at - first, offset);
        }
        first_read = false;
        if (test_part.count() == 0 || test_part.first >= at) {
            break;
        }
        const std::vector<signed char> states = frame_states(test_part, reference_part, offset, options_);
        for (long long frame = std::min(at, test_part.end()) - 1; frame >= test_part.first; --frame) {
            const signed char state = states[static_cast<std::size_t>(frame - test_part.first)];
            if (state > 0) {
                missing = 0;
                if (++matching >= settling) {
                    edge.settled = true;
                    return edge;
                }
            } else if (state < 0) {
                matching = 0;
                if (++missing >= least_run) {
                    edge.frame = frame;
                }
            }
        }
        at = test_part.first;
    }
    return edge;
}

void Aligner::trim_opening_ending(const Ends& ends, const Drift& drift, const Body& body) {
    if (alignment_.outcome != Alignment::Outcome::aligned && alignment_.outcome != Alignment::Outcome::offset) {
        return;
    }
    // Where the windows found the part at another offset and the halving narrowed it down, the part runs
    // at least to where the halving last saw that offset: the frame by frame look starts there.
    const bool halved =
        alignment_.drift_between && drift.left && drift.right && drift.left->offset != drift.right->offset;
    const long long head_from =
        body.head_differs && halved && drift.left->offset != body.body_offset && drift.right->offset == body.body_offset
            ? drift.change_after
            : test_lo_;
    const long long tail_to =
        std::min(alignment_.test_frames, body.tail_differs && halved && drift.left->offset == body.body_offset &&
                                                 drift.right->offset != body.body_offset
                                             ? drift.change_before
                                             : alignment_.test_frames);
    const Edge head = opening(head_from, alignment_.offset);
    const Edge tail = ending(tail_to, alignment_.offset);
    // Found: settled, or nothing differing seen where nothing was known to (black and stills alone).
    // (From test_lo: a test whose own first frames come before the reference's start, centred there, has
    // nothing to look at before it.)
    const bool head_found = head.settled || (head_from == test_lo_ && head.frame == test_lo_);
    const bool tail_found = tail.settled || (tail_to == alignment_.test_frames && tail.frame == tail_to);
    if (!head_found || !tail_found || head.frame >= tail.frame) {
        // Out of step further than an opening or ending goes, or the film never settled: not lined up.
        if (ends.start && ends.end && ends.start->offset != ends.end->offset && middle_at_an_end(ends)) {
            drift_of_the_ends(ends);
        } else {
            alignment_.outcome = Alignment::Outcome::uncertain;
        }
    } else {
        alignment_.head_frames = head.frame;
        alignment_.tail_frames = std::max(0LL, alignment_.test_frames - tail.frame);
    }
}

void Aligner::count_common_frames() {
    if (const std::optional<AlignmentLeads> leads = alignment_leads(alignment_)) {
        // The test frames scored: after its lead and any opening left out, up to the frames both have and
        // any ending left out.
        const long long scored_first = std::max(leads->test, alignment_.head_frames);
        const long long scored_end = std::min(
            leads->test + std::min(alignment_.reference_frames - leads->source, alignment_.test_frames - leads->test),
            alignment_.test_frames - alignment_.tail_frames);
        alignment_.common_frames = std::max(0LL, scored_end - scored_first);
    } else if (common_length_safe(alignment_)) {
        alignment_.common_frames = std::max(0LL, std::min(alignment_.reference_frames, alignment_.test_frames));
    }
}

Alignment Aligner::run() {
    const auto [start, end] = find_ends();
    shorter_now_ = std::max(
        test_lo_ + 1, std::min(test_end_.value_or(test_frames_), reference_end_.value_or(reference_frames_) + center_));
    const Ends ends = probe_ends(start, end);
    const std::optional<WindowMatch> apart = find_apart(ends);
    alignment_.reference_frames = reference_end_.value_or(reference_frames_);
    alignment_.test_frames = test_end_.value_or(test_frames_);
    alignment_.reference_counted = reference_end_.has_value();
    alignment_.test_counted = test_end_.has_value();
    const Drift drift = halve_drift(ends, apart);
    const Body body = find_body(ends);
    const Confirmation confirmation = confirm(body, ends, apart);
    decide_outcome(ends, apart, drift, body, confirmation);
    trim_opening_ending(ends, drift, body);
    count_common_frames();
    tell(alignment_message(alignment_));
    alignment_.seconds = seconds_since(began_);
    reads_.done();
    return std::move(alignment_);
}

}  // namespace

Alignment align_with(const FingerprintSpansReader& read_frames, double fps, long long reference_frames,
                     long long test_frames, int confirm_width, int confirm_height, const AlignmentOptions& options,
                     const CancelToken& cancel, const std::function<void(const std::string&)>& say,
                     const std::function<void(double)>& progress, long long center) {
    if (test_frames <= 0 || reference_frames <= 0 || fps <= 0) {
        throw std::runtime_error("the videos' lengths are not known");
    }
    return Aligner(read_frames, fps, reference_frames, test_frames, confirm_width, confirm_height, options, cancel, say,
                   progress, center)
        .run();
}

// ------------------------------------------------------------ a sample's place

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

// ------------------------------------------------------------ FFmpeg

namespace {

constexpr long long to_the_end = std::numeric_limits<long long>::max();

// [first, end) of a run of frames; `end` to_the_end: to the video's end.
struct FrameRun {
    long long first = 0;
    long long end = to_the_end;
    long long length() const { return end == to_the_end ? to_the_end : end - first; }
};

// A read on the GPU that FFmpeg ended with an error, or with no frame: read again in software.
class GpuReadFailed : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

// One FFmpeg process handing over the frames of `runs` (in order, apart) of `info`, as Fingerprints each:
// from `seek` (one run alone, proved: its pictures kept by their timestamps), else from the start, the frames
// between the runs dropped by number. A process that ends with an error has not reached the video's end.
// With `hwaccel`, decoded on the GPU, its frames downloaded, then cut and scaled on the CPU as in software:
// an error or no frame at all throws GpuReadFailed instead, whatever was read.
std::vector<Fingerprints> read_runs(const std::string& ffmpeg, const VideoInfo& info,
                                    const std::optional<CropBox>& crop, const std::vector<FrameRun>& runs,
                                    const std::optional<RangeSeek>& seek, const std::optional<std::string>& hwaccel,
                                    int width, int height, const std::function<bool(const Fingerprints&)>& enough,
                                    const std::function<void(double)>& progress, const CancelToken& cancel) {
    // The GPU's surfaces downloaded in their own format, before any filter that works on the picture.
    std::string filters = hwaccel ? "hwdownload,format=" + hw_native_format(info.pix_fmt) + "," : "";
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
    const std::vector<std::string> gpu = hwaccel_args(hwaccel);
    command.insert(command.end(), gpu.begin(), gpu.end());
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
        // Before the partial read is taken: what a failing GPU decoder gave is not trusted.
        if (hwaccel && (code != 0 || handed == 0)) {
            const std::string error = repeatable_ffmpeg_text(python_strip(process.standard_error()));
            throw GpuReadFailed(code == 0        ? std::string("no frame decoded")
                                : error.empty() ? "FFmpeg exited with code " + platform::exit_code_text(code)
                                                : error);
        }
        if (code != 0 && handed == 0) {
            throw std::runtime_error("FFmpeg could not decode " + platform::path_text(info.path.filename()) + ": " +
                                     repeatable_ffmpeg_text(python_strip(process.standard_error())));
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

namespace {

// The reads of this process, kept for the next check (the window checks one pair at a time): test videos cut
// from one place in one reference read the same frames of it, and a reference that can't be sought is
// decoded from its start for each. Kept by the file as it is (its size and time), the black bars it is cut
// by and the size read; a read wholly within one kept is cut from it. At most cache_limit bytes, the oldest
// let go first.
struct KeptRead {
    std::string key;
    Fingerprints prints;
};
std::mutex kept_mutex;
std::deque<KeptRead>& kept_reads() {
    static std::deque<KeptRead> reads;
    return reads;
}
constexpr std::size_t cache_limit = 300ULL * 1024 * 1024;

std::string read_key(const VideoInfo& info, const std::optional<CropBox>& crop, int width, int height) {
    std::error_code error;
    const auto bytes = std::filesystem::file_size(info.path, error);
    // long long: libc++'s file-time count is __int128, which std::to_string has no overload for (MSVC's is
    // already long long, so Windows keys are unchanged).
    const auto time =
        static_cast<long long>(std::filesystem::last_write_time(info.path, error).time_since_epoch().count());
    return platform::path_text(info.path) + "|" + std::to_string(error ? 0 : bytes) + "|" + std::to_string(time) +
           "|" + (crop ? crop->as_filter() : std::string()) + "|" + std::to_string(width) + "x" +
           std::to_string(height);
}

// Frames [first, end) of a kept read, or nothing: within it, or from it to the video's end it reached.
std::optional<Fingerprints> kept_read(const std::string& key, long long first, long long end) {
    const std::lock_guard lock(kept_mutex);
    for (const KeptRead& kept : kept_reads()) {
        if (kept.key != key) {
            continue;
        }
        if (std::optional<Fingerprints> answer = cut_frames(kept.prints, first, end)) {
            return answer;
        }
    }
    return std::nullopt;
}

void keep_read(const std::string& key, const Fingerprints& prints) {
    if (prints.count() == 0 || prints.luma.size() > cache_limit) {
        return;
    }
    const std::lock_guard lock(kept_mutex);
    std::deque<KeptRead>& reads = kept_reads();
    reads.push_front({key, prints});
    std::size_t total = 0;
    for (auto at = reads.begin(); at != reads.end(); ++at) {
        total += at->prints.luma.size();
        if (total > cache_limit) {
            reads.erase(at, reads.end());
            break;
        }
    }
}

}  // namespace

AlignmentDecoders alignment_decoders(const DecodingCapabilities& capabilities, GpuVendor vendor,
                                     const VideoInfo& reference, const VideoInfo& test) {
    const auto pixels = [](const VideoInfo& video) { return video.width * static_cast<long long>(video.height); };
    const auto decoder = [&](const VideoInfo& video) -> std::optional<std::string> {
        if (video.scaled_to) {
            return std::nullopt;
        }
        const std::optional<std::string> picked = seek_safe_decoder(pick_decode(capabilities, vendor, video), video);
        const long long smallest = picked == "videotoolbox"                     ? videotoolbox_read_pixels
                                   : picked == "cuda" || picked == "d3d11va" ? gpu_read_pixels
                                                                             : -1;
        return smallest >= 0 && pixels(video) > smallest ? picked : std::nullopt;
    };
    AlignmentDecoders decoders{decoder(reference), decoder(test)};
    // Both on the one decoder only where both are large: otherwise the video costlier in software keeps it
    if (decoders.reference && decoders.test && std::min(pixels(reference), pixels(test)) <= shared_decoder_pixels) {
        const auto cost = [&](const VideoInfo& video) { return std::pair(pixels(video), video.bit_rate); };
        (cost(test) > cost(reference) ? decoders.reference : decoders.test).reset();
    }
    return decoders;
}

FingerprintSpansReader ffmpeg_fingerprints(const std::string& ffmpeg, const std::string& ffprobe,
                                           const VideoInfo& reference, const VideoInfo& test,
                                           const std::optional<CropBox>& reference_crop,
                                           const std::optional<CropBox>& test_crop, bool whole_reads,
                                           const AlignmentDecoders& decoders) {
    // Set once a video's GPU read has failed (reference, test): its later reads go to software. Shared by the
    // reader's copies, which align_with calls from two threads.
    const auto gpu_failures = std::make_shared<std::array<std::atomic<bool>, 2>>();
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
        // Read before, every span: cut from what was kept (not with `enough`, which stops a read early).
        const std::string key = read_key(info, crop, width, height);
        if (!enough) {
            std::vector<Fingerprints> answers;
            for (const FrameRun& want : asked) {
                std::optional<Fingerprints> kept = kept_read(key, want.first, want.end);
                if (!kept) {
                    break;
                }
                answers.push_back(std::move(*kept));
            }
            if (answers.size() == asked.size()) {
                if (progress) {
                    progress(1.0);
                }
                return answers;
            }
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
        // Not decoded from the start to a run well into it, where such reads are turned off: refused
        // before any of it is read. A run in the first half minute is decoded either way (seek_is_worthwhile),
        // and so is one further in with seeks turned off after a run distrusted one: still a whole read.
        if (!whole_reads && std::ranges::any_of(from_start, [&runs, &info](std::size_t i) {
                return runs[i].first > 0 && seek_is_worthwhile(runs[i].first, frame_rate(info));
            })) {
            throw WholeReadNeeded(platform::path_text(info.path.filename()) +
                                  " can't be read from the middle, so lining it up means decoding it from its "
                                  "start, and reading whole videos to line them up is turned off");
        }
        const double passes = static_cast<double>(sought.size() + (from_start.empty() ? 0 : 1));
        double pass = 0;
        const auto part = [&](double share) {
            if (progress) {
                progress((pass + share) / passes);
            }
        };
        const std::optional<std::string>& decoder =
            side == AlignSide::reference ? decoders.reference : decoders.test;
        std::atomic<bool>& gpu_failed = (*gpu_failures)[side == AlignSide::reference ? 0 : 1];
        // One read, on the video's GPU decoder where it has one, again in software where the GPU fails it.
        const auto read_with = [&](const std::vector<FrameRun>& these, const std::optional<RangeSeek>& seek) {
            const auto read_by = [&](const std::optional<std::string>& hwaccel) {
                return read_runs(ffmpeg, info, crop, these, seek, hwaccel, width, height,
                                 spans.size() == 1 ? enough : nullptr, part, cancel);
            };
            if (!decoder || gpu_failed) {
                return read_by(std::nullopt);
            }
            try {
                return read_by(decoder);
            } catch (const GpuReadFailed& error) {
                gpu_failed = true;
                logger.info("Alignment: " + *decoder + " could not decode " +
                            platform::path_text(info.path.filename()) + " (" + error.what() +
                            "); its reads are decoded in software");
                return read_by(std::nullopt);
            }
        };
        for (const auto& [i, seek] : sought) {
            read[i] = read_with({runs[i]}, seek).front();
            ++pass;
        }
        if (!from_start.empty()) {
            std::vector<FrameRun> together;
            for (const std::size_t i : from_start) {
                together.push_back(runs[i]);
            }
            std::vector<Fingerprints> got = read_with(together, std::nullopt);
            for (std::size_t k = 0; k < from_start.size(); ++k) {
                read[from_start[k]] = std::move(got[k]);
            }
        }
        // Kept for the next check: whole reads only (not cut short by `enough`).
        if (!enough) {
            for (const Fingerprints& whole : read) {
                keep_read(key, whole);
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
                     const CancelToken& cancel, bool whole_reads, const std::function<void(const std::string&)>& say,
                     const std::function<void(double)>& progress, long long center,
                     const AlignmentDecoders& decoders) {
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
    // With whole reads turned off, a short video's windows are read one by one as well.
    AlignmentOptions reading = options;
    if (!whole_reads) {
        reading.whole_read_seconds = 0;
    }
    return align_with(ffmpeg_fingerprints(ffmpeg, ffprobe, reference, test, reference_crop, test_crop, whole_reads,
                                          decoders),
                      fps,
                      reference.estimated_frame_count(), test.estimated_frame_count(), width, height, reading, cancel,
                      say, progress, center);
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
                              {"passed", check.passed},
                              {"by_agreement", check.by_agreement},
                              {"flat", check.flat}});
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
                {"head_frames", alignment.head_frames},
                {"tail_frames", alignment.tail_frames},
                {"windows", windows},
                {"checks", checks},
                {"seconds", rounded(alignment.seconds, 3)},
                {"searched_whole_reference", alignment.searched_whole}};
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
        alignment.head_frames = json.value("head_frames", 0LL);
        alignment.tail_frames = json.value("tail_frames", 0LL);
        alignment.searched_whole = json.value("searched_whole_reference", false);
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
            check.by_agreement = item.value("by_agreement", false);
            check.flat = item.value("flat", false);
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
         << format_fixed(options.confirm_peak, 4) << "|" << options.agreeing_windows << "|"
         << format_fixed(options.agreeing_peak, 4) << "|" << format_fixed(options.part_share, 4) << "|"
         << format_fixed(options.frame_match, 4) << "|" << format_fixed(options.frame_detail, 4);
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
