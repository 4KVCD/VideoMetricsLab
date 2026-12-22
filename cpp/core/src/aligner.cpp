#include "aligner.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <functional>
#include <future>
#include <limits>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "alignment_matching.h"
#include "alignment_parts.h"
#include "vml/alignment.h"
#include "vml/alignment_reader.h"
#include "vml/cancel.h"
#include "vml/number_format.h"
#include "whole_reads.h"

namespace vml {

using namespace alignment_parts;

namespace {

using Clock = std::chrono::steady_clock;

double seconds_since(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
}

std::string signed_frames(long long frames) { return (frames > 0 ? "+" : "") + std::to_string(frames); }

}  // namespace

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

// State machine executing one content alignment (align_with()).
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
                 // `test_lo_` and `shorter_` are in test-video frame coordinates.
                 {stretch(test_lo_ - center - reach_, shorter_ - center + reach_, reference_frames),
                  stretch(test_lo_, shorter_ + reach_, test_frames)},
                 options.whole_read_seconds > 0 ? frames_of(options.whole_read_seconds) : 0) {
        alignment_.fps = fps;
    }
    Aligner(const Aligner&) = delete;
    Aligner& operator=(const Aligner&) = delete;

    Alignment run();

private:
    // Trusted start and end windows (initial or fallback probe).
    struct Ends {
        std::optional<WindowMatch> start;
        std::optional<WindowMatch> end;
    };
    // Transition interval where the offset changes between `left` (in step) and `right` (drifted).
    struct Drift {
        std::optional<WindowMatch> left;
        std::optional<WindowMatch> right;
        long long change_after = 0;
        long long change_before = 0;
    };
    // Detects a mismatched opening/ending when interior windows agree on one body offset.
    struct Body {
        std::optional<long long> middle_offset;  // shared trusted offset of interior windows
        bool head_differs = false;
        bool tail_differs = false;
        bool part_differs = false;
        long long body_offset = 0;
        // True when enough windows agree on `body_offset` and no trusted body window disagrees.
        bool agreement = false;
        long long first_middle = std::numeric_limits<long long>::max();
        long long last_middle = std::numeric_limits<long long>::min();

        // True if `match` belongs to a mismatched opening or ending outside the body.
        bool in_part(const WindowMatch& match) const {
            return part_differs && match.offset != body_offset &&
                   ((head_differs && match.test_first < first_middle) ||
                    (tail_differs && match.test_first > last_middle));
        }
    };
    struct Confirmation {
        bool confirmed = false;        // body PSNR checks confirmed its offset
        bool apart_confirmed = false;  // drifted middle window's PSNR check passed
    };
    struct Edge {
        long long frame = 0;   // first body frame (opening end) or one-past-last body frame (ending start)
        bool settled = false;  // true if frames matched continuously for `settle()` frames
    };

    long long frames_of(double seconds) const { return std::max(1LL, std::llround(seconds * fps_)); }
    // Clamps [first, end) to [0, frames).
    static FrameSpan stretch(long long first, long long end, long long frames) {
        first = std::max(0LL, first);
        return {first, std::max(1LL, std::min(end, frames) - first)};
    }
    void tell(const std::string& text) const;
    std::string describe(const WindowMatch& match) const;
    std::vector<Fingerprints> read_spans(const CancelToken& token, AlignSide side, std::vector<FrameSpan> spans,
                                         int width, int height, const std::function<bool(const Fingerprints&)>& enough);
    // Reads a single span of `side` at fingerprint dimensions (w_, h_).
    Fingerprints read(const CancelToken& token, AlignSide side, long long first, long long max_frames,
                      const std::function<bool(const Fingerprints&)>& enough = nullptr);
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
    }  // minimum mismatch run length (ignores single-frame glitches/flashes)
    long long settle() const { return std::max(2 * second_, window_ / 2); }  // sustained match run confirming body sync
    Edge opening(long long from, long long offset);
    Edge ending(long long to, long long offset);
    void trim_opening_ending(const Ends& ends, const Drift& drift, const Body& body);
    void count_common_frames();

    // Inputs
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

    // Derived frame counts and fingerprint dimensions
    const long long window_;
    const long long reach_;
    const long long skip_;
    const long long second_;  // frames per second
    const int w_;
    const int h_;
    // Overlapping test-frame bounds [test_lo_, shorter_) at `center` (test minus reference).
    const long long test_lo_;
    const long long shorter_;
    // Updated `shorter_` after find_ends() observes actual EOF frame counts.
    long long shorter_now_ = 0;

    // Progress tracker (6 baseline reads: start, end+interior, PSNR checks per video).
    // Declared before `whole_` so `reads_` outlives whole-video background reads.
    ReadProgress reads_;
    WholeReads whole_;

    // Exact observed EOF frame counts from both chains, guarded by ends_mutex_.
    std::mutex ends_mutex_;
    std::optional<long long> reference_end_;
    std::optional<long long> test_end_;
    // Start/end window fingerprints retained for frame-by-frame opening/ending trim.
    Fingerprints start_test_;
    Fingerprints start_reference_;
    // Populated by end_chain() on its worker thread; read on main thread after join.
    Fingerprints end_test_;
    Fingerprints end_reference_;
    std::vector<WindowMatch> interior_;

    Alignment alignment_;  // accumulated alignment result (main thread only)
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

// Reads `spans` for `side` using `token` (`cancel_` or end_chain's child token).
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
        reads_.follow(slot, leader);  // share progress with the whole-video read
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

Fingerprints Aligner::read(const CancelToken& token, AlignSide side, long long first, long long max_frames,
                           const std::function<bool(const Fingerprints&)>& enough) {
    return read_spans(token, side, {{first, max_frames}}, w_, h_, enough).front();
}

// Reference frame span needed to search test window [t0, t1) around `center` +/- `range`.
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
    const Fingerprints reference = read(cancel_, AlignSide::reference, span.first, span.max_frames);
    return match_in(place, block, t0, t1, reference, center, range);
}

// Finds and matches the first content window near `test_lo_` (retaining
// fingerprints for opening-trim checks).
WindowMatch Aligner::start_chain() {
    std::optional<long long> found;
    const Fingerprints block =
        read(cancel_, AlignSide::test, test_lo_, skip_ + window_, [&](const Fingerprints& so_far) {
            if (so_far.count() % second_ != 0) {  // check once per second to avoid re-preparing every frame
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
    start_reference_ = read(cancel_, AlignSide::reference, span.first, span.max_frames);
    start_test_ = block;
    return match_in("start", block, t0, t1, start_reference_, center_, reach_);
}

// Reads and matches the end window and interior probes in one batched read per
// video (minimizing full-stream decodes for unseekable files). Runs on a worker thread.
WindowMatch Aligner::end_chain(const CancelToken& end_cancel) {
    // Cap end read length so underestimated durations don't buffer an entire film.
    const long long end_reach = 4 * (window_ + skip_);
    long long first = std::max(0LL, shorter_ - window_ - skip_);
    const long long end_frames = test_frames_ > shorter_ ? std::max(1LL, shorter_ - first) : end_reach;
    std::vector<FrameSpan> spans{{first, end_frames, window_ + skip_}};
    std::vector<std::pair<std::string, long long>> middles;
    for (const double share : options_.interior_probes) {
        const long long t0 = test_lo_ + std::llround(share * static_cast<double>(shorter_ - test_lo_));
        if (t0 + window_ <= shorter_) {
            middles.emplace_back(format_fixed(share * 100, 0) + "% (middle)", t0);
            spans.push_back({t0, window_});
        }
    }
    std::vector<Fingerprints> blocks = read_spans(end_cancel, AlignSide::test, spans, w_, h_, nullptr);
    if (blocks.front().count() < window_ && first > 0) {  // duration estimate was too long: back up further
        reads_.plan_more(1);
        first = std::max(0LL, first - window_ - skip_);
        blocks.front() =
            read(end_cancel, AlignSide::test, first, test_frames_ > shorter_ ? shorter_ - first : end_reach);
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

// Runs start_chain() and end_chain() concurrently.
std::pair<WindowMatch, WindowMatch> Aligner::find_ends() {
    tell("Looking for the test video's start and end in the reference (" + format_fixed(options_.window_seconds, 0) +
         " s windows, offsets up to " + format_fixed(options_.max_offset_seconds, 0) + " s either way" +
         (center_ != 0 ? " of the test starting at the reference's " + time_text(-center_, fps_) : std::string()) +
         ")");
    // Child token so a failure in start_chain() cancels end_chain() immediately.
    CancelToken end_cancel = cancel_.child();
    std::future<WindowMatch> end_future =
        std::async(std::launch::async, [this, &end_cancel] { return end_chain(end_cancel); });
    WindowMatch start;
    try {
        start = start_chain();
    } catch (...) {
        end_cancel.cancel();  // abort end_chain() rather than waiting it out
        whole_.cancel();      // abort any whole-video read end_chain() is awaiting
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
    const Fingerprints block = read(cancel_, AlignSide::test, t0, window_);
    WindowMatch match = match_at(place, block, block.first, block.end(), center, reach_);
    alignment_.windows.push_back(match);
    tell(describe(match));
    return match;
}

// Probes deeper into the video when either end window was untrusted (e.g. black/credits/logos).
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

// Records interior windows and returns the first trusted one whose offset
// disagrees with matching start/end offsets (detecting mid-video drift that later cancels out).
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

// Binary-searches between the last in-step window and the first drifted window
// to narrow down where the offset changed.
Aligner::Drift Aligner::halve_drift(const Ends& ends, const std::optional<WindowMatch>& apart) {
    Drift drift;
    if (ends.start && apart) {
        drift.left = ends.start;
        for (const WindowMatch& match : interior_) {  // last interior window before `apart` still in step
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
    // Transition lies after `low` (left offset) and before `high_end` (right offset).
    long long low = left.test_first;
    long long high = right.test_first;
    long long high_end = right.test_end;
    const long long between = (left.offset + right.offset) / 2;
    const long long range = std::llabs(left.offset - right.offset) / 2 + second_;
    const long long short_window = std::max(second_, window_ / 2);
    for (int i = 0; i < options_.drift_probes && high - low > 2 * short_window; ++i) {
        reads_.plan_more(2);
        const long long middle = (low + high) / 2;
        const Fingerprints block = read(cancel_, AlignSide::test, middle, short_window);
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
            break;  // third offset or untrusted window: stop narrowing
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
    // If both ends differ from the middle, require at least two agreeing interior windows.
    body.part_differs =
        (body.head_differs || body.tail_differs) && (middles_at >= 2 || !(body.head_differs && body.tail_differs));
    body.body_offset = body.part_differs ? *body.middle_offset
                       : ends.start      ? ends.start->offset
                       : ends.end        ? ends.end->offset
                                         : center_;
    // Count non-overlapping trusted windows agreeing on `body_offset` and check for disagreements.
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

// Confirms candidate offsets by computing luma PSNR at offset and offset +/- 1
// in one batched read per video.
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
    // Confirm at least one interior window if neither end lies inside the body.
    const bool end_in_body = (ends.start && !body.in_part(*ends.start)) || (ends.end && !body.in_part(*ends.end));
    if (body.part_differs && !end_in_body) {
        for (const WindowMatch& match : interior_) {
            if (trusted(match)) {
                confirming(match);
                break;
            }
        }
    }
    Confirmation confirmation;
    std::vector<std::size_t> body_checks;  // indices into alignment_.checks for body windows
    if (!to_confirm.empty()) {
        const long long frames = options_.confirm_frames;
        std::vector<FrameSpan> test_spans;
        std::vector<FrameSpan> reference_spans;
        for (const WindowMatch& match : to_confirm) {
            test_spans.push_back({match.confirm_first, frames});
            reference_spans.push_back({match.confirm_first - match.offset - 1, frames + 2});
        }
        // Read reference and test confirmation frames concurrently; cancel test on reference failure.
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
            // Checks on a mismatched opening/ending do not gate body confirmation.
        }
    }
    // When windows strongly agree, accept a clear PSNR peak even below the normal
    // encode threshold (e.g. comparing two different masters or damaged frames).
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
    // Body is confirmed if every body check passed (or was flat/inconclusive while windows agreed and another passed).
    const bool any_passed =
        std::ranges::any_of(body_checks, [this](std::size_t i) { return alignment_.checks[i].passed; });
    confirmation.confirmed = !body_checks.empty() && std::ranges::all_of(body_checks, [&](std::size_t i) {
        const AlignmentCheck& check = alignment_.checks[i];
        return check.passed || (body.agreement && check.flat && any_passed);
    });
    return confirmation;
}

// True if an interior window matches either end's offset (rules out unrelated
// films that happen to share identical studio logos at both ends).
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
        // Matched at both ends, drifted in the middle.
        alignment_.outcome = Alignment::Outcome::drift;
        alignment_.offset = drift.left->offset;
        alignment_.end_offset = apart->offset;
    } else if (body.part_differs && confirmation.confirmed) {
        // Mismatched opening/ending with an aligned body; trimmed below.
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
        // Trusted differing end offsets with an agreeing interior window indicate drift regardless of PSNR checks.
        drift_of_the_ends(ends);
    } else if (any_hope) {
        // Inconclusive match or unconfirmed interior drift.
        alignment_.outcome = Alignment::Outcome::uncertain;
        if (const WindowMatch* found = ends.start ? &*ends.start : ends.end ? &*ends.end : nullptr) {
            alignment_.offset = found->offset;
        }
    } else {
        alignment_.outcome = Alignment::Outcome::no_match;
    }
}

std::pair<Fingerprints, Fingerprints> Aligner::read_pair(long long first, long long count, long long offset) {
    Fingerprints test_part = read(cancel_, AlignSide::test, first, count);
    Fingerprints reference_part = read(cancel_, AlignSide::reference, std::max(0LL, first - offset), count);
    return std::pair(std::move(test_part), std::move(reference_part));
}

// Scans frame-by-frame inward from `from` (opening) or `to` (ending) up to
// `part_share` of the video to locate the exact boundary of any mismatched
// opening/ending. Stops after the first window if no mismatch was seen and no
// drift was suspected (avoids reading far into dim/low-detail fades).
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
            break;  // no mismatch in the initial window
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
            break;  // reached EOF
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
            break;  // no mismatch in the initial window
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
    // If halving narrowed a mismatched opening/ending, start the frame-by-frame scan there.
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
    // Valid edge if it settled into matching body frames, or saw no mismatch when none was expected.
    const bool head_found = head.settled || (head_from == test_lo_ && head.frame == test_lo_);
    const bool tail_found = tail.settled || (tail_to == alignment_.test_frames && tail.frame == tail_to);
    if (!head_found || !tail_found || head.frame >= tail.frame) {
        // Mismatch extended beyond allowed opening/ending share or never settled: cannot align.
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
    if (const std::optional<Leads> leads = alignment_leads(alignment_)) {
        // Overlapping test frames after leads and trimmed opening/ending.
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

}  // namespace vml
