#include "vml/frame_pairing.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <future>
#include <map>
#include <memory>
#include <mutex>
#include <utility>

#include "vml/app_log.h"
#include "vml/ffprobe.h"
#include "vml/platform/system.h"

namespace vml {

namespace {

const app_log::Logger logger("vml.frame_pairing");

// 132985 as "132,985".
std::string with_thousands(long long number) {
    std::string digits = std::to_string(std::llabs(number));
    for (int at = static_cast<int>(digits.size()) - 3; at > 0; at -= 3) {
        digits.insert(static_cast<std::size_t>(at), ",");
    }
    return number < 0 ? "-" + digits : digits;
}

// The frames a video's length holds at its frame rate; 0 when not known.
long long length_frames(const VideoInfo& video) {
    if (video.length_seconds() <= 0 || video.fps <= 0) {
        return 0;
    }
    return std::llround(video.length_seconds() * video.fps);
}

// The first frame a ranged run's scores start at (their provenance's
// range_frames, frame_range.h); nothing for scores of the whole videos.
std::optional<long long> range_start(const FrameMetricResult& metric) {
    const auto marked = metric.provenance.parameters.find("range_frames");
    if (marked == metric.provenance.parameters.end()) {
        return std::nullopt;
    }
    const nlohmann::json frames = nlohmann::json::parse(marked->second, nullptr, false);
    if (!frames.is_array() || frames.empty() || !frames[0].is_number_integer()) {
        return 0LL;  // a range, from where not known
    }
    return frames[0].get<long long>();
}

// The frame pairs a ranged run compared: of the frame metric whose scores
// reach furthest, those from its range's start (a range keeps whole-video
// frame numbers). Nothing when no frame metric's scores are of a range.
std::optional<long long> ranged_pairs(const ComparisonResult& result) {
    std::optional<long long> pairs;
    long long reach = 0;
    for (const std::string& key : result.metric_results.keys()) {
        const FrameMetricResult* metric = result.metric_results.frame(key);
        if (metric == nullptr || metric->frame.empty()) {
            continue;
        }
        const std::optional<long long> start = range_start(*metric);
        if (!start) {
            continue;
        }
        const std::vector<int>& frames = metric->frame;
        const long long step = frames.size() > 1 ? std::max(1, frames[1] - frames[0]) : 1;
        const long long end = frames.back() + step;
        if (!pairs || end > reach) {
            reach = end;
            pairs = std::max(0LL, end - *start);
        }
    }
    return pairs;
}

// Whether each frame metric scored one frame alone, which shows no step.
bool one_frame_scored(const ComparisonResult& result) {
    bool any = false;
    for (const std::string& key : result.metric_results.keys()) {
        const FrameMetricResult* metric = result.metric_results.frame(key);
        if (metric == nullptr || metric->frame.empty()) {
            continue;
        }
        if (metric->frame.size() > 1) {
            return false;
        }
        any = true;
    }
    return any;
}

}  // namespace

bool FramesShort::different_lengths() const {
    return source_length && test_length && std::llabs(*source_length - *test_length) > 1;
}

bool FramesShort::undecoded() const { return counted() && scored_pairs + 1 < std::min(*source_frames, *test_frames); }

bool FramesShort::in_step() const {
    if (!counted() || undecoded()) {
        return false;
    }
    if (*source_frames == *test_frames) {
        return true;
    }
    if (!different_lengths()) {
        return false;
    }
    const bool source_fewer = *source_frames < *test_frames;
    const long long fewer_lacks = source_fewer ? *source_length - *source_frames : *test_length - *test_frames;
    const long long other_lacks = source_fewer ? *test_length - *test_frames : *source_length - *source_frames;
    return other_lacks >= fewer_lacks;
}

long long scored_frame_pairs(const ComparisonResult& result, int step) {
    long long reach = 0;
    for (const std::string& key : result.metric_results.keys()) {
        const FrameMetricResult* metric = result.metric_results.frame(key);
        if (metric == nullptr || metric->frame.empty()) {
            continue;
        }
        const std::vector<int>& frames = metric->frame;
        const long long own_step = frames.size() > 1 ? std::max(1, frames[1] - frames[0]) : std::max(1, step);
        reach = std::max(reach, frames.back() + own_step);
    }
    return reach;
}

std::optional<FramesShort> frames_short_of_lengths(const ComparisonResult& result, bool to_the_end, int step,
                                                   long long source_lead, long long test_lead) {
    if (!to_the_end || result.resample_target) {
        return std::nullopt;
    }
    source_lead = std::max(0LL, source_lead);
    test_lead = std::max(0LL, test_lead);
    const long long source = length_frames(result.source_info) - source_lead;
    const long long test = length_frames(result.distorted_info) - test_lead;
    // The pairs from the reference's lead, its frame numbers kept (with_leads). Counted from the lead
    // itself, as the lengths are: a subsampled run starts at the lead rounded up to its step, and the
    // pairs it passes over before that are the step's, not missing.
    const long long pairs = scored_frame_pairs(result, step) - source_lead;
    if (source <= 0 || test <= 0 || pairs <= 0) {
        return std::nullopt;
    }
    const long long shorter = std::min(source, test);
    if (shorter - pairs < 2) {
        return std::nullopt;
    }
    return FramesShort{.scored_pairs = pairs, .length_frames = shorter, .source_length = source, .test_length = test};
}

FramesShort count_frames_short(const FramesShort& short_of, const VideoInfo& source, const VideoInfo& test,
                               const FrameCounter& count, long long source_lead, long long test_lead) {
    // Both at once: on a network drive each count may read a whole film.
    std::future<std::optional<long long>> source_count =
        std::async(std::launch::async, [&count, &source] { return count(source); });
    const std::optional<long long> test_frames = count(test);
    const std::optional<long long> source_frames = source_count.get();
    if (!source_frames || !test_frames || *source_frames <= 0 || *test_frames <= 0) {
        // Not counted (no packet found is no count): asked again at the next run
        return short_of;
    }
    // A count below what the length holds is what is looked for (a variable
    // frame rate's gaps, frames dropped); one far above it is of something
    // else (an interlaced video's fields).
    const auto plausible = [](long long counted, const VideoInfo& video) {
        const long long expected = length_frames(video);
        return counted <= expected + std::max(10LL, static_cast<long long>(expected / 100));
    };
    FramesShort counted = short_of;
    if (!plausible(*source_frames, source) || !plausible(*test_frames, test)) {
        counted.counts_refused = true;
        return counted;
    }
    // The frames each has after its lead, as the lengths are
    counted.source_frames = *source_frames - std::max(0LL, source_lead);
    counted.test_frames = *test_frames - std::max(0LL, test_lead);
    counted.counts_refused = false;
    return counted;
}

std::string frames_short_text(const FramesShort& short_of) {
    if (short_of.in_step()) {
        return {};
    }
    std::string text = frames_short_note(short_of);
    text.front() = static_cast<char>(std::tolower(static_cast<unsigned char>(text.front())));
    if (text.back() == '.') {
        text.pop_back();  // a note on the command line ends without one
    }
    return text;
}

std::string frames_short_note(const FramesShort& short_of) {
    if (short_of.in_step() && *short_of.source_frames == *short_of.test_frames) {
        return "Only " + with_thousands(short_of.scored_pairs) + " frames were compared, while videos of this " +
               "length should have " + with_thousands(short_of.length_frames) + ", but both videos have " +
               with_thousands(*short_of.source_frames) + " frames, so they are in sync.";
    }
    if (short_of.in_step()) {
        return "Only " + with_thousands(short_of.scored_pairs) + " frames were compared, while the shorter video's " +
               "length should have " + with_thousands(short_of.length_frames) + ". The two videos are different " +
               "lengths (this video has " + with_thousands(*short_of.test_frames) + " frames, the reference " +
               with_thousands(*short_of.source_frames) + "), and the one with fewer frames is missing no more of " +
               "its length than the other, so its missing frames can be gaps both videos share: nothing suggests "
               "they are out of sync.";
    }
    if (short_of.undecoded()) {
        return "Only " + with_thousands(short_of.scored_pairs) + " frames were compared, but this video has " +
               with_thousands(*short_of.test_frames) + " frames and the reference has " +
               with_thousands(*short_of.source_frames) +
               ". No picture could be decoded for some frames of one of them, which may be damaged (a copy or "
               "download with errors). From the first such frame, each frame is compared with the wrong reference "
               "frame, so every score after that point is wrong.";
    }
    if (short_of.counted() && short_of.different_lengths()) {
        return "This video has " + with_thousands(*short_of.test_frames) + " frames for a length that should have " +
               with_thousands(*short_of.test_length) + ", and the reference " +
               with_thousands(*short_of.source_frames) + " for " + with_thousands(*short_of.source_length) +
               ". The one with fewer frames is missing more of its length than the other, so it lacks frames the "
               "other has. From the first such frame, each frame is compared with the wrong reference frame, so "
               "every score after that point is wrong. This usually happens when frames are duplicated or dropped "
               "during encoding; encoding with a variable frame rate that matches the source avoids it.";
    }
    if (short_of.counted()) {
        return "This video has " + with_thousands(*short_of.test_frames) + " frames, but the reference has " +
               with_thousands(*short_of.source_frames) +
               ", even though both are the same length. From the first point where they differ, each frame is "
               "compared with the wrong reference frame, so every score after that point is wrong. This usually "
               "happens when frames are duplicated or dropped during encoding; encoding with a variable frame rate "
               "that matches the source avoids it.";
    }
    const std::string may_be =
        "This video may be out of sync with the reference: only " + with_thousands(short_of.scored_pairs) +
        " frames were compared, but videos of this length should have " + with_thousands(short_of.length_frames) +
        ". If the scores drop suddenly partway through and stay low, this is the likely cause.";
    if (short_of.counts_refused) {
        return may_be +
               " Their frames were counted, but a count was far above what its video's length holds (an "
               "interlaced video's fields, say), so the counts can't tell.";
    }
    return may_be +
           " At least one of the files doesn't store its frame count, so to find out for sure it has to be read "
           "from start to finish: use --frame-counts on, or in the app turn on Settings > Storage > Reading "
           "videos > Confirm \"may be out of sync\" warnings by counting frames, then recalculate the video "
           "(right-click it > Recalculate selected metrics).";
}
nlohmann::ordered_json frame_pairing_json(const ComparisonResult& result) {
    const auto count = [](const std::optional<long long>& value) {
        return value ? nlohmann::ordered_json(*value) : nlohmann::ordered_json(nullptr);
    };
    const long long pairs = scored_frame_pairs(result);
    const long long source = length_frames(result.source_info);
    const long long test = length_frames(result.distorted_info);
    const long long shorter = source > 0 && test > 0 ? std::min(source, test) : 0;
    std::string status;
    std::string note;
    if (const std::optional<FramesShort>& short_of = result.frames_short) {
        status = !short_of->counted() ? "may_be_out_of_sync" : short_of->in_step() ? "in_sync" : "out_of_sync";
        note = frames_short_note(*short_of);
        return {{"status", status},
                {"note", note},
                {"compared_pairs", short_of->scored_pairs},
                {"length_frames", short_of->length_frames},
                {"reference_frames", count(short_of->source_frames)},
                {"test_frames", count(short_of->test_frames)}};
    }
    if (const std::optional<long long> ranged = ranged_pairs(result)) {
        // Only part of the videos: whatever the pairs, nothing is checked.
        return {{"status", "not_checked"},
                {"note", "Not checked: only part of the videos was compared."},
                {"compared_pairs", *ranged},
                {"length_frames", shorter > 0 ? nlohmann::ordered_json(shorter) : nlohmann::ordered_json(nullptr)},
                {"reference_frames", nullptr},
                {"test_frames", nullptr}};
    }
    if (result.resample_target) {
        status = "not_checked";
        note = "Not checked: the test video is made from the reference, frame by frame.";
    } else if (pairs <= 0) {
        status = "not_checked";
        note = "Not checked: none of the metrics scores individual frames.";
    } else if (shorter <= 0) {
        status = "not_checked";
        note = "Not checked: the length of one of the videos isn't known.";
    } else if (shorter - pairs >= 2 && one_frame_scored(result)) {
        // A subsampled run of a video shorter than its step: how far its pairs reach can't be told
        status = "not_checked";
        note = "Not checked: only one frame was scored.";
    } else if (shorter - pairs >= 2) {
        status = "not_checked";
        note = "Not checked: only part of the videos was compared.";
    } else {
        status = "no_mismatch_seen";
        note = "The number of frames compared (" + with_thousands(pairs) +
               ") matches the length of the videos, so nothing suggests they are out of sync.";
    }
    return {{"status", status},
            {"note", note},
            {"compared_pairs", pairs},
            {"length_frames", shorter > 0 ? nlohmann::ordered_json(shorter) : nlohmann::ordered_json(nullptr)},
            {"reference_frames", nullptr},
            {"test_frames", nullptr}};
}

FrameCounter container_frame_counter(std::string ffprobe, CancelToken cancel, bool read_whole_files) {
    return [ffprobe = std::move(ffprobe), cancel = std::move(cancel),
            read_whole_files](const VideoInfo& video) -> std::optional<long long> {
        try {
            if (const std::optional<long long> stated = trusted_frame_count(video.path, ffprobe, cancel)) {
                return stated;
            }
            if (!read_whole_files) {
                return std::nullopt;
            }
            return count_shown_video_packets(video.path, ffprobe, cancel);
        } catch (const Cancelled&) {
            throw;
        } catch (const std::exception& error) {
            logger.warning("The frames of " + platform::path_text(video.path) + " could not be counted: " +
                           error.what());
            return std::nullopt;
        }
    };
}

FrameCounter counting_each_file_once(FrameCounter count) {
    struct Counts {
        std::mutex mutex;
        std::map<std::filesystem::path, std::shared_future<std::optional<long long>>> by_file;
    };
    return [count = std::move(count), counts = std::make_shared<Counts>()](const VideoInfo& video) {
        std::promise<std::optional<long long>> promise;
        std::shared_future<std::optional<long long>> answer;
        bool first = false;
        {
            const std::lock_guard lock(counts->mutex);
            const auto [at, added] = counts->by_file.try_emplace(video.path);
            if (added) {
                at->second = promise.get_future().share();
                first = true;
            }
            answer = at->second;
        }
        if (first) {
            try {
                promise.set_value(count(video));
            } catch (...) {
                promise.set_exception(std::current_exception());  // Cancelled: for every one asking
            }
        }
        return answer.get();
    };
}

}  // namespace vml
