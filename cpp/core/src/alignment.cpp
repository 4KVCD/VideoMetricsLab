#include "vml/alignment.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <ios>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>
#include <utility>

#include "alignment_parts.h"
#include "vml/compared_range.h"
#include "vml/geometry.h"
#include "vml/number_format.h"
#include "vml/python_json.h"
#include "vml/sha256.h"
#include "vml/temp_files.h"
#include "vml/time_format.h"
#include "vml/video.h"

namespace vml {

using namespace alignment_parts;

namespace {

// How long `frames` last: to a tenth of a second from a second ("13.6 s"), to the millisecond below
// ("0.042 s": a frame or two).
std::string seconds_text(long long frames, double fps) {
    const double seconds = fps > 0 ? static_cast<double>(std::llabs(frames)) / fps : 0.0;
    return format_fixed(seconds, seconds >= 1.0 ? 1 : 3) + " s";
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

std::string_view not_ruled_out_word(Alignment::NotRuledOut why) {
    switch (why) {
        case Alignment::NotRuledOut::too_short:
            return "too_short";
        case Alignment::NotRuledOut::no_index:
            return "no_index";
        case Alignment::NotRuledOut::other:
            return "other";
        case Alignment::NotRuledOut::no:
            break;
    }
    return "";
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

bool found_no_place(const Alignment& alignment) {
    return alignment.outcome == Alignment::Outcome::no_match ||
           (alignment.outcome == Alignment::Outcome::uncertain && std::ranges::none_of(alignment.windows, trusted));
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

std::optional<Leads> alignment_leads(const Alignment& alignment) {
    if (alignment.outcome == Alignment::Outcome::aligned) {
        return Leads{};
    }
    if (alignment.outcome != Alignment::Outcome::offset || alignment.offset == 0) {
        return std::nullopt;
    }
    return Leads{-alignment.offset, alignment.offset};
}

std::optional<ComparedRange> aligned_range(const Alignment& alignment, const VideoInfo& reference,
                                           const VideoInfo& test) {
    const std::optional<Leads> leads = alignment_leads(alignment);
    if (!leads) {
        return std::nullopt;
    }
    // From the leads, or past an opening left out: the test's frame `first`, the reference's beside it.
    const long long first = std::max(leads->test, alignment.head_frames);
    const long long reference_first = first - leads->shift();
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

namespace {

// Why a test that was not found may be in the reference all the same, as alignment_message begins.
std::string not_ruled_out_text(const Alignment& alignment) {
    switch (alignment.not_ruled_out) {
        case Alignment::NotRuledOut::too_short:
            return "Not sure: no part of the reference looks like this video, but at " +
                   seconds_text(alignment.test_frames, alignment.fps) + " it is too short to rule the reference out.";
        case Alignment::NotRuledOut::no_index:
            return "Not sure: this video was not found near the reference's start, and the reference's file has no "
                   "index to look further in it by.";
        case Alignment::NotRuledOut::no:
        case Alignment::NotRuledOut::other:
            break;
    }
    return "Not sure: this video was not found in the reference, but not every part of the reference could be ruled "
           "out.";
}

}  // namespace

std::string alignment_message(const Alignment& alignment) {
    // Times and numbers only in what changes, so that the window finds each sentence among its
    // translations (tr_message); the frames are in the JSON.
    const double fps = alignment.fps;
    const bool lined_up =
        alignment.outcome == Alignment::Outcome::aligned || alignment.outcome == Alignment::Outcome::offset;
    const std::string scored = format_hms(fps > 0 ? static_cast<double>(alignment.common_frames) / fps : 0.0, 3);
    // A part left out (another opening or ending): said first, the offset is in the leads.
    const std::optional<Leads> leads = alignment_leads(alignment);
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
            if (alignment.found_at.size() > 1) {
                // By their frames: around a time the other may be found again, where the two are close (a loop).
                const auto place = [&](std::size_t i) {
                    return time_text(alignment.found_at[i], fps) + " (frame " + std::to_string(alignment.found_at[i]) +
                           ")";
                };
                return "It lines up with more than one place in the reference, at " + place(0) + " and at " + place(1) +
                       ": a scene that comes twice. Type the frame of the one you mean in the reference's Lead. Not "
                       "scored.";
            }
            if (alignment.not_ruled_out != Alignment::NotRuledOut::no) {
                return not_ruled_out_text(alignment) +
                       " If it is from this reference, type where it starts in the reference's Lead, as a time (8:00, "
                       "say), and run it again; if it is not, choose another reference. Not scored.";
            }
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
                {"searched_whole_reference", alignment.searched_whole},
                {"found_at_frames", alignment.found_at},
                {"not_ruled_out", alignment.not_ruled_out == Alignment::NotRuledOut::no
                                      ? Json(nullptr)
                                      : Json(not_ruled_out_word(alignment.not_ruled_out))}};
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
        alignment.found_at = json.value("found_at_frames", std::vector<long long>{});
        if (const auto why = json.find("not_ruled_out"); why != json.end() && why->is_string()) {
            for (const Alignment::NotRuledOut each :
                 {Alignment::NotRuledOut::too_short, Alignment::NotRuledOut::no_index, Alignment::NotRuledOut::other}) {
                if (not_ruled_out_word(each) == why->get<std::string>()) {
                    alignment.not_ruled_out = each;
                }
            }
        }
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
    if (!document.is_object()) {
        return std::nullopt;
    }
    // Compared as it is: value("format", "") throws where it is no text.
    const auto format = document.find("format");
    if (format == document.end() || *format != "alignment-1" || !document.contains("alignment")) {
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
