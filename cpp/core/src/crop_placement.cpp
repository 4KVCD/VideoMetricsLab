// Pair crop placement (crop_detect.h): locates where the test video's picture
// sits inside the source frame using detected boxes or content matching.

#include "vml/crop_detect.h"

#include <algorithm>
#include <cstddef>
#include <exception>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "crop_detect_parts.h"
#include "vml/app_log.h"
#include "vml/decoding_trust.h"
#include "vml/joining_thread.h"
#include "vml/picture_placement.h"
#include "vml/sha256.h"

namespace vml {

using namespace crop_parts;

namespace crop_parts {

// Builds a cache key for a pair's content-placement decision using both files
// and a digest of the candidate places. Returns nullopt if either file can't be stat'd.
std::optional<PlacementKey> placement_key(const VideoInfo& source, const VideoInfo& test, const CropBox& test_picture,
                                          const std::vector<CropBox>& places) {
    std::optional<AnswerKey> source_key = answer_key(source, source.duration);
    std::optional<AnswerKey> test_key = answer_key(test, test.duration);
    if (!source_key || !test_key) {
        return std::nullopt;
    }
    Sha256 digest;
    for (const CropBox& place : places) {
        const std::string text = box_text(place) + "|";
        digest.update(text.data(), text.size());
    }
    std::string weighed = box_text(test_picture) + "|" + std::to_string(places.size()) + " places|" +
                          digest.hexdigest().substr(0, 16);
    return PlacementKey{std::move(*source_key), std::move(*test_key), std::move(weighed)};
}

}  // namespace crop_parts

namespace {

// Candidate source placements for a pair when detected boxes alone are ambiguous
// or may be shifted by a few lines (picture_placement.h).
struct Placing {
    CropBox test_picture;
    std::optional<CropBox> test_crop;
    std::vector<CropBox> places;  // empty when boxes alone determine the crops
    // True when `places` are shifted_places around source_box (keep source_box unless pictures clearly pick a shift).
    bool shifts = false;
};

// Cheap pre-check for whether the test video may have been cropped a few lines
// off the source's picture: true if the test has > thin_edge dark lines (cut or
// passed over) outside `test_picture` on any edge, or if findings are unavailable.
bool may_be_shifted(const VideoInfo& test, const CropBox& test_picture, int test_width, int test_height) {
    const std::optional<CropAnswer> answer = held_crop_answer(test);
    if (!answer || !answer->findings || answer->findings->too_few || !answer->findings->passed_over) {
        return true;
    }
    const BarEdges& taken = answer->findings->taken;
    const BarEdges& passed = *answer->findings->passed_over;
    const int top = taken.top + passed.top - test_picture.y;
    const int bottom = taken.bottom + passed.bottom - (test_height - test_picture.y - test_picture.h);
    const int left = taken.left + passed.left - test_picture.x;
    const int right = taken.right + passed.right - (test_width - test_picture.x - test_picture.w);
    return std::max({top, bottom, left, right}) > thin_edge;
}

Placing placing_of(CropMode mode, const VideoInfo& source, const VideoInfo& test, const CropBox& source_box,
                   const std::optional<CropBox>& test_box) {
    const auto [source_width, source_height] = source.frame_size();
    const auto [test_width, test_height] = test.frame_size();
    Placing placing;
    if (std::min({source_width, source_height, test_width, test_height}) <= 0) {
        return placing;
    }
    if (mode == CropMode::source_only) {
        placing.test_picture = CropBox{test_width & ~1, test_height & ~1, 0, 0};
        if (!placing.test_picture.is_noop(test_width, test_height)) {
            placing.test_crop = placing.test_picture;
        }
    } else if (mode == CropMode::automatic && test_box) {
        placing.test_picture = *test_box;
        placing.test_crop = *test_box;
    } else {
        return placing;
    }
    placing.places = unscaled_places(source_width, source_height, test_width, test_height, source_box,
                                     placing.test_picture);
    // If the test picture matches source_box's size, check for a small crop
    // offset (mistyped crop coordinates) only when test edge findings warrant it.
    if (placing.places.size() == 1 && may_be_shifted(test, placing.test_picture, test_width, test_height)) {
        std::vector<CropBox> shifts = shifted_places(source_width, source_height, test_width, test_height,
                                                     source_box, placing.test_picture);
        if (!shifts.empty()) {
            placing.places = std::move(shifts);
            placing.shifts = true;
        }
    }
    // For scaled encodes where the whole test frame is the picture (Source-only,
    // or Auto with no test bars), consider scaled candidate placements.
    if (placing.places.empty() &&
        (mode == CropMode::source_only || test_box->is_noop(test_width, test_height))) {
        placing.places = scaled_places(source_width, source_height, test_width, test_height, source_box);
    }
    return placing;
}

// Returns the source-frame rectangle covered by the test frame for `place`.
CropBox shown_by_the_test(const CropBox& place, const CropBox& test_picture, int test_width, int test_height) {
    if (place.w == test_picture.w && place.h == test_picture.h) {
        return CropBox{test_width, test_height, place.x - test_picture.x, place.y - test_picture.y};
    }
    return place;
}

// Result of content-based placement: `decision` is nullopt if pictures couldn't
// be decoded; `lasting` is true if the result should be persisted to disk.
struct Decided {
    std::optional<Placement> decision;
    bool lasting = false;
};

// Decodes 3 frames (at 25%, 50%, 75% of the shorter video) from both videos in
// parallel and picks the candidate in `placing.places` that matches best.
Decided decide_by_content(const std::string& ffmpeg, const VideoInfo& source, const VideoInfo& test,
                          const Placing& placing, const CancelToken& cancel,
                          const std::optional<std::string>& source_hwaccel,
                          const std::optional<std::string>& test_hwaccel, const std::string& scale_algorithm) {
    const double duration = std::min(source.duration, test.duration);
    const std::vector<double> times{duration / 4, duration / 2, duration * 3 / 4};
    // Decode both videos concurrently (~2x faster); join before propagating cancellation.
    std::vector<LumaPicture> pictures[2];
    std::exception_ptr errors[2];
    const auto decode = [&](int index, const VideoInfo& info, const std::optional<std::string>& hwaccel) {
        try {
            pictures[index] = content_pictures(ffmpeg, info, times, cancel, hwaccel, scale_algorithm);
        } catch (...) {
            errors[index] = std::current_exception();
        }
    };
    {
        JoiningThread reference([&] {
            app_log::set_thread_name("crop-reference");
            decode(0, source, source_hwaccel);
        });
        decode(1, test, test_hwaccel);
    }
    cancel.throw_if_cancelled();
    // On decode failure, don't persist to disk; for shift checks, cache an
    // inconclusive result in-memory so later callers don't repeat the slow decode.
    const Decided undecoded{placing.shifts ? std::optional<Placement>(std::in_place) : std::nullopt, false};
    for (const std::exception_ptr& error : errors) {
        if (!error) {
            continue;
        }
        try {
            std::rethrow_exception(error);
        } catch (const Cancelled&) {
            throw;
        } catch (const std::exception& failure) {
            logger.info(std::string("Black bars: the pictures to place the test video by could not be decoded: ") +
                        failure.what());
        } catch (...) {
            logger.info("Black bars: the pictures to place the test video by could not be decoded");
        }
        return undecoded;
    }
    if (pictures[0].empty() || pictures[1].empty()) {  // (a preview that came back empty may decode on another try)
        logger.info("Black bars: the pictures to place the test video by could not be decoded");
        return undecoded;
    }
    // Don't persist across sessions if decoded on a GPU that was distrusted during the run.
    const bool spoiled = (source_hwaccel || test_hwaccel) && gpu_decoding_distrusted().has_value();
    return {place_shown(pictures[0], pictures[1], placing.test_picture, placing.places, placing.shifts), !spoiled};
}

// Cached/deduplicated wrapper around decide_by_content. Returns nullopt if
// either video is unseekable or pictures are inconclusive. Throws Cancelled.
std::optional<std::size_t> place_by_content(const std::string& ffmpeg, const VideoInfo& source,
                                            const VideoInfo& test, const Placing& placing,
                                            const CancelToken& cancel,
                                            const std::optional<std::string>& source_hwaccel,
                                            const std::optional<std::string>& test_hwaccel,
                                            const std::string& scale_algorithm) {
    const auto seekable = [](const VideoInfo& info) {
        return info.duration > 0 && !(info.timed_raw && info.format_name != "rawvideo" && !samples_through_the_app(info));
    };
    if (!seekable(source) || !seekable(test)) {
        return std::nullopt;
    }
    const auto decide = [&] {
        return decide_by_content(ffmpeg, source, test, placing, cancel, source_hwaccel, test_hwaccel,
                                 scale_algorithm);
    };
    const std::optional<PlacementKey> key = placement_key(source, test, placing.test_picture, placing.places);
    if (!key) {
        return decide().decision.value_or(std::nullopt);
    }
    if (const std::optional<Placement> kept = claim_placement(*key, cancel)) {
        return *kept;
    }
    Decided decided;
    try {
        decided = decide();
    } catch (...) {
        settle_placement(*key, std::nullopt, false);  // the callers waiting decide it themselves
        throw;
    }
    settle_placement(*key, decided.decision, decided.lasting);
    return decided.decision.value_or(std::nullopt);
}

}  // namespace

std::optional<CropBox> source_own_crop(const CropChoice& choice, const std::string& ffmpeg, const VideoInfo& source,
                                       const CancelToken& cancel, const std::optional<std::string>& hwaccel,
                                       const std::string& scale_algorithm) {
    if (choice.mode == CropMode::manual) {
        return box_from_edges(choice.source, source, "the source");
    }
    if (!detects_black_bars(choice.mode)) {
        return std::nullopt;
    }
    return detect_crop(ffmpeg, source, cancel, hwaccel, scale_algorithm);
}

std::pair<std::optional<CropBox>, std::optional<CropBox>> crops_for(const CropChoice& choice, const std::string& ffmpeg,
                                                                    const VideoInfo& source,
                                                                    const VideoInfo& distorted,
                                                                    const CancelToken& cancel,
                                                                    const std::optional<std::string>& source_hwaccel,
                                                                    const std::optional<std::string>& distorted_hwaccel,
                                                                    const std::string& scale_algorithm) {
    switch (choice.mode) {
    case CropMode::none:
        return {};
    case CropMode::manual:
        return {box_from_edges(choice.source, source, "the source"),
                box_from_edges(choice.test, distorted, "the test video")};
    case CropMode::source_only: {  // (the run's settings line says so: "black bars source")
        const CropBox source_box = detect_crop(ffmpeg, source, cancel, source_hwaccel, scale_algorithm);
        return crops_placed(choice.mode, ffmpeg, source, distorted, source_box, std::nullopt, cancel, source_hwaccel,
                            distorted_hwaccel, scale_algorithm);
    }
    case CropMode::automatic:
        break;
    }
    const auto [source_box, distorted_box] =
        detect_pair(ffmpeg, source, distorted, cancel, source_hwaccel, distorted_hwaccel, scale_algorithm);
    const auto crops = crops_placed(choice.mode, ffmpeg, source, distorted, source_box, distorted_box, cancel,
                                    source_hwaccel, distorted_hwaccel, scale_algorithm);
    if (crops.first != source_box || crops.second != distorted_box) {
        logger.info("Black bars: the picture both videos show is " + box_text(*crops.first) + " of the source and " +
                    box_text(*crops.second) + " of the test video (detected: " + box_text(source_box) + " and " +
                    box_text(distorted_box) + ")");
    }
    return crops;
}

std::pair<std::optional<CropBox>, std::optional<CropBox>> crops_from_detected(CropMode mode, bool resolution_test,
                                                                              const VideoInfo& source,
                                                                              const VideoInfo& test,
                                                                              const CropBox& source_box,
                                                                              const std::optional<CropBox>& test_box) {
    if (resolution_test) {
        return {source_box, source_box};
    }
    if (mode == CropMode::source_only) {
        return {source_box, test_crop_beside_source_box(source_box, test)};
    }
    return common_picture(source, test, source_box, test_box);
}

bool placed_by_content(CropMode mode, const VideoInfo& source, const VideoInfo& test, const CropBox& source_box,
                       const std::optional<CropBox>& test_box) {
    return placing_of(mode, source, test, source_box, test_box).places.size() > 1;
}

std::pair<std::optional<CropBox>, std::optional<CropBox>> crops_placed(
    CropMode mode, const std::string& ffmpeg, const VideoInfo& source, const VideoInfo& test,
    const CropBox& source_box, const std::optional<CropBox>& test_box, const CancelToken& cancel,
    const std::optional<std::string>& source_hwaccel, const std::optional<std::string>& test_hwaccel,
    const std::string& scale_algorithm) {
    const auto by_the_boxes = crops_from_detected(mode, false, source, test, source_box, test_box);
    const Placing placing = placing_of(mode, source, test, source_box, test_box);
    if (placing.places.empty()) {
        return by_the_boxes;
    }
    const std::optional<std::size_t> chosen =
        placing.places.size() == 1 ? std::optional<std::size_t>(0)
                                   : place_by_content(ffmpeg, source, test, placing, cancel, source_hwaccel,
                                                      test_hwaccel, scale_algorithm);
    const auto [source_width, source_height] = source.frame_size();
    const auto [test_width, test_height] = test.frame_size();
    if (placing.shifts && chosen.value_or(0) == 0) {
        if (!chosen) {
            logger.info("Black bars: whether the test video's picture (" + box_text(placing.test_picture) +
                        ") was cut a few lines off the source's could not be told from the two videos' pictures; "
                        "compared as the black bars place it");
        }
        return by_the_boxes;  // the box, or the pictures cannot say it is not: as the boxes alone
    }
    if (!chosen) {
        logger.warning("Black bars: where the test video's picture (" + box_text(placing.test_picture) +
                       ") sits in the source's frame could not be told from the two videos' pictures (" +
                       std::to_string(placing.places.size()) + " places fit its black bars); comparing " +
                       (by_the_boxes.first ? box_text(*by_the_boxes.first) : std::string("the whole frame")) +
                       " of the source. If that is wrong, set the crops with " +
                       "--source-crop and --test-crop, or Black bars > Manual.");
        return by_the_boxes;
    }
    const CropBox& place = placing.places[*chosen];
    if (place.is_noop(source_width, source_height)) {
        return by_the_boxes;  // the whole frame, scaled: what the boxes alone give
    }
    const CropBox shown = shown_by_the_test(place, placing.test_picture, test_width, test_height);
    const std::optional<std::pair<CropBox, CropBox>> shared =
        shared_within(source_box, placing.test_picture, test_width, test_height, shown);
    if (!shared) {
        return by_the_boxes;
    }
    const std::pair<std::optional<CropBox>, std::optional<CropBox>> placed{
        shared->first, shared->second.is_noop(test_width, test_height) && !placing.test_crop
                           ? std::nullopt
                           : std::optional(shared->second)};
    if (placing.shifts) {
        logger.warning("Black bars: the test video's picture sits at " + box_text(place) + " of the source's frame, " +
                       "not at its picture's " + box_text(source_box) +
                       ", as the two videos' pictures show: the encode was cut a few lines off the source's picture");
    } else if (placing.places.size() > 1) {
        logger.info("Black bars: the test video's picture sits at " + box_text(place) + " of the source's frame, " +
                    "as its pictures show (" + std::to_string(placing.places.size()) + " places fit its black bars)");
    }
    return placed;
}

bool crops_need_pictures(CropMode mode, const VideoInfo& source, const VideoInfo& test,
                         const std::optional<CropBox>& source_box, const std::optional<CropBox>& test_box) {
    const bool source_only = mode == CropMode::source_only;
    if (test.path == source.path || !source_box || (!source_only && !test_box)) {
        return false;
    }
    return placed_by_content(mode, source, test, *source_box, source_only ? std::nullopt : test_box);
}

std::pair<std::optional<CropBox>, std::optional<CropBox>> crops_of_files(
    CropMode mode, const VideoInfo& source, const VideoInfo& test, const std::optional<CropBox>& source_box,
    const std::optional<CropBox>& test_box, const std::string* ffmpeg, const CancelToken* cancel) {
    if (test.path == source.path) {
        return {source_box, test_box};
    }
    const bool source_only = mode == CropMode::source_only;
    if (!source_box) {
        return source_only ? std::pair<std::optional<CropBox>, std::optional<CropBox>>{}
                           : common_picture(source, test, source_box, test_box);
    }
    if (!source_only && !test_box) {
        return common_picture(source, test, source_box, test_box);
    }
    // (Source only places the test's full frame: its own box plays no part.)
    const std::optional<CropBox> placed_test_box = source_only ? std::nullopt : test_box;
    if (ffmpeg == nullptr && placed_by_content(mode, source, test, *source_box, placed_test_box)) {
        return crops_from_detected(mode, false, source, test, *source_box, placed_test_box);
    }
    const CancelToken none;
    return crops_placed(mode, ffmpeg != nullptr ? *ffmpeg : "", source, test, *source_box, placed_test_box,
                        cancel != nullptr ? *cancel : none, std::nullopt, std::nullopt, "");
}

std::optional<PictureShift> compared_picture_shift(CropMode mode, const VideoInfo& source, const VideoInfo& test,
                                                   const std::optional<CropBox>& source_crop,
                                                   const std::optional<CropBox>& test_crop) {
    if ((mode != CropMode::automatic && mode != CropMode::source_only) || !source_crop || source.scaled_to ||
        test.scaled_to || !test_crop) {
        return std::nullopt;
    }
    // Fast size/crop pre-filter before touching the cache (called per finished UI row).
    const auto [source_width, source_height] = source.frame_size();
    const auto [test_width, test_height] = test.frame_size();
    const bool smaller = test_width < source_width || test_height < source_height;
    const int most_cut = std::max({test_crop->x, test_crop->y, test_width - test_crop->x - test_crop->w,
                                   test_height - test_crop->y - test_crop->h});
    if (!smaller || most_cut <= thin_edge) {
        return std::nullopt;
    }
    const std::optional<CropAnswer> detected = kept_crop_answer(source);
    if (!detected) {
        return std::nullopt;
    }
    return picture_shift(detected->box, *source_crop, *test_crop, test_width, test_height);
}

}  // namespace vml
