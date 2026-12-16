// The crops of a pair (crop_detect.h): where the test video's picture sits in the
// source's, by their boxes or their pictures, and what is cut from each.

#include "vml/crop_detect.h"

#include <algorithm>
#include <cstddef>
#include <exception>
#include <optional>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "crop_detect_parts.h"
#include "vml/app_log.h"
#include "vml/decoding_trust.h"
#include "vml/picture_placement.h"
#include "vml/sha256.h"

namespace vml {

using namespace crop_parts;

namespace crop_parts {

// A pair's key for its decision (PlacementKey): the places weighed as the
// test's picture, their count and a digest of them all (a shift's are 33);
// nothing where a file cannot be identified (then nothing is kept).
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

// Where a pair's detected boxes leave the test video's picture
// (`test_picture`: its box, or for Source only its frame but an odd line)
// more than one place in the source's frame, or one the boxes alone do not
// find (picture_placement.h); `test_crop` what the run cuts from the test.
struct Placing {
    CropBox test_picture;
    std::optional<CropBox> test_crop;
    std::vector<CropBox> places;  // empty: the boxes decide alone
    // The places are the source's box and its shifts (shifted_places): the box
    // unless the pictures clearly show another, said nothing of otherwise.
    bool shifts = false;
};

// Whether the test video may have been cut its picture's size a few lines off
// the source's box (shifted_places), as its own black bars tell at no cost:
// such an encode keeps that many lines of the source's bars on one edge, dark
// lines in its frame where the source has picture. Its detection counted them
// (BarFindings: the bars it cut, and the dark lines at the top or bottom its
// rule passed over, under a hundredth of the height); more than thin_edge of
// them past the test's picture (`test_picture`) on any edge says it may.
// Unknown says it may too, and the pictures decide as before: no answer held
// for the test (Source only detects none in it), one from too few pictures, or
// one kept by a build before the passed-over lines were counted.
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
    // The test's picture the source's box's size: an encode cut to the bars, or
    // cut that size a few lines off them (a crop's offset mistyped), which the
    // boxes alone would compare line against another line. Only where its
    // edges show it may be: the usual encode, cut to the bars, decodes nothing.
    if (placing.places.size() == 1 && may_be_shifted(test, placing.test_picture, test_width, test_height)) {
        std::vector<CropBox> shifts = shifted_places(source_width, source_height, test_width, test_height,
                                                     source_box, placing.test_picture);
        if (!shifts.empty()) {
            placing.places = std::move(shifts);
            placing.shifts = true;
        }
    }
    // A scaled encode's whole frame is its picture: Source only's test picture
    // always, Auto's when no bars were found in the test.
    if (placing.places.empty() &&
        (mode == CropMode::source_only || test_box->is_noop(test_width, test_height))) {
        placing.places = scaled_places(source_width, source_height, test_width, test_height, source_box);
    }
    return placing;
}

// The part of the source's frame the test's frame shows where its picture
// is `place`: unscaled, the test's frame around it; scaled, the place itself
// (the test's whole frame its picture).
CropBox shown_by_the_test(const CropBox& place, const CropBox& test_picture, int test_width, int test_height) {
    if (place.w == test_picture.w && place.h == test_picture.h) {
        return CropBox{test_width, test_height, place.x - test_picture.x, place.y - test_picture.y};
    }
    return place;
}

// What the pictures of place_by_content decide: nothing where none is kept
// (they could not be decoded, and another try may decode them), and whether
// the store keeps it.
struct Decided {
    std::optional<Placement> decision;
    bool lasting = false;
};

// Which of the places the test's picture shows, from pictures of both videos
// at a quarter, half and three quarters of the shorter one (the same frames
// of each, as -ss counts from each file's start): place_shown. Throws Cancelled.
Decided decide_by_content(const std::string& ffmpeg, const VideoInfo& source, const VideoInfo& test,
                          const Placing& placing, const CancelToken& cancel,
                          const std::optional<std::string>& source_hwaccel,
                          const std::optional<std::string>& test_hwaccel, const std::string& scale_algorithm) {
    const double duration = std::min(source.duration, test.duration);
    const std::vector<double> times{duration / 4, duration / 2, duration * 3 / 4};
    // Both videos' pictures at once, as detect_pair's previews: two decoders,
    // in about half the time. Both are waited for before a cancel is thrown.
    std::vector<LumaPicture> pictures[2];
    std::exception_ptr errors[2];
    const auto decode = [&](int index, const VideoInfo& info, const std::optional<std::string>& hwaccel) {
        try {
            pictures[index] = content_pictures(ffmpeg, info, times, cancel, hwaccel, scale_algorithm);
        } catch (...) {
            errors[index] = std::current_exception();
        }
    };
    std::thread reference([&] {
        app_log::set_thread_name("crop-reference");
        decode(0, source, source_hwaccel);
    });
    decode(1, test, test_hwaccel);
    reference.join();
    cancel.throw_if_cancelled();
    // Pictures that could not be decoded: not kept (another try may decode them), but among shifts (where the box
    // stands without them) kept in this process: each later caller of the pair (alignment, the run, stills) would
    // wait for the same slow decode again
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
    // Not kept between sessions where a GPU decoded them while its decoding was being found wrong (as detect_crop's
    // answers): the run is made again on the CPU
    const bool spoiled = (source_hwaccel || test_hwaccel) && gpu_decoding_distrusted().has_value();
    return {place_shown(pictures[0], pictures[1], placing.test_picture, placing.places, placing.shifts), !spoiled};
}

// decide_by_content's decision, once per pair: kept in this process and in the
// store (claim_placement), so that neither a later caller nor a later session
// decodes the pictures again, and a caller deciding it now is waited for.
// Nothing where the pictures do not say, or none can be had (a raw stream
// without times, a video of unknown duration). Throws Cancelled.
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
    // The sizes rule out nearly every pair, with no file looked at (the window asks for each finished row): a
    // shifted encode's frame is smaller than the source's, and the lines of bars it kept were cut to compare it.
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
