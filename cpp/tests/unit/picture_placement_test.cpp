// Where a test video's picture sits in the source's frame when the black-bar
// boxes alone cannot say (issues #18 and #20): the places the boxes leave,
// and the pictures that choose among them.
#include <gtest/gtest.h>

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <optional>
#include <string>
#include <vector>

#include "crop_detect_parts.h"
#include "test_data.h"
#include "test_scopes.h"
#include "vml/crop_detect.h"
#include "vml/picture_placement.h"

namespace vml {
namespace {

using test::video;
using Json = nlohmann::json;

// A picture of detail: every sample its own value (a fixed pseudo-random
// sequence), so a picture moved by a line is far from itself.
LumaPicture textured(int width, int height, std::uint32_t seed) {
    LumaPicture picture{width, height, std::vector<std::uint8_t>(static_cast<std::size_t>(width) * height)};
    std::uint32_t state = seed;
    for (std::uint8_t& sample : picture.luma) {
        state = state * 1664525u + 1013904223u;
        sample = static_cast<std::uint8_t>(32 + (state >> 24) % 192);
    }
    return picture;
}

// `box` of `picture`, as a picture of its own.
LumaPicture cut(const LumaPicture& picture, const CropBox& box) {
    LumaPicture part{box.w, box.h, {}};
    for (int y = 0; y < box.h; ++y) {
        const auto* line = &picture.luma[static_cast<std::size_t>(box.y + y) * picture.width + box.x];
        part.luma.insert(part.luma.end(), line, line + box.w);
    }
    return part;
}

// `picture` halved on both axes, each sample the mean of four.
LumaPicture halved(const LumaPicture& picture) {
    LumaPicture half{picture.width / 2, picture.height / 2, {}};
    for (int y = 0; y < half.height; ++y) {
        for (int x = 0; x < half.width; ++x) {
            const auto at = [&picture](int column, int row) {
                return picture.luma[static_cast<std::size_t>(row) * picture.width + column];
            };
            const int sum = at(2 * x, 2 * y) + at(2 * x + 1, 2 * y) + at(2 * x, 2 * y + 1) + at(2 * x + 1, 2 * y + 1);
            half.luma.push_back(static_cast<std::uint8_t>((sum + 2) / 4));
        }
    }
    return half;
}

// The places each kind of encode leaves: one where the boxes decide alone,
// several where only the pictures can.
TEST(PicturePlacement, TheBoxesLeaveEachPlaceTheEncodeCouldHaveBeenCutFrom) {
    const CropBox bars{1920, 800, 0, 140};
    // Cut to 1920x800 from a source whose picture ends in a dark row its detection cut (1920x798 between bars
    // above and below): the test's picture starts at row 138 or 140 of the source.
    EXPECT_EQ(unscaled_places(1920, 1080, 1920, 800, CropBox{1920, 798, 0, 140}, CropBox{1920, 800, 0, 0}),
              (std::vector<CropBox>{{1920, 800, 0, 138}, {1920, 800, 0, 140}}));
    // The dark column at the frame's edge: the kept edge can only be on the open side, one place.
    EXPECT_EQ(unscaled_places(1920, 1080, 1920, 800, CropBox{1918, 800, 0, 140}, CropBox{1920, 800, 0, 0}),
              (std::vector<CropBox>{{1920, 800, 0, 140}}));
    // Cut 16 rows into the picture: every even row from the box's top to 16 below it.
    std::vector<CropBox> overcut;
    for (int y = 140; y <= 156; y += 2) overcut.push_back({1920, 784, 0, y});
    EXPECT_EQ(unscaled_places(1920, 1080, 1920, 784, bars, CropBox{1920, 784, 0, 0}), overcut);
    // Cut deeper than deepest_cut, or the same size as the source: not a cut this looks for.
    EXPECT_TRUE(unscaled_places(1920, 1080, 1920, 700, bars, CropBox{1920, 700, 0, 0}).empty());
    EXPECT_TRUE(unscaled_places(1920, 1080, 1920, 1080, bars, bars).empty());
    // Source only, a test frame 2 rows taller than the source's box, or its size (cut to the bars, or a few rows
    // off them): decided by the pictures.
    EXPECT_TRUE(placed_by_content(CropMode::source_only, video(1920, 1080), video(1920, 802), bars, std::nullopt));
    EXPECT_TRUE(placed_by_content(CropMode::source_only, video(1920, 1080), video(1920, 800), bars, std::nullopt));
}

// An encode cut to the size of the source's picture from the wrong row (crop=1920:804:0:130 of a picture at row
// 138): the box first, then its shifts on the axis that has room; the pictures find the shift, and what the
// encode kept of the bars and lacks of the picture is said.
TEST(PicturePlacement, AnEncodeCutAFewRowsOffThePictureIsFoundAndSaid) {
    const CropBox picture{1920, 804, 0, 138};
    std::vector<CropBox> expected{picture};
    for (int y = 106; y <= 170; y += 2) {
        if (y != picture.y) expected.push_back({1920, 804, 0, y});
    }
    EXPECT_EQ(shifted_places(1920, 1080, 1920, 804, picture, CropBox{1920, 804, 0, 0}), expected);
    // A picture not the box's size, or a frame as large as the source's: no shifts
    EXPECT_TRUE(shifted_places(1920, 1080, 1920, 800, picture, CropBox{1920, 800, 0, 0}).empty());
    EXPECT_TRUE(shifted_places(1920, 1080, 1920, 1080, picture, picture).empty());

    // The pictures: a 64x48 source whose picture is rows 8-39, the encode cut 32 rows from row 4
    std::vector<LumaPicture> source;
    std::vector<LumaPicture> test;
    for (std::uint32_t seed = 1; seed <= 3; ++seed) {
        LumaPicture picture_of = textured(64, 48, seed);
        std::fill_n(picture_of.luma.begin(), 64 * 8, std::uint8_t{16});         // bars above
        std::fill(picture_of.luma.begin() + 64 * 40, picture_of.luma.end(), 16);  // and below
        source.push_back(picture_of);
        test.push_back(cut(picture_of, CropBox{64, 32, 0, 4}));
    }
    const CropBox box{64, 32, 0, 8};
    const CropBox frame{64, 32, 0, 0};
    const auto small = shifted_places(64, 48, 64, 32, box, frame);
    const auto shown = place_shown(source, test, frame, small);
    ASSERT_TRUE(shown);
    EXPECT_EQ(small.at(*shown), (CropBox{64, 32, 0, 4}));
    // Among shifts a move off the box needs each picture with detail to show it (two at least)
    EXPECT_EQ(place_shown(source, test, frame, small, true), shown);
    std::vector<LumaPicture> one_with_detail = test;  // pictures 2 and 3 flat: one picture's detail alone
    for (std::size_t index = 1; index < one_with_detail.size(); ++index) {
        std::fill(one_with_detail[index].luma.begin(), one_with_detail[index].luma.end(), std::uint8_t{80});
    }
    EXPECT_EQ(place_shown(source, one_with_detail, frame, small), shown);
    EXPECT_EQ(place_shown(source, one_with_detail, frame, small, true), std::nullopt);
    std::vector<LumaPicture> one_elsewhere = test;  // the third cut 2 rows lower: they don't all agree
    one_elsewhere[2] = cut(source[2], CropBox{64, 32, 0, 6});
    EXPECT_EQ(place_shown(source, one_elsewhere, frame, small, true), std::nullopt);
    // An encode cut right, with its coding noise, stays at the box
    std::vector<LumaPicture> at_the_box;
    for (const LumaPicture& picture_of : source) {
        LumaPicture noisy = cut(picture_of, box);
        for (std::size_t at = 0; at < noisy.luma.size(); ++at) {
            noisy.luma[at] = static_cast<std::uint8_t>(std::clamp(int(noisy.luma[at]) + int(at * 7 % 9) - 4, 0, 255));
        }
        at_the_box.push_back(noisy);
    }
    EXPECT_EQ(place_shown(source, at_the_box, frame, small, true).value_or(0), 0U);

    // Compared where they meet: the source's rows 138-933, the test's 8-803. It kept 8 rows of bars at the top
    // and lacks 8 of the picture at the bottom.
    EXPECT_EQ(picture_shift(picture, CropBox{1920, 796, 0, 138}, CropBox{1920, 796, 0, 8}, 1920, 804),
              (PictureShift{{8, 0, 0, 0}, {0, 8, 0, 0}}));
    // An encode cut to the bars, or 2 rows off them (a soft edge's row is detection's): nothing to say
    EXPECT_FALSE(picture_shift(picture, picture, CropBox{1920, 804, 0, 0}, 1920, 804));
    EXPECT_FALSE(picture_shift(picture, CropBox{1920, 802, 0, 138}, CropBox{1920, 802, 0, 2}, 1920, 804));
}

// Scaled encodes: one cut to a box that kept a thin dark column, and a whole frame whose bars are thinner than a
// sample once scaled; the first place is what the boxes alone compare.
TEST(PicturePlacement, AScaledEncodeMayShowTheBoxGrownByAThinEdge) {
    EXPECT_EQ(scaled_places(1920, 1080, 960, 400, CropBox{1918, 800, 0, 140}),
              (std::vector<CropBox>{{1918, 800, 0, 140}, {1920, 800, 0, 140}}));
    EXPECT_EQ(scaled_places(1920, 1080, 720, 404, CropBox{1920, 1076, 0, 2}),
              (std::vector<CropBox>{{1920, 1080, 0, 0}, {1920, 1076, 0, 2}}));
    // Bars a scale cannot hide, and a box the test frame's shape does not fit: the boxes decide.
    EXPECT_TRUE(scaled_places(1920, 1080, 1280, 720, CropBox{1920, 800, 0, 140}).empty());
    EXPECT_TRUE(scaled_places(1920, 1080, 960, 400, CropBox{1920, 800, 0, 140}).empty());
    // Source only takes the test's whole frame as its picture, as Auto does when it finds no bars in the test.
    EXPECT_TRUE(placed_by_content(CropMode::source_only, video(1920, 1080), video(960, 400), CropBox{1918, 800, 0, 140},
                                  std::nullopt));
}

// The pictures choose the place the test's picture was cut from, scaled or not, and say nothing where they
// cannot tell: a flat picture, or a test frame that is the source scaled rather than cut.
TEST(PicturePlacement, ThePicturesChooseThePlaceTheTestWasCutFrom) {
    const std::vector<CropBox> rows{{64, 32, 0, 6}, {64, 32, 0, 8}, {64, 32, 0, 10}};
    const CropBox whole{64, 32, 0, 0};
    std::vector<LumaPicture> source;
    std::vector<LumaPicture> test;
    for (std::uint32_t seed = 1; seed <= 3; ++seed) {
        source.push_back(textured(64, 48, seed));
        test.push_back(cut(source.back(), rows[1]));
    }
    EXPECT_EQ(place_shown(source, test, whole, rows), std::optional<std::size_t>(1));

    const std::vector<CropBox> grown{{62, 32, 0, 8}, {64, 32, 0, 8}};
    std::vector<LumaPicture> scaled;
    for (const LumaPicture& picture : source) {
        scaled.push_back(halved(cut(picture, grown[1])));
    }
    EXPECT_EQ(place_shown(source, scaled, CropBox{32, 16, 0, 0}, grown), std::optional<std::size_t>(1));

    const LumaPicture flat{64, 48, std::vector<std::uint8_t>(64 * 48, 90)};
    const LumaPicture flat_test{64, 32, std::vector<std::uint8_t>(64 * 32, 90)};
    EXPECT_EQ(place_shown({flat}, {flat_test}, whole, rows), std::nullopt);

    // 64x48 halved to 32x24 and read as a cut 8 rows into a 32x32 box: no place fits clearly.
    std::vector<LumaPicture> halves;
    for (const LumaPicture& picture : source) {
        halves.push_back(halved(picture));
    }
    const std::vector<CropBox> cuts{{32, 24, 0, 0}, {32, 24, 0, 2}, {32, 24, 0, 4}, {32, 24, 0, 6}, {32, 24, 0, 8}};
    EXPECT_EQ(place_shown(source, halves, CropBox{32, 24, 0, 0}, cuts), std::nullopt);
}

// A black-bar store (crop_detect.h) of the test's own, with videos of the test's own (files the store's keys can
// name: answer_key): the process's answers forgotten before and after.
class AnswersStore {
public:
    AnswersStore() {
        forget_crop_answers();
        set_crop_store([store = store_] { return store; });
    }
    ~AnswersStore() {
        set_crop_store({});
        forget_crop_answers();
    }
    AnswersStore(const AnswersStore&) = delete;
    AnswersStore& operator=(const AnswersStore&) = delete;

    // A 10 s video `width` x `height`, its file named `name`.
    VideoInfo video_file(const std::string& name, int width, int height) const {
        VideoInfo info = video(width, height, folder_.write(name, name));
        info.duration = 10.0;
        return info;
    }

    // An answer for `info` as the store keeps it: its box, and what it was decided from where `findings` (the
    // passed-over lines where `passed_over`)
    static Json answer(const VideoInfo& info, const CropBox& box, bool findings, std::optional<BarEdges> passed_over) {
        Json item = Json::array({key(crop_parts::answer_key(info, info.duration).value()), {box.w, box.h, box.x, box.y}});
        if (findings) {
            const auto edges = [](const BarEdges& e) { return Json::array({e.top, e.bottom, e.left, e.right}); };
            Json found = {{"decoded", 10},          {"judged", 10},        {"median", edges({})},
                          {"taken", edges({})},     {"shape_changes", false}, {"too_few", false},
                          {"found_utc", ""},        {"seconds", 0.5}};
            if (passed_over) {
                found["passed_over"] = edges(*passed_over);
            }
            item.push_back(found);
        }
        return item;
    }

    // The store holds `boxes` alone, read afresh, as by a new session.
    void keep(const Json& boxes) const {
        written_elsewhere(boxes);
        forget_crop_answers();
    }

    // The store holds `boxes` alone, as another process of the app leaves it: this one's answers stay.
    void written_elsewhere(const Json& boxes) const {
        folder_.write("black_bars.json", Json{{"version", 6}, {"boxes", boxes}}.dump());
    }

    const std::filesystem::path& file() const { return store_; }

    Json read() const {
        std::ifstream file(store_, std::ios::binary);
        return Json::parse(file);
    }

    static Json key(const crop_parts::AnswerKey& key) {
        return Json::array({key.path, key.size, key.modified_ns, key.sampled_duration, key.limit});
    }

private:
    test::Folder folder_;
    std::filesystem::path store_ = folder_ / "black_bars.json";
};

TEST(PicturePlacement, OnlyBoxesInsideTheirOwnFrameAreReused) {
    const AnswersStore store;
    struct Entry {
        VideoInfo info;
        CropBox box;
        bool reusable;
    };
    const Entry entries[] = {
        {store.video_file("left.mkv", 1920, 1080), {1800, 800, -2, 140}, false},
        {store.video_file("whole.mkv", 1919, 1079), {1919, 1079, 0, 0}, true},
        {store.video_file("top.mkv", 1920, 1080), {1800, 800, 100, -2}, false},
        {store.video_file("empty.mkv", 1920, 1080), {0, 800, 0, 140}, false},
        {store.video_file("right.mkv", 1920, 1080), {1800, 800, 122, 280}, false},
        {store.video_file("bottom.mkv", 1920, 1080), {1800, 800, 120, 282}, false},
        {store.video_file("corner.mkv", 1920, 1080), {1800, 800, 120, 280}, true},
        {store.video_file("wrapped.mkv", 1920, 1080), {1800, 800, 0, 0}, false},
    };
    Json boxes = Json::array();
    for (const auto& entry : entries) {
        boxes.push_back(AnswersStore::answer(entry.info, entry.box, false, std::nullopt));
    }
    // A large JSON offset must not wrap to zero during conversion to a native int.
    boxes.back().at(1).at(2) = 1ULL << 32;
    store.keep(boxes);
    for (auto lookup : {kept_crop_answer, crop_parts::held_crop_answer}) {
        forget_crop_answers();
        for (const auto& entry : entries) {
            SCOPED_TRACE(entry.box.as_filter());
            const auto answer = lookup(entry.info);
            EXPECT_EQ(answer.has_value(), entry.reusable);
            if (answer) {
                EXPECT_EQ(answer->box, entry.box);
            }
        }
    }
    const auto& repaired = entries[0].info;
    const CropBox picture{1800, 800, 0, 140};
    store.written_elsewhere(Json::array({AnswersStore::answer(repaired, picture, false, std::nullopt)}));
    const auto updated = kept_crop_answer(repaired);
    ASSERT_TRUE(updated);
    EXPECT_EQ(updated->box, picture);

    // A hit needs no sampling. On a miss cancellation stops detection before it opens a decoder.
    store.keep(boxes);
    CancelToken cancelled;
    cancelled.cancel();
    for (const auto& entry : entries) {
        SCOPED_TRACE(entry.box.as_filter());
        const auto detect = [&] { return detect_crop("", entry.info, cancelled, std::nullopt, "bicubic"); };
        if (entry.reusable) {
            EXPECT_EQ(detect(), entry.box);
        } else {
            EXPECT_THROW(detect(), Cancelled);
        }
    }

    // A cache hit on one side must not hide cancellation on the other.
    // The reference runs on a worker, the test on the calling thread.
    const auto& cached = entries[1].info;
    const auto& missing = entries[0].info;
    EXPECT_THROW(detect_pair("", cached, missing, cancelled, {}, {}, "bicubic"), Cancelled);
    EXPECT_THROW(detect_pair("", missing, cached, cancelled, {}, {}, "bicubic"), Cancelled);
}

// An encode cut to the source's bars (the usual one) decodes no pictures to be placed: its own black bars show no
// dark lines at an edge where the source has picture. One cut a few rows off them has them (the 8 rows its rule
// passed over), and is placed by the pictures; so is one whose answer doesn't say (kept by an older build).
TEST(PicturePlacement, OnlyAnEncodeWhoseEdgesLookShiftedDecodesPictures) {
    const AnswersStore store;
    const VideoInfo source = store.video_file("source.mkv", 1920, 1080);
    const VideoInfo test = store.video_file("test.mkv", 1920, 804);
    const CropBox picture{1920, 804, 0, 138};
    const CropBox whole{1920, 804, 0, 0};
    const auto decodes = [&](bool findings, std::optional<BarEdges> passed_over) {
        store.keep(Json::array({AnswersStore::answer(source, picture, true, BarEdges{}),
                                AnswersStore::answer(test, whole, findings, passed_over)}));
        return placed_by_content(CropMode::automatic, source, test, picture, whole);
    };
    EXPECT_FALSE(decodes(true, BarEdges{}));                // cut to the bars
    EXPECT_FALSE(decodes(true, BarEdges{2, 0, 0, 0}));      // a soft edge's line or two
    EXPECT_TRUE(decodes(true, BarEdges{8, 0, 0, 0}));       // cut from row 130: 8 rows of the source's bars
    EXPECT_TRUE(decodes(true, BarEdges{0, 8, 0, 0}));       // or from row 146
    EXPECT_TRUE(decodes(true, std::nullopt));               // an answer kept before the lines were counted
    EXPECT_TRUE(decodes(false, std::nullopt));              // or before its findings were
    // The usual encode's crops, at once and without FFmpeg: the source's box and the test's whole frame
    store.keep(Json::array({AnswersStore::answer(source, picture, true, BarEdges{}),
                            AnswersStore::answer(test, whole, true, BarEdges{})}));
    EXPECT_FALSE(crops_need_pictures(CropMode::automatic, source, test, picture, whole));
}

// Where the pictures place a test video is kept with the black-bar answers: a new session takes it from the store
// and decodes nothing (here it could not: no FFmpeg); forgetting the test video's answer forgets it too.
TEST(PicturePlacement, WhereThePicturesPlacedAnEncodeIsKeptBetweenSessions) {
    const AnswersStore store;
    const VideoInfo source = store.video_file("source.mkv", 1920, 1080);
    const VideoInfo test = store.video_file("test.mkv", 1920, 804);
    const CropBox picture{1920, 804, 0, 138};
    const CropBox whole{1920, 804, 0, 0};
    store.keep(Json::array({AnswersStore::answer(source, picture, true, BarEdges{}),
                            AnswersStore::answer(test, whole, true, BarEdges{8, 0, 0, 0})}));
    const std::vector<CropBox> places = shifted_places(1920, 1080, 1920, 804, picture, whole);
    const auto row_130 =
        std::find_if(places.begin(), places.end(), [](const CropBox& place) { return place.y == 130; });
    ASSERT_NE(row_130, places.end());
    const std::optional<crop_parts::PlacementKey> key = crop_parts::placement_key(source, test, whole, places);
    ASSERT_TRUE(key.has_value());
    crop_parts::settle_placement(*key, crop_parts::Placement(row_130 - places.begin()), true);
    EXPECT_EQ(store.read().at("placements").size(), 1U);

    forget_crop_answers();  // a new session: the store read again
    const std::string no_ffmpeg;
    const auto [source_crop, test_crop] =
        crops_of_files(CropMode::automatic, source, test, picture, whole, &no_ffmpeg);
    EXPECT_EQ(source_crop, (CropBox{1920, 796, 0, 138}));
    EXPECT_EQ(test_crop, (CropBox{1920, 796, 0, 8}));

    forget_crop_answer(test);
    EXPECT_EQ(store.read().at("placements"), Json::array());
}

// A store that cannot be read as answers are found (a virus scan holds it) is not written over with them alone: they
// wait in memory and go into it, beside what it holds, once it can be read.
TEST(PicturePlacement, AStoreThatCannotBeReadKeepsItsAnswers) {
    const AnswersStore store;
    const VideoInfo source = store.video_file("source.mkv", 1920, 1080);
    const VideoInfo test = store.video_file("test.mkv", 1920, 804);
    store.keep(Json::array({AnswersStore::answer(source, {1920, 804, 0, 138}, true, BarEdges{})}));
    const Json before = store.read();
    const auto source_key = crop_parts::answer_key(source, source.duration);
    const auto test_key = crop_parts::answer_key(test, test.duration);
    ASSERT_TRUE(source_key);
    ASSERT_TRUE(test_key);
    crop_parts::PlacementKey key{*source_key, *test_key, "first"};
    {
        const test::ReadingDenied held(store.file());
        if (!held.denied()) {
            GTEST_SKIP() << "run as root, who reads any file";
        }
        crop_parts::settle_placement(key, crop_parts::Placement(0), true);
    }
    EXPECT_EQ(store.read(), before);
    key.places = "second";
    crop_parts::settle_placement(key, crop_parts::Placement(1), true);
    const auto after = store.read();
    EXPECT_EQ(after.at("boxes"), before.at("boxes"));
    const auto& placements = after.at("placements");
    ASSERT_TRUE(placements.is_array());
    const auto from = AnswersStore::key(*source_key), to = AnswersStore::key(*test_key);
    const auto expected = Json::array({{from, to, "first", 0}, {from, to, "second", 1}});
    EXPECT_TRUE(std::is_permutation(placements.begin(), placements.end(), expected.begin(), expected.end()))
        << placements;
}

// What a compared pair's encode kept of the source's bars and lacks of its picture, at whichever edge it was cut
// past, told by the source's kept box: one that another process of the app found since this one read the store too.
TEST(PicturePlacement, AComparedEncodesShiftIsToldByTheSourcesKeptBox) {
    const AnswersStore store;
    const VideoInfo source = store.video_file("source.mkv", 1920, 1080);
    const VideoInfo test = store.video_file("test.mkv", 1920, 804);
    const CropBox picture{1920, 804, 0, 138};
    const auto shift = [&](const CropBox& source_crop, const std::optional<CropBox>& test_crop) {
        return compared_picture_shift(CropMode::automatic, source, test, source_crop, test_crop);
    };
    const auto cut_from_row_130 = [&] { return shift({1920, 796, 0, 138}, CropBox{1920, 796, 0, 8}); };
    store.keep(Json::array());
    EXPECT_EQ(cut_from_row_130(), std::nullopt);  // the source's box not known
    store.written_elsewhere(Json::array({AnswersStore::answer(source, picture, true, BarEdges{})}));
    EXPECT_EQ(cut_from_row_130(), (PictureShift{{8, 0, 0, 0}, {0, 8, 0, 0}}));
    EXPECT_EQ(shift({1920, 796, 0, 146}, CropBox{1920, 796, 0, 0}), (PictureShift{{0, 8, 0, 0}, {8, 0, 0, 0}}));
    EXPECT_EQ(shift(picture, std::nullopt), std::nullopt);  // cut to the bars
}

}  // namespace
}  // namespace vml
