// Video Compare's native playback pool (native_pool.h), with stand-ins for the decoders, the presenter and the
// soundtrack.
#include "native_pool.h"

#include <gtest/gtest.h>

#include <QCoreApplication>
#include <QTest>
#include <QWindow>

#include <condition_variable>
#include <deque>
#include <fstream>
#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

#include "test_scopes.h"
#include "video_compare_view.h"

namespace vml::app {

namespace {

// A decoder whose frames the test hands it: its thread waits until cancelled.
class FakeVideo : public NativeVideo {
public:
    FakeVideo(std::optional<std::array<float, 16>> shading, QObject* parent)
        : NativeVideo(parent), shading_(std::move(shading)) {}
    ~FakeVideo() override {
        cancel();
        wait();
    }
    void seek(int position_ms) override { sought.push_back(position_ms); }
    bool seeking() const override { return seeking_now; }
    NativeFramePtr try_pull() override {
        ++pulls;
        if (queue.empty()) {
            return nullptr;
        }
        NativeFramePtr frame = queue.front();
        queue.pop_front();
        return frame;
    }
    NativeUpdate poll() override { return {}; }
    std::optional<int> first_frame_ms() const override { return std::nullopt; }
    const std::optional<std::array<float, 16>>& shading() const override { return shading_; }
    void cancel() override {
        {
            const std::lock_guard lock(mutex_);
            stop_ = true;
        }
        stopped_.notify_all();
    }

    std::vector<int> sought;
    bool seeking_now = false;
    int pulls = 0;
    std::deque<NativeFramePtr> queue;

protected:
    void run() override {
        std::unique_lock lock(mutex_);
        stopped_.wait(lock, [this] { return stop_; });
    }

private:
    std::optional<std::array<float, 16>> shading_;
    std::mutex mutex_;
    std::condition_variable stopped_;
    bool stop_ = false;
};

// The presenter: what it was given to draw.
struct Presented {
    NativeFramePtr frame;
    NativeOutput::Placement placement;
    std::optional<std::array<float, 16>> shading;
};

class FakeOutput : public NativeOutput {
public:
    explicit FakeOutput(std::vector<Presented>& presented) : presented_(presented) {}
    void present(NativeFramePtr frame, const Placement& placement,
                 const std::optional<std::array<float, 16>>& shading) override {
        presented_.push_back({std::move(frame), placement, shading});
    }
    std::optional<QString> error() const override { return std::nullopt; }

private:
    std::vector<Presented>& presented_;
};

// A soundtrack whose clock the test sets; what it was asked to do.
class FakeSound : public Soundtrack {
public:
    std::optional<double> poll() override {
        reading = position;  // its clock's own reading: no carrying on here
        return position;
    }
    std::optional<double> reading_ms() const override { return reading; }
    bool ready() const override { return is_ready; }
    std::optional<playback::NoSound> failed() const override { return failure; }
    void set_failed(const playback::NoSound& why) override { failure = why; }
    void clear_failed() override { failure.reset(); }
    int offset_ms() const override { return 0; }
    void set_offset(int /*first_ms*/, int /*position_ms*/) override {}
    void set_playing(bool playing) override { calls.emplace_back("playing", playing ? 1 : 0); }
    void seek(int position_ms) override {
        calls.emplace_back("seek", position_ms);
        is_ready = false;
        position = position_ms;
    }
    void set_enabled(bool /*enabled*/) override {}

    double position = 520;
    std::optional<double> reading;
    bool is_ready = true;
    std::optional<playback::NoSound> failure;
    std::vector<std::pair<std::string, int>> calls;
};

NativeFramePtr frame(int width = 16, int height = 12) {
    auto made = std::make_shared<NativeFrame>();
    made->width = width;
    made->height = height;
    return made;
}

}  // namespace

class NativePoolTest : public ::testing::Test {
protected:
    // A pool of `count` test videos of 16x12 at 25 fps, at 400 ms (frame 10),
    // paused unless `playing`, on stand-ins: made by the view, as it plays a
    // pair natively.
    NativePool* make_pool(int count, bool playing = false) {
        view_ = std::make_unique<VideoCompareView>([] { return std::string("ffmpeg"); }, zoom_);
        view_->clock = [this] { return now_; };
        std::ofstream(folder_ / "source.mkv").put('\0');
        for (int index = 0; index < count; ++index) {
            FrameComparison comparison;
            comparison.source_info.path = folder_ / "source.mkv";
            comparison.source_info.width = 16;
            comparison.source_info.height = 12;
            comparison.source_info.fps = 25;
            comparison.distorted_info = comparison.source_info;
            comparison.distorted_info.path = folder_ / (std::to_string(index) + ".mkv");
            std::ofstream(comparison.distorted_info.path).put('\0');
            if (index == 1 && smaller_second_) {
                // Half the source's size, scaled up to it to be compared.
                comparison.distorted_info.width = 8;
                comparison.distorted_info.height = 6;
                comparison.scale_direction = ScaleDirection::distorted_to_source;
            }
            comparison.fps = 25;
            comparison.frame_count = 250;
            series_.push_back(comparison);
        }
        NativePool::Parts parts;
        parts.make_video = [this](const FrameComparison&, FrameSide side, const PreviewColorSettings&, int,
                                  QObject* owner) -> NativeVideo* {
            auto* video = new FakeVideo(side == FrameSide::distorted ? distorted_shading_ : std::nullopt, owner);
            videos_.push_back(video);
            sides_.push_back(side);
            return video;
        };
        parts.make_presentation = [this](PairedFrameWidget&) -> std::unique_ptr<NativeOutput> {
            return std::make_unique<FakeOutput>(presented_);
        };
        parts.make_soundtrack = [this](const FrameComparison&, int, bool) -> std::unique_ptr<Soundtrack> {
            auto sound = std::make_unique<FakeSound>();
            sound_ = sound.get();
            return sound;
        };
        view_->native_parts = [parts](const PreviewColorSettings&, QString&) { return std::optional(parts); };
        // Never FFmpeg's own answer: asked on another thread about these stand-in files, it could outlive them.
        view_->ask_repeats = [repeats = second_repeats_](const std::string&, const std::filesystem::path& file) {
            return repeats && file.stem() == "1";
        };
        EXPECT_TRUE(view_->load(series_.front(), 400, playing, {}, series_, source_native_));
        EXPECT_NE(view_->native_pool_, nullptr) << "not played natively";
        return view_->native_pool_.get();
    }

    static std::map<long long, NativeFramePtr>& frames(NativePool& pool, int index) {
        return pool.videos_.at(index).frames;
    }
    static std::map<long long, NativeFramePtr>& source_frames(NativePool& pool) { return pool.source().frames; }
    static bool choose_pair(NativePool& pool, long long target) { return pool.choose_pair(target); }
    static PairedFrameWidget* surface(const NativePool& pool) { return pool.surface_; }
    static NativePool* pool_of(const VideoCompareView& view) { return view.native_pool_.get(); }
    static std::pair<NativeFramePtr, NativeFramePtr> pair(const NativePool& pool) { return *pool.pair_; }
    static long long shown_frame(const NativePool& pool) { return pool.frame_; }
    static void set_frame(NativePool& pool, long long frame) { pool.frame_ = frame; }
    static bool audio_running(const NativePool& pool) { return pool.audio_running_; }
    static void play_on_the_clock(NativePool& pool, double now) {
        pool.playing_ = true;
        pool.buffering_ = false;
        pool.audio_running_ = true;
        pool.clock_ = {pool.frame_, now};
        pool.audio_deadline_ = now + 15;
    }
    static void set_buffering(NativePool& pool, bool buffering) { pool.buffering_ = buffering; }
    // The test video at `index` has no more frames than those queued.
    static void end_video(NativePool& pool, int index) { pool.videos_.at(index).ended = true; }
    static bool at_end(const VideoCompareView& view) { return view.at_end(); }
    static void native_tick(VideoCompareView& view) { view.native_tick(); }
    static const PlaybackStatus& last_status(const VideoCompareView& view) { return view.last_status_.value(); }
    static const std::optional<std::array<float, 16>>& shading(const NativePool& pool, int index) {
        return pool.videos_.at(index).shading;
    }
    // Until the decoders the view stopped have.
    static void wait_for_stopped(const VideoCompareView& view) { view.stopping_.wait(); }

    // The view stops its pool and waits for the stand-ins.
    void TearDown() override { view_.reset(); }

    test::Folder folder_;
    Zoom zoom_;
    double now_ = 100.0;
    std::unique_ptr<VideoCompareView> view_;
    std::vector<FrameComparison> series_;
    std::vector<FakeVideo*> videos_;
    std::vector<FrameSide> sides_;  // each decoder's, as they were made
    std::vector<Presented> presented_;
    FakeSound* sound_ = nullptr;
    std::optional<std::array<float, 16>> distorted_shading_;
    bool smaller_second_ = false;
    bool second_repeats_ = false;  // the second test video's packets repeat timestamps
    bool source_native_ = true;
    NativePool* pool_ = nullptr;
};

// Where Qt itself puts a native child's window, two widgets without one of
// their own between it and the main window: placed at the widget's place in
// its parent, the video was drawn over the tabs after a resize.
TEST(NativePlace, AWidgetsWindowBelongsInTheNearestWindowAroundIt) {
    QWidget window;
    QWidget page(&window);
    QWidget view(&page);
    page.move(10, 40);
    view.move(5, 130);
    QWidget surface(&view);
    surface.setAttribute(Qt::WA_DontCreateNativeAncestors);
    surface.setAttribute(Qt::WA_NativeWindow);
    surface.setGeometry(0, 0, 300, 200);
    window.show();
    ASSERT_NE(surface.windowHandle(), nullptr);
    EXPECT_EQ(place_in_native_parent(surface), QRect(15, 170, 300, 200));
    EXPECT_EQ(place_in_native_parent(surface), surface.windowHandle()->geometry());
}

// A source decoded ahead of its test video never runs past the frame both
// have: the pair goes on frame by frame, the test video's frame drawn.
TEST_F(NativePoolTest, AFastSourceNeverAdvancesPastTheTestVideosFrame) {
    pool_ = make_pool(1);
    const NativeFramePtr s10 = frame(), s11 = frame(), s12 = frame(), d10 = frame(), d11 = frame();
    source_frames(*pool_) = {{10, s10}, {11, s11}, {12, s12}};
    frames(*pool_, 0) = {{10, d10}};
    ASSERT_TRUE(choose_pair(*pool_, 12));
    EXPECT_EQ(shown_frame(*pool_), 10);
    EXPECT_EQ(pair(*pool_), std::pair(s10, d10));
    ASSERT_EQ(presented_.size(), 1U);
    EXPECT_EQ(presented_.back().frame, d10);
    frames(*pool_, 0)[11] = d11;
    ASSERT_TRUE(choose_pair(*pool_, 12));
    EXPECT_EQ(shown_frame(*pool_), 11);
    EXPECT_EQ(pair(*pool_), std::pair(s11, d11));
}

// Played natively to the end, the status says "Playback ended", as the
// FFmpeg path says it, and goes on saying it at the ticks that follow: it
// was rebuilt as "Paused · ..." at every tick, so the end read as a pause.
TEST_F(NativePoolTest, TheEndIsSaidAsPlaybackEnded) {
    pool_ = make_pool(1, true);
    EXPECT_TRUE(view_->playback_requested());
    end_video(*pool_, 0);
    native_tick(*view_);
    EXPECT_FALSE(view_->playback_requested());
    EXPECT_TRUE(std::holds_alternative<playback::Ended>(last_status(*view_)));
    native_tick(*view_);  // a tick while stopped there
    EXPECT_TRUE(std::holds_alternative<playback::Ended>(last_status(*view_)));
    // At the stated end too, whose last frame no decoder has said is its last: Play starts again there as well.
    view_->set_position(9960);
    native_tick(*view_);
    EXPECT_FALSE(view_->shown_video_ended());
    EXPECT_TRUE(std::holds_alternative<playback::Ended>(last_status(*view_)));
}

TEST_F(NativePoolTest, TheShortestVideoSetsTheEndEvenWhenNotSelected) {
    pool_ = make_pool(2);
    auto shorter = series_;
    shorter[1].frame_count = 11;
    ASSERT_TRUE(view_->load(shorter[0], 400, false, {}, shorter, source_native_));
    EXPECT_TRUE(at_end(*view_));
    ASSERT_TRUE(view_->load(series_[0], 400, false, {}, series_, source_native_));
    EXPECT_FALSE(at_end(*view_));
    EXPECT_EQ(pool_of(*view_), pool_);
}

TEST_F(NativePoolTest, EndNotificationCanClearTheView) {
    pool_ = make_pool(1, true);
    set_frame(*pool_, 247);
    end_video(*pool_, 0);
    QObject::connect(view_.get(), &VideoCompareView::playing_changed, [this](bool playing) {
        if (!playing && pool_of(*view_)) view_->clear();
    });
    native_tick(*view_);
    EXPECT_EQ(pool_of(*view_), nullptr);
}

// A test video that ended short of its stated length was shown: another, with frames still to come, is chosen. It has
// not ended, and Play goes on from the frame shown. "Playback ended" stayed, and Play started again from 0:00.
TEST_F(NativePoolTest, AnotherTestVideoChosenAtTheEndOfAShortOneHasNotEnded) {
    pool_ = make_pool(2, true);
    source_frames(*pool_) = {{10, frame()}, {11, frame()}, {12, frame()}};
    frames(*pool_, 0) = {{10, frame()}};
    frames(*pool_, 1) = {{10, frame()}, {11, frame()}, {12, frame()}};
    end_video(*pool_, 0);
    native_tick(*view_);
    ASSERT_TRUE(view_->shown_video_ended());
    ASSERT_FALSE(view_->playback_requested());

    ASSERT_TRUE(view_->load(series_[1], 400, false, {}, series_, source_native_));
    ASSERT_EQ(pool_of(*view_), pool_);
    EXPECT_FALSE(view_->shown_video_ended());
    EXPECT_FALSE(std::get<playback::Native>(last_status(*view_)).playing);
    view_->set_playing(true);
    EXPECT_EQ(view_->position(), 400);
}

// A video that ends 3 frames before its stated length, played natively: Play
// after its end starts again from the first frame. The position was short of
// the stated end, so Play went on from there, and the next tick, the pool
// still ended, paused again: every Play undone until a seek.
TEST_F(NativePoolTest, PlayAfterAVideoEndedShortOfItsStatedLengthStartsAgain) {
    pool_ = make_pool(1, true);
    set_frame(*pool_, 247);  // its last frame: 3 before the stated 250
    end_video(*pool_, 0);
    native_tick(*view_);
    ASSERT_FALSE(view_->playback_requested());
    EXPECT_TRUE(view_->shown_video_ended());
    view_->set_playing(true);
    EXPECT_EQ(view_->position(), 0);
    EXPECT_FALSE(view_->shown_video_ended());
    native_tick(*view_);
    EXPECT_TRUE(view_->playback_requested());
}

// A video found to repeat its packets' timestamps while the native player plays: started again from the frame shown,
// as a native decoder counts such a video's frames only where that is known when it is made.
TEST_F(NativePoolTest, RepeatedTimestampsFoundStartNativePlaybackAgain) {
    second_repeats_ = true;
    make_pool(2);
    const std::size_t made = videos_.size();
    ASSERT_TRUE(QTest::qWaitFor([this, made] { return videos_.size() == 2 * made; }, 30000));
    ASSERT_NE(pool_of(*view_), nullptr);
    EXPECT_EQ(view_->position(), 400);
}

// Play and Pause: the status saying so, with its details, comes before
// playing_changed, as the frame line reads both from it (it waited for the
// next tick, which said nothing if its text was the one said last).
TEST_F(NativePoolTest, PlayAndPauseAreSaidInTheStatusBeforeTheyAreSignalled) {
    pool_ = make_pool(1);
    std::vector<std::string> said;
    QObject::connect(view_.get(), &VideoCompareView::status_changed, [&said](const PlaybackStatus& status) {
        said.emplace_back(std::get<playback::Native>(status).playing ? "status: playing" : "status: paused");
    });
    QObject::connect(view_.get(), &VideoCompareView::playing_changed,
                     [&said](bool playing) { said.emplace_back(playing ? "<playing>" : "<paused>"); });
    for (const bool playing : {true, false, true}) {
        said.clear();
        view_->set_playing(playing);
        EXPECT_EQ(said, playing ? (std::vector<std::string>{"status: playing", "<playing>"})
                                : (std::vector<std::string>{"status: paused", "<paused>"}));
    }
}

// Switching to another test video shows the same frame from it; Hold S then
// draws the source's frame of the pair.
TEST_F(NativePoolTest, SwitchingShowsTheSameFrameOfTheOtherTestVideo) {
    pool_ = make_pool(2);
    const NativeFramePtr s10 = frame(), d10 = frame(), other10 = frame();
    source_frames(*pool_) = {{10, s10}};
    frames(*pool_, 0) = {{10, d10}};
    ASSERT_TRUE(choose_pair(*pool_, 10));
    frames(*pool_, 1) = {{10, other10}};
    pool_->sync(1);
    EXPECT_EQ(pair(*pool_), std::pair(s10, other10));
    pool_->show_source(true);
    std::vector<NativeFramePtr> drawn;
    for (const Presented& item : presented_) {
        drawn.push_back(item.frame);
    }
    EXPECT_EQ(drawn, (std::vector<NativeFramePtr>{d10, other10, s10}));
}

// A pool's surface shows only once the view is drawn: made while the view
// is off screen (Video Compare opened), and kept while it is (another tab and
// back). Shown with the view, the presenter's window would show its black, or
// the last frame, over the tab left, whose own drawing comes a frame or two
// later. Revealed, the frame is presented again, at the surface's size now.
TEST_F(NativePoolTest, ASurfaceShowsOnlyAfterTheViewIsDrawn) {
    pool_ = make_pool(1);  // the view not shown yet
    PairedFrameWidget* shown = surface(*pool_);
    ASSERT_NE(shown, nullptr);
    const NativeFramePtr s10 = frame(), d10 = frame();
    source_frames(*pool_) = {{10, s10}};
    frames(*pool_, 0) = {{10, d10}};
    ASSERT_TRUE(choose_pair(*pool_, 10));
    // The view's paint, then the turn after it (events only; DwmFlush on
    // Windows waits for the compositor's next pass, under a refresh).
    const auto drawn_and_shown = [shown] {
        for (int turn = 0; turn < 20 && !shown->isVisible(); ++turn) {
            QCoreApplication::processEvents();
        }
        return shown->isVisible();
    };
    view_->resize(64, 48);
    view_->show();
    EXPECT_FALSE(shown->isVisible()) << "made off screen, shown with the view before it was drawn";
    std::size_t presents = presented_.size();
    EXPECT_TRUE(drawn_and_shown());
    EXPECT_GT(presented_.size(), presents) << "the frame not drawn again once shown";
    view_->hide();
    EXPECT_FALSE(shown->isVisible());
    view_->show();
    EXPECT_FALSE(shown->isVisible()) << "kept, shown with the view before it was drawn";
    presents = presented_.size();
    EXPECT_TRUE(drawn_and_shown());
    EXPECT_GT(presented_.size(), presents);
    EXPECT_EQ(pool_of(*view_), pool_) << "the pool kept";
}

// Black bars found for the pairs playing (letterboxed: 16x12 cropped to
// 16x8) keep every decoder going: natively the crop is drawn. Paused, the
// frame shown is drawn again with it at once, and the other test video,
// cropped differently, plays on the same source decoder. (Brian: the first
// switch after the bars were found showed the Videos tab for seconds while
// every decoder started again.)
TEST_F(NativePoolTest, BlackBarsFoundKeepTheDecodersAndDrawTheNewCrop) {
    pool_ = make_pool(2);
    const NativeFramePtr s10 = frame(), d10 = frame(), other10 = frame();
    source_frames(*pool_) = {{10, s10}};
    frames(*pool_, 0) = {{10, d10}};
    ASSERT_TRUE(choose_pair(*pool_, 10));
    pool_->sync(0);  // a pair shown: the other test video's decoder starts too
    const std::size_t made = videos_.size();
    ASSERT_EQ(made, 3U);
    frames(*pool_, 1) = {{10, other10}};

    std::vector<FrameComparison> cropped = series_;
    cropped[0].source_crop = cropped[0].distorted_crop = CropBox{16, 8, 0, 2};
    cropped[1].source_crop = cropped[1].distorted_crop = CropBox{16, 10, 0, 1};
    ASSERT_TRUE(view_->load(cropped[0], 400, false, {}, cropped, true));
    EXPECT_EQ(videos_.size(), made) << "the decoders were started again";
    EXPECT_EQ(presented_.back().frame, d10);
    EXPECT_EQ(presented_.back().placement.source, (std::array<int, 4>{0, 2, 16, 8}));

    ASSERT_TRUE(view_->load(cropped[1], 400, false, {}, cropped, true));  // Right
    EXPECT_EQ(videos_.size(), made) << "a decoder was started for the other crop";
    EXPECT_EQ(presented_.back().frame, other10);
    EXPECT_EQ(presented_.back().placement.source, (std::array<int, 4>{0, 1, 16, 10}));
}

// Another test video removed from the series (on the Videos tab) keeps the
// pair shown playing: its decoders go on at their new place, the frame shown
// is drawn again at once, and only the removed video's decoder stops.
// (The user, 2026-12-01: back on Video Compare after removing one, it was
// black while every decoder started again.)
TEST_F(NativePoolTest, ATestVideoRemovedKeepsThePairShownPlaying) {
    pool_ = make_pool(2);
    const NativeFramePtr s10 = frame(), d10 = frame(), other10 = frame();
    source_frames(*pool_) = {{10, s10}};
    frames(*pool_, 0) = {{10, d10}};
    ASSERT_TRUE(choose_pair(*pool_, 10));
    pool_->sync(0);  // a pair shown: the other test video's decoder starts too
    frames(*pool_, 1) = {{10, other10}};
    ASSERT_TRUE(view_->load(series_[1], 400, false, {}, series_, true));  // the second test video shown
    ASSERT_EQ(presented_.back().frame, other10);
    const std::size_t made = videos_.size();
    ASSERT_EQ(pool_->decoders(), 3U);

    ASSERT_TRUE(view_->load(series_[1], 400, false, {}, {series_[1]}, true));  // the first one removed
    EXPECT_EQ(videos_.size(), made) << "the decoders were started again";
    EXPECT_EQ(pool_->decoders(), 2U) << "the removed video's decoder still runs";
    EXPECT_EQ(presented_.back().frame, other10);
    EXPECT_EQ(frames(*pool_, 0).at(10), other10);
}

// A source played scaled down to a smaller test video (source_native off) is
// decoded cropped: new black bars start its decoder again, and only its.
TEST_F(NativePoolTest, NewBlackBarsStartAScaledDownSourceAgainAndNothingElse) {
    smaller_second_ = true;
    source_native_ = false;
    pool_ = make_pool(2);
    ASSERT_TRUE(view_->load(series_[1], 400, false, {}, series_, false));  // the 8x6 test video
    const auto made = [this](FrameSide side) { return std::count(sides_.begin(), sides_.end(), side); };
    const long long sources = made(FrameSide::source), distorted = made(FrameSide::distorted);
    std::vector<FrameComparison> cropped = series_;
    cropped[1].source_crop = CropBox{16, 8, 0, 2};
    cropped[1].distorted_crop = CropBox{8, 4, 0, 1};
    ASSERT_TRUE(view_->load(cropped[1], 400, false, {}, cropped, false));
    // A decoder still stopping counts against the limit: the new one starts
    // once the old ones have stopped, at the next sync (or poll).
    wait_for_stopped(*view_);
    pool_->sync(1);
    EXPECT_EQ(made(FrameSide::source), sources + 1);
    EXPECT_EQ(made(FrameSide::distorted), distorted);
}

// Anything else that changed starts playback afresh: a pair's scaling, say.
TEST_F(NativePoolTest, AnotherChangeThanCropsStartsTheDecodersAgain) {
    pool_ = make_pool(1);
    const std::size_t made = videos_.size();
    std::vector<FrameComparison> changed = series_;
    changed[0].scale_algorithm = "lanczos";
    ASSERT_TRUE(view_->load(changed[0], 400, false, {}, changed, true));
    EXPECT_EQ(videos_.size(), made + 2) << "the source and the test video, again";
}

// Zoomed, the part of the frame in view is drawn where the zoom puts it, in the frame's own pixels (a test video of
// half the size, scaled up to the source to be compared, gives half the pixels); fitted, the whole frame fills the
// view's width or height on whole pixels. A test video keeps its shading after its decoder went (else HDR shows as SDR
// when the encode is chosen again before its decoder is back).
TEST_F(NativePoolTest, AZoomedFrameIsPresentedWithThePartInView) {
    distorted_shading_ = std::array<float, 16>{1.0f, 1.0f};
    smaller_second_ = true;
    pool_ = make_pool(2);
    view_->resize(20, 10);
    if (view_->devicePixelRatioF() != 1.0) {
        GTEST_SKIP() << "the numbers are for one device pixel per pixel";
    }
    zoom_.factor = 2.0;  // the 16 x 12 frame at 32 x 24, centred in 20 x 10
    const NativeFramePtr s10 = frame(), d10 = frame();
    source_frames(*pool_) = {{10, s10}};
    frames(*pool_, 0) = {{10, d10}};
    ASSERT_TRUE(choose_pair(*pool_, 12));
    ASSERT_EQ(presented_.size(), 1U);
    EXPECT_EQ(presented_.back().frame, d10);
    EXPECT_EQ(presented_.back().placement.source, (std::array<int, 4>{3, 4, 10, 5}));
    EXPECT_EQ(presented_.back().placement.target, (std::array<int, 4>{0, 0, 20, 10}));
    zoom_.factor.reset();
    pool_->place();  // the zoom changed: the same frame again, fitted
    EXPECT_EQ(presented_.back().placement.source, (std::array<int, 4>{0, 0, 16, 12}));
    EXPECT_EQ(presented_.back().placement.target, (std::array<int, 4>{3, 0, 13, 10}));
    EXPECT_EQ(presented_.back().shading, distorted_shading_);
    // The smaller test video, zoomed as before: the same part, in its pixels.
    zoom_.factor = 2.0;
    frames(*pool_, 1) = {{10, frame(8, 6)}};
    pool_->sync(1);
    EXPECT_EQ(presented_.back().placement.source, (std::array<int, 4>{2, 2, 5, 2}));
    EXPECT_EQ(presented_.back().placement.target, (std::array<int, 4>{0, 0, 20, 10}));
    // The first test video's decoder gone (one decoded at a time, the second
    // shown), its shading stays.
    view_->set_decoded_videos(1);
    pool_->sync(1);
    EXPECT_EQ(shading(*pool_, 0), distorted_shading_) << "the shading went with the decoder";
}

// Behind its soundtrack for a moment (the window's thread held up, the
// decoders waiting with their queues full), playback catches up with the
// sound playing on: stopped and sought again each time, it broke off every
// 15 s. Behind for longer, it stops the sound, waits for the decoders and
// seeks the sound to the frame shown.
TEST_F(NativePoolTest, AStalledDecoderStopsTheSoundAndWaitsBeforePlayingOn) {
    pool_ = make_pool(1, true);
    play_on_the_clock(*pool_, now_);
    const auto f = [](int) { return frame(); };
    std::map<long long, NativeFramePtr>& source = source_frames(*pool_);
    std::map<long long, NativeFramePtr>& test = frames(*pool_, 0);
    source = {{10, f(10)}, {11, f(11)}, {12, f(12)}};
    test = {{10, f(10)}};
    pool_->poll();  // frame 13 due, 10 the newest pair
    EXPECT_TRUE(sound_->calls.empty());
    EXPECT_FALSE(pool_->buffering());
    EXPECT_EQ(shown_frame(*pool_), 10);
    now_ += 0.1;
    source[13] = f(13);
    for (const long long number : {11, 12, 13}) {
        test[number] = f(static_cast<int>(number));
    }
    pool_->poll();  // caught up, the sound never stopped
    EXPECT_TRUE(sound_->calls.empty());
    EXPECT_FALSE(pool_->buffering());
    EXPECT_EQ(shown_frame(*pool_), 13);
    // Frame 14 is chosen from 540 ms on the clock (13.5 frames of 40 ms):
    // the next tick 1 ms past it, not every half frame.
    EXPECT_EQ(pool_->next_tick_ms(), 21);
    now_ += 0.015;
    EXPECT_EQ(pool_->next_tick_ms(), 6);
    sound_->position = 640;  // frame 16 due; the decoders stalled at 13
    pool_->poll();
    EXPECT_TRUE(sound_->calls.empty());
    EXPECT_FALSE(pool_->next_tick_ms());  // due, not decoded: the view's busy pace
    now_ += 0.1;
    pool_->poll();
    EXPECT_TRUE(sound_->calls.empty()) << "stopped within the moment to catch up";
    now_ += 0.15;
    pool_->poll();
    EXPECT_EQ(sound_->calls, (std::vector<std::pair<std::string, int>>{{"playing", 0}, {"seek", 520}}));
    EXPECT_TRUE(pool_->buffering());
    EXPECT_FALSE(audio_running(*pool_));
    EXPECT_EQ(shown_frame(*pool_), 13);
    pool_->poll();
    EXPECT_EQ(sound_->calls.size(), 2U);  // the sound's seek still under way
    sound_->is_ready = true;
    pool_->poll();
    EXPECT_EQ(sound_->calls.back(), (std::pair<std::string, int>{"playing", 1}));
    EXPECT_TRUE(audio_running(*pool_));
    EXPECT_FALSE(pool_->buffering());
    source[14] = f(14);
    test[14] = f(14);
    sound_->position = 560;
    pool_->poll();
    EXPECT_EQ(shown_frame(*pool_), 14);
    // The test video decoded ahead of its source, the clock ahead of both:
    // its queue keeps the frames the source has yet to reach. Trimmed from
    // the clock, it dropped them, and the pair waited for never came.
    source = {{13, f(13)}, {14, f(14)}};
    test.clear();
    for (long long number = 14; number <= 18; ++number) {
        test[number] = f(static_cast<int>(number));
    }
    sound_->position = 720;  // frame 18 due
    pool_->poll();
    EXPECT_TRUE(test.contains(14));
    // Paused on the pair on screen it is locked, not buffering, though still
    // set to wait for the sound's seek, as after one made while paused.
    pool_->set_playing(false);
    set_buffering(*pool_, true);
    pool_->poll();
    EXPECT_TRUE(pool_->status().locked);
    set_frame(*pool_, 15);  // sought to a frame not decoded yet
    pool_->poll();
    EXPECT_FALSE(pool_->status().locked);
    // Without a soundtrack, why (issue #204).
    EXPECT_EQ(pool_->status().no_sound, std::nullopt);
    sound_->failure = {playback::NoSound::Kind::other, QStringLiteral("no sound device")};
    EXPECT_EQ(pool_->status().no_sound, sound_->failure);
    sound_->failure.reset();
    // A video whose seek is still to be made gives the pool no frames: until
    // then it can still give frames from before the seek.
    for (FakeVideo* video : videos_) {
        video->seeking_now = true;
        video->pulls = 0;
    }
    pool_->poll();
    for (FakeVideo* video : videos_) {
        EXPECT_EQ(video->pulls, 0);
    }
}

// Issue #204: a preroll that timed out (a seek by the audio stream read its
// way through a long film on a share) left the sound failed until the video
// was opened again. Now the next seek, or Play, tries it again.
TEST_F(NativePoolTest, ASoundWhosePrerollTimedOutIsTriedAgain) {
    NativePool& pool = *make_pool(1);
    pool.seek(2000);  // frame 50: the sound sought, not ready
    ASSERT_FALSE(sound_->is_ready);
    now_ += 16;  // past the preroll's 15 s
    pool.poll();
    ASSERT_TRUE(sound_->failure);
    EXPECT_EQ(sound_->failure->kind, playback::NoSound::Kind::preroll_timed_out);
    pool.seek(4000);
    EXPECT_FALSE(sound_->failure);  // tried again from there
    EXPECT_EQ(sound_->calls.back(), (std::pair<std::string, int>{"seek", 4000}));
    // Timed out again, then Play: tried again where playback is.
    now_ += 16;
    pool.poll();
    ASSERT_TRUE(sound_->failure);
    sound_->calls.clear();
    pool.set_playing(true);
    EXPECT_FALSE(sound_->failure);
    ASSERT_FALSE(sound_->calls.empty());
    EXPECT_EQ(sound_->calls.front(), (std::pair<std::string, int>{"seek", 4000}));
}

// A jump (a worst frame, a frame typed) seeks the pair to be shown first; the
// other test videos are sought once it is there. Sought with it, they shared
// the GPU's decoder, and a jump among three test videos took nearly twice
// as long. One of them chosen before then is sought at once.
TEST_F(NativePoolTest, AJumpSeeksThePairShownFirstAndTheOtherTestVideosOnceItIsShown) {
    pool_ = make_pool(3);
    source_frames(*pool_) = {{10, frame()}};
    frames(*pool_, 0) = {{10, frame()}};
    ASSERT_TRUE(choose_pair(*pool_, 10));
    pool_->poll();  // the other test videos start once a pair is shown
    ASSERT_EQ(videos_.size(), 4U);
    ASSERT_EQ(sides_[0], FrameSide::source);
    for (FakeVideo* video : videos_) {
        video->sought.clear();
    }
    const auto at = [](double seconds) {
        auto made = std::make_shared<NativeFrame>();
        made->width = 16;
        made->height = 12;
        made->time_ns = static_cast<std::int64_t>(seconds * 1e9);
        return NativeFramePtr(made);
    };
    pool_->seek(2000);  // frame 50
    EXPECT_EQ(videos_[0]->sought, std::vector<int>{2000});  // exact frame, including at a keyframe
    EXPECT_EQ(videos_[1]->sought, std::vector<int>{2000});
    EXPECT_TRUE(videos_[2]->sought.empty());
    EXPECT_TRUE(videos_[3]->sought.empty());
    videos_[2]->pulls = 0;
    pool_->poll();  // the pair's frames not there yet: the others still wait, their frames not taken
    EXPECT_TRUE(videos_[2]->sought.empty());
    EXPECT_EQ(videos_[2]->pulls, 0);
    videos_[0]->queue = {at(2.0)};
    videos_[1]->queue = {at(2.0)};
    pool_->poll();
    EXPECT_EQ(shown_frame(*pool_), 50);
    EXPECT_EQ(videos_[2]->sought, std::vector<int>{2000});
    EXPECT_EQ(videos_[3]->sought, std::vector<int>{2000});
    // Another jump, and a test video not shown chosen before the pair is there.
    for (FakeVideo* video : videos_) {
        video->sought.clear();
    }
    pool_->seek(4000);  // frame 100
    EXPECT_TRUE(videos_[2]->sought.empty());
    pool_->sync(1);
    // The one chosen is sought now; the other still waits for the pair.
    const std::vector<int>& a = videos_[2]->sought;
    const std::vector<int>& b = videos_[3]->sought;
    EXPECT_TRUE((a == std::vector<int>{4000} && b.empty()) || (b == std::vector<int>{4000} && a.empty()));
}

}  // namespace vml::app
