#include "native_pool.h"

#include <gtest/gtest.h>

#include <QCoreApplication>
#include <QSemaphore>
#include <QWindow>

#include <algorithm>
#include <cmath>
#include <deque>
#include <fstream>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#ifdef __linux__
#include "linux_graphics.h"
#ifdef VML_TEST_HDR
#include "hdr_renderer_linux.h"
#include "vulkan_playback_linux.h"
#endif
#endif
#include "test_scopes.h"
#include "video_compare_view.h"

namespace vml::app {

namespace {

#ifdef __linux__
#ifdef VML_TEST_HDR
TEST(LinuxDisplay, DirectVulkanNeedsThreeSampleablePlanesOfTheExpectedDepth) {
    AVVulkanFramesContext images{};
    AVHWDeviceContext device{};
    AVHWFramesContext frames{};
    frames.hwctx = &images;
    frames.device_ctx = &device;
    AVBufferRef reference{};
    reference.data = reinterpret_cast<uint8_t*>(&frames);
    AVFrame frame{};
    frame.format = AV_PIX_FMT_VULKAN;
    EXPECT_FALSE(planar_vulkan(frame));
    frame.hw_frames_ctx = &reference;
    frames.sw_format = AV_PIX_FMT_YUV422P10LE;
    images.format[0] = images.format[1] = images.format[2] = VK_FORMAT_R16_UNORM;
    EXPECT_FALSE(planar_vulkan(frame));
    images.usage = VK_IMAGE_USAGE_SAMPLED_BIT;
    EXPECT_TRUE(planar_vulkan(frame));
    frames.sw_format = AV_PIX_FMT_YUV420P10LE;
    EXPECT_TRUE(planar_vulkan(frame));
    images.format[2] = VK_FORMAT_UNDEFINED;
    EXPECT_FALSE(planar_vulkan(frame));
    frames.sw_format = AV_PIX_FMT_YUV420P;
    images.format[0] = images.format[1] = images.format[2] = VK_FORMAT_R8_UNORM;
    EXPECT_TRUE(planar_vulkan(frame));
    frame.format = AV_PIX_FMT_VAAPI;
    EXPECT_FALSE(planar_vulkan(frame));
}

TEST(LinuxDisplay, HdrRequiresPqBt2020AndTenBitsInEveryChannel) {
    pl_fmt_t format{};
    format.num_components = 3;
    format.component_depth[0] = format.component_depth[1] = format.component_depth[2] = 10;
    pl_tex_t texture{};
    texture.params.format = &format;
    pl_swapchain_frame buffer{};
    buffer.fbo = &texture;
    buffer.color_space = pl_color_space_hdr10;
    EXPECT_TRUE(hdr_target(buffer));
    format.component_depth[2] = 8;
    EXPECT_FALSE(hdr_target(buffer));
    format.component_depth[2] = 10;
    buffer.color_space.primaries = PL_COLOR_PRIM_BT_709;
    EXPECT_FALSE(hdr_target(buffer));
    buffer.color_space.primaries = PL_COLOR_PRIM_BT_2020;
    buffer.color_space.transfer = PL_COLOR_TRC_SRGB;
    EXPECT_FALSE(hdr_target(buffer));
}
#endif

TEST(LinuxDisplay, SoftwarePresentationDoesNotClaimGpuProcessing) {
    playback::Native status;
    status.software_output = true;
    status.presenter = QStringLiteral("OpenGL / llvmpipe");
    status.locked = true;
    status.source.emplace().shading = NativeShading::sdr;
    const auto details = playback_details(status).join(' ');
    EXPECT_TRUE(details.contains(status.presenter));
    EXPECT_TRUE(details.contains("Reinhard"));
    EXPECT_FALSE(details.contains("GPU"));
}

TEST(LinuxDisplay, WslDoesNotDefaultToIntelOrSubstituteAnotherAdapter) {
    EXPECT_TRUE(wsl_display_adapter("Intel(R) Graphics", true).isEmpty());
    EXPECT_TRUE(wsl_display_adapter({}, false).isEmpty());
    EXPECT_TRUE(wsl_display_adapter("NVIDIA GeForce RTX 5090 #2", true).isEmpty());
    EXPECT_EQ(wsl_display_adapter({}, true), "NVIDIA");
    EXPECT_EQ(wsl_display_adapter("AMD Radeon 780M", true), "AMD Radeon 780M");
}
#endif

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
    NativeUpdate poll() override { return std::exchange(update, NativeUpdate{}); }
    NativeUpdate update;
    std::optional<int> first_ms;
    std::optional<int> first_frame_ms() const override { return first_ms; }
    const std::optional<std::array<float, 16>>& shading() const override { return shading_; }
    void cancel() override { stopped_.release(); }

    std::vector<int> sought;
    bool seeking_now = false;
    int pulls = 0;
    std::deque<NativeFramePtr> queue;

protected:
    void run() override { stopped_.acquire(); }

private:
    std::optional<std::array<float, 16>> shading_;
    QSemaphore stopped_;
};

struct Presented {
    NativeFramePtr frame;
    NativeOutput::Placement placement;
    std::optional<std::array<float, 16>> shading;
};

class FakeOutput : public NativeOutput {
public:
    FakeOutput(std::vector<Presented>& presented, std::size_t& first_pending)
        : presented_(presented), first_pending_(first_pending) {}
    QString name() const override { return QStringLiteral("Test presenter"); }
    void present(NativeFramePtr frame, const Placement& placement,
                 const std::optional<std::array<float, 16>>& shading) override {
        presented_.push_back({std::move(frame), placement, shading});
    }
    void discard_pending() override { first_pending_ = presented_.size(); }
    std::optional<QString> error() const override { return std::nullopt; }

private:
    std::vector<Presented>& presented_;
    std::size_t& first_pending_;
};

class FakeSound : public Soundtrack {
public:
    SoundSample poll() override {
        if (failure) return {SoundState::failed, {}, {}};
        if (!is_ready) return {};
        return {SoundState::ready, position, position};
    }
    std::optional<playback::NoSound> failed() const override { return failure; }
    void set_failed(const playback::NoSound& why) override { failure = why; }
    void clear_failed() override { failure.reset(); }
    int offset = 0;
    int offset_ms() const override { return offset; }
    void set_offset(int first_ms, int position_ms) override {
        offset = first_ms;
        seek(position_ms);
    }
    void set_playing(bool playing) override { calls.emplace_back("playing", playing ? 1 : 0); }
    void seek(int position_ms) override {
        calls.emplace_back("seek", position_ms);
        is_ready = false;
        position = position_ms;
    }
    void set_enabled(bool /*enabled*/) override {}

    double position = 520;
    bool is_ready = true;
    std::optional<playback::NoSound> failure;
    std::vector<std::pair<std::string, int>> calls;
};

NativeFramePtr frame(int width = 16, int height = 12, int ms = 0) {
    auto made = std::make_shared<NativeFrame>();
    made->width = width;
    made->height = height;
    made->time_ns = static_cast<std::int64_t>(ms) * 1'000'000;
    return made;
}

}  // namespace

class NativePoolTest : public ::testing::Test {
protected:
    // Frame 10 at 25 fps. The audio and video clocks both advance only on request.
    void make_pool(int count, bool playing = false) {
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
                comparison.distorted_info.width = 8;
                comparison.distorted_info.height = 6;
                comparison.scale_direction = ScaleDirection::distorted_to_source;
            }
            comparison.fps = 25;
            comparison.frame_count = 250;
            comparison.leads.source = source_lead_;
            series_.push_back(comparison);
        }
        NativePool::Parts parts;
        parts.player = QStringLiteral("Test player");
        parts.make_video = [this](const FrameComparison&, FrameSide side, const PreviewColorSettings&, int,
                                  QObject* owner) -> NativeVideo* {
            auto* video = new FakeVideo(side == FrameSide::distorted ? distorted_shading_ : std::nullopt, owner);
            videos_.push_back(video);
            sides_.push_back(side);
            return video;
        };
        parts.make_presentation = [this](PairedFrameWidget&) -> std::unique_ptr<NativeOutput> {
            return std::make_unique<FakeOutput>(presented_, first_pending_);
        };
        parts.make_soundtrack = [this](const FrameComparison&, int, bool) -> std::unique_ptr<Soundtrack> {
            auto sound = std::make_unique<FakeSound>();
            sound_ = sound.get();
            return sound;
        };
        view_->native_parts = [parts](const PreviewColorSettings&, QString&) { return std::optional(parts); };
        view_->ask_repeats = [repeats = second_repeats_](const std::string&, const std::filesystem::path& file) {
            return repeats && file.stem() == "1";
        };
        ASSERT_TRUE(view_->load(series_.front(), 400, playing, {}, series_, source_native_));
        pool_ = view_->native_pool_.get();
        ASSERT_NE(pool_, nullptr);
    }

    auto& frames(int index) { return pool_->videos_.at(index).frames; }
    auto& source() { return pool_->source().frames; }
    NativePool* active() { return view_->native_pool_.get(); }
    void tick() { view_->native_tick(); }
    const playback::Native& last_native() { return std::get<playback::Native>(*view_->last_status_); }
    bool ended() { return std::holds_alternative<playback::Ended>(view_->last_status_.value()); }
    void end_video(int index = 0) { pool_->videos_.at(index).ended = true; }
    void show_first_pair() {
        source()[10] = frame();
        frames(0)[10] = frame();
        ASSERT_TRUE(pool_->choose_pair(10));
        ASSERT_FALSE(presented_.empty());
    }
    void wait_for_probe() {
        auto* probe = view_->repeats_check_;
        ASSERT_NE(probe, nullptr);
        probe->waitForFinished();
        QCoreApplication::sendPostedEvents(probe);
    }
    static void play_on_the_clock(NativePool& pool, double now) {
        pool.playing_ = true;
        pool.buffering_ = false;
        pool.audio_running_ = true;
        pool.clock_ = {pool.frame_, now};
        pool.audio_deadline_ = now + 15;
    }
    bool audio_running() { return pool_->audio_running_; }
    void set_buffering() { pool_->buffering_ = true; }
    void set_frame(long long number) { pool_->frame_ = number; }
    auto* surface() { return pool_->surface_; }
    auto shading(int index) { return pool_->videos_.at(index).shading; }
    void wait_for_stopped() { view_->stopping_.wait(); }
    bool at_end() { return view_->at_end(); }
    void TearDown() override { view_.reset(); }

    test::Folder folder_;
    Zoom zoom_;
    double now_ = 100.0;
    std::unique_ptr<VideoCompareView> view_;
    std::vector<FrameComparison> series_;
    std::vector<FakeVideo*> videos_;
    std::vector<FrameSide> sides_;  // each decoder's, as they were made
    std::vector<Presented> presented_;
    std::size_t first_pending_ = 0;
    FakeSound* sound_ = nullptr;
    std::optional<std::array<float, 16>> distorted_shading_;
    long long source_lead_ = 0;
    bool smaller_second_ = false;
    bool second_repeats_ = false;  // the second test video's packets repeat timestamps
    bool source_native_ = true;
    NativePool* pool_ = nullptr;
};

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

TEST_F(NativePoolTest, PlayRestartsAtBothDecodedAndStatedEnds) {
    ASSERT_NO_FATAL_FAILURE(make_pool(1, true));
    set_frame(247);  // Decoder runs out before the advertised frame count.
    end_video();
    for (bool early : {true, false}) {
        if (!early) view_->set_position(9960);  // Last of 250 frames, 25 fps.
        tick();
        ASSERT_FALSE(view_->playback_requested());
        EXPECT_EQ(view_->shown_video_ended(), early);
        EXPECT_TRUE(ended());
        tick();
        EXPECT_TRUE(ended());
        view_->set_playing(true);
        EXPECT_EQ(view_->position(), 0);
        EXPECT_FALSE(view_->shown_video_ended());
        tick();
        EXPECT_TRUE(view_->playback_requested());
    }
}

TEST_F(NativePoolTest, TheShortestVideoSetsTheEndEvenWhenNotSelected) {
    ASSERT_NO_FATAL_FAILURE(make_pool(2));
    auto shorter = series_;
    shorter[1].frame_count = 11;
    ASSERT_TRUE(view_->load(shorter[0], 400, false, {}, shorter, source_native_));
    EXPECT_TRUE(at_end());
    ASSERT_TRUE(view_->load(series_[0], 400, false, {}, series_, source_native_));
    EXPECT_FALSE(at_end());
    EXPECT_EQ(active(), pool_);
}

TEST_F(NativePoolTest, EndNotificationCanClearTheView) {
    ASSERT_NO_FATAL_FAILURE(make_pool(1, true));
    set_frame(247);
    end_video();
    QObject::connect(view_.get(), &VideoCompareView::playing_changed, [this](bool playing) {
        if (!playing && active()) view_->clear();
    });
    tick();
    EXPECT_EQ(active(), nullptr);
}

TEST_F(NativePoolTest, AnotherTestVideoChosenAtTheEndOfAShortOneHasNotEnded) {
    ASSERT_NO_FATAL_FAILURE(make_pool(2, true));
    source() = {{10, frame()}, {11, frame()}, {12, frame()}};
    frames(0) = {{10, frame()}};
    frames(1) = {{10, frame()}, {11, frame()}, {12, frame()}};
    end_video();
    tick();
    ASSERT_TRUE(view_->shown_video_ended());
    ASSERT_FALSE(view_->playback_requested());

    ASSERT_TRUE(view_->load(series_[1], 400, false, {}, series_, source_native_));
    ASSERT_EQ(active(), pool_);
    EXPECT_FALSE(view_->shown_video_ended());
    EXPECT_FALSE(ended());
    view_->set_playing(true);
    EXPECT_EQ(view_->position(), 400);
}

TEST_F(NativePoolTest, RepeatedTimestampsFoundStartNativePlaybackAgain) {
    second_repeats_ = true;
    ASSERT_NO_FATAL_FAILURE(make_pool(2));
    const std::size_t made = videos_.size();
    ASSERT_NO_FATAL_FAILURE(wait_for_probe());
    EXPECT_EQ(videos_.size(), 2 * made);
    ASSERT_NE(active(), nullptr);
    EXPECT_EQ(view_->position(), 400);
}

TEST_F(NativePoolTest, PlayAndPauseAreSaidInTheStatusBeforeTheyAreSignalled) {
    ASSERT_NO_FATAL_FAILURE(make_pool(1));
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

TEST_F(NativePoolTest, SurfaceAppearsAfterPaintAndRedrawsOnReturn) {
    ASSERT_NO_FATAL_FAILURE(make_pool(1));
    ASSERT_NO_FATAL_FAILURE(show_first_pair());
    auto* shown = surface();
    view_->resize(64, 48);
    for (int pass = 0; pass < 2; ++pass) {
        view_->show();
        EXPECT_FALSE(shown->isVisible());
        const auto before = presented_.size();
        for (int turn = 0; turn < 20 && !shown->isVisible(); ++turn) QCoreApplication::processEvents();
        ASSERT_TRUE(shown->isVisible());
        EXPECT_GT(presented_.size(), before);
        view_->hide();
        EXPECT_FALSE(shown->isVisible());
        ASSERT_EQ(active(), pool_);
    }
}

TEST_F(NativePoolTest, DelayedTestPictureCoversEveryReferenceFrameUntilItsOwnStart) {
    source_lead_ = 15;
    ASSERT_NO_FATAL_FAILURE(make_pool(1));
    pool_->seek(0);
    sound_->is_ready = true;  // The fake preroll after seeking has finished.
    const auto first = frame(16, 12, 600);
    const auto second = frame(16, 12, 640);
    videos_[1]->queue = {first, second};
    for (int number = 0; number <= 16; ++number) {
        videos_[0]->queue.push_back(frame(16, 12, number * 40));
    }
    pool_->set_playing(true);
    for (int number = 0; number <= 16; ++number) {
        sound_->position = number * 40;
        ASSERT_EQ(pool_->poll(), number * 40);
        ASSERT_TRUE(pool_->status().locked) << number;
        ASSERT_FALSE(presented_.empty());
        EXPECT_EQ(presented_.back().frame, number <= 15 ? first : second);
    }
    pool_->set_playing(false);
    pool_->seek(560);
    EXPECT_TRUE(pool_->status().locked);
    EXPECT_EQ(presented_.back().frame, first);
}

TEST_F(NativePoolTest, PausedSwitchReportsOnlyThePairReadyForThisSelection) {
    ASSERT_NO_FATAL_FAILURE(make_pool(2));
    ASSERT_NO_FATAL_FAILURE(show_first_pair());
    tick();
    ASSERT_TRUE(last_native().locked);
    ASSERT_TRUE(view_->load(series_[1], 400, false, {}, series_, true));
    ASSERT_EQ(active(), pool_);
    EXPECT_FALSE(last_native().locked);
    EXPECT_EQ(first_pending_, presented_.size());

    // Change back before the second decoder supplies a frame.
    ASSERT_TRUE(view_->load(series_[0], 400, false, {}, series_, true));
    EXPECT_TRUE(last_native().locked);
    ASSERT_GT(presented_.size(), first_pending_);
    EXPECT_EQ(presented_.back().frame, frames(0).at(10));
    ASSERT_TRUE(view_->load(series_[1], 400, false, {}, series_, true));
    EXPECT_FALSE(last_native().locked);
    frames(1)[10] = frame();
    tick();
    EXPECT_TRUE(last_native().locked);
    ASSERT_FALSE(presented_.empty());
    EXPECT_EQ(presented_.back().frame, frames(1).at(10));
    pool_->show_source(true);
    ASSERT_EQ(presented_.size(), first_pending_ + 1);
    EXPECT_EQ(presented_.back().frame, source().at(10));
    pool_->seek(400);  // Same frame, keep the requested redraw.
    EXPECT_EQ(presented_.size(), first_pending_ + 1);
    pool_->seek(800);
    EXPECT_EQ(presented_.size(), first_pending_);
}

TEST_F(NativePoolTest, RetiredDecodersLeaveNoStreamDetailsWhenReselected) {
    ASSERT_NO_FATAL_FAILURE(make_pool(2));
    view_->set_decoded_videos(1);
    ASSERT_NO_FATAL_FAILURE(show_first_pair());
    for (auto* video : videos_) video->update.decoding.emplace().decoder = QStringLiteral("h264");
    tick();
    ASSERT_TRUE(last_native().test);
    ASSERT_TRUE(view_->load(series_[1], 400, false, {}, series_, true));
    ASSERT_TRUE(view_->load(series_[0], 400, false, {}, series_, true));
    ASSERT_EQ(active(), pool_);
    EXPECT_FALSE(last_native().test);
    EXPECT_FALSE(last_native().locked);
}

TEST_F(NativePoolTest, CropSwitchAndRemovalKeepThePairAtTheSameFrame) {
    ASSERT_NO_FATAL_FAILURE(make_pool(2));
    ASSERT_NO_FATAL_FAILURE(show_first_pair());
    const auto first = frames(0).at(10);
    const auto reference = source().at(10);
    const auto second = frame();
    pool_->sync(0);
    ASSERT_EQ(videos_.size(), 3U);
    frames(1)[10] = second;
    series_[0].source_crop = series_[0].distorted_crop = CropBox{16, 8, 0, 2};
    series_[1].source_crop = series_[1].distorted_crop = CropBox{16, 10, 0, 1};
    ASSERT_TRUE(view_->load(series_[0], 400, false, {}, series_, true));
    EXPECT_EQ(presented_.back().frame, first);
    EXPECT_EQ(presented_.back().placement.source, (std::array<int, 4>{0, 2, 16, 8}));
    ASSERT_TRUE(view_->load(series_[1], 400, false, {}, series_, true));
    ASSERT_EQ(active(), pool_);
    EXPECT_EQ(presented_.back().frame, second);
    EXPECT_EQ(presented_.back().placement.source, (std::array<int, 4>{0, 1, 16, 10}));
    pool_->show_source(true);
    EXPECT_EQ(presented_.back().frame, reference);
    pool_->show_source(false);
    ASSERT_TRUE(view_->load(series_[1], 400, false, {}, {series_[1]}, true));
    ASSERT_EQ(active(), pool_);
    EXPECT_EQ(videos_.size(), 3U);
    EXPECT_EQ(pool_->decoders(), 2U);
    EXPECT_EQ(presented_.back().frame, second);
    EXPECT_EQ(frames(0).at(10), second);
}

TEST_F(NativePoolTest, NewBlackBarsStartAScaledDownSourceAgainAndNothingElse) {
    smaller_second_ = true;
    source_native_ = false;
    ASSERT_NO_FATAL_FAILURE(make_pool(2));
    ASSERT_TRUE(view_->load(series_[1], 400, false, {}, series_, false));  // the 8x6 test video
    const auto made = [this](FrameSide side) { return std::count(sides_.begin(), sides_.end(), side); };
    const long long sources = made(FrameSide::source), distorted = made(FrameSide::distorted);
    std::vector<FrameComparison> cropped = series_;
    cropped[1].source_crop = CropBox{16, 8, 0, 2};
    cropped[1].distorted_crop = CropBox{8, 4, 0, 1};
    ASSERT_TRUE(view_->load(cropped[1], 400, false, {}, cropped, false));
    wait_for_stopped();
    pool_->sync(1);
    EXPECT_EQ(made(FrameSide::source), sources + 1);
    EXPECT_EQ(made(FrameSide::distorted), distorted);
}

TEST_F(NativePoolTest, AnotherChangeThanCropsStartsTheDecodersAgain) {
    ASSERT_NO_FATAL_FAILURE(make_pool(1));
    const std::size_t made = videos_.size();
    std::vector<FrameComparison> changed = series_;
    changed[0].scale_algorithm = "lanczos";
    ASSERT_TRUE(view_->load(changed[0], 400, false, {}, changed, true));
    EXPECT_EQ(videos_.size(), made + 2) << "the source and the test video, again";
}

TEST_F(NativePoolTest, AZoomedFrameIsPresentedWithThePartInView) {
    distorted_shading_ = std::array<float, 16>{1.0f, 1.0f};
    smaller_second_ = true;
    ASSERT_NO_FATAL_FAILURE(make_pool(2));
    view_->resize(20, 10);
    // Keep the visible part of the picture constant across display scales.
    const double ratio = view_->devicePixelRatioF();
    const QSize pixels = QSize(20, 10) * ratio;
    const int width = pixels.width();
    const int height = pixels.height();
    const std::array<int, 4> full{0, 0, width, height};
    zoom_.factor = 2 * ratio;  // 32 x 24 logical pixels, centred in 20 x 10
    ASSERT_NO_FATAL_FAILURE(show_first_pair());
    EXPECT_EQ(presented_.back().placement.source, (std::array<int, 4>{3, 4, 10, 5}));
    EXPECT_EQ(presented_.back().placement.target, full);

    const auto place = [&] {
        const auto count = presented_.size();
        pool_->place();
        ASSERT_GT(presented_.size(), count);
    };
    view_->resize(18, 10);  // At 125% both dimensions end in half a pixel.
    ASSERT_NO_FATAL_FAILURE(place());
    EXPECT_EQ(presented_.back().placement.target, (std::array<int, 4>{0, 0, (QSize(18, 10) * ratio).width(), height}));
    view_->resize(20, 10);
    zoom_.factor = ratio;  // Only the height fills the view.
    ASSERT_NO_FATAL_FAILURE(place());
    EXPECT_EQ(presented_.back().placement.target,
              (std::array<int, 4>{int(std::nearbyint(2 * ratio)), 0, int(std::nearbyint(16 * ratio)), height}));

    zoom_.factor.reset();
    ASSERT_NO_FATAL_FAILURE(place());
    const int fitted = (4 * height + 1) / 3;  // Round the 4:3 image width to a whole pixel.
    EXPECT_EQ(presented_.back().placement.source, (std::array<int, 4>{0, 0, 16, 12}));
    EXPECT_EQ(presented_.back().placement.target, (std::array<int, 4>{(width - fitted) / 2, 0, fitted, height}));
    EXPECT_EQ(presented_.back().shading, distorted_shading_);

    zoom_.factor = 2 * ratio;
    const auto small = frame(8, 6);
    frames(1) = {{10, small}};
    const auto count = presented_.size();
    pool_->sync(1);
    ASSERT_GT(presented_.size(), count);
    EXPECT_EQ(presented_.back().frame, small);
    EXPECT_EQ(presented_.back().placement.source, (std::array<int, 4>{2, 2, 5, 2}));
    EXPECT_EQ(presented_.back().placement.target, full);
    view_->set_decoded_videos(1);
    pool_->sync(1);
    EXPECT_EQ(shading(0), distorted_shading_) << "the shading went with the decoder";
}

TEST_F(NativePoolTest, AStalledDecoderStopsTheSoundAndWaitsBeforePlayingOn) {
    ASSERT_NO_FATAL_FAILURE(make_pool(1, true));
    play_on_the_clock(*pool_, now_);
    auto& reference = source();
    auto& test = frames(0);
    reference = {{10, frame()}, {11, frame()}, {12, frame()}};
    test = {{10, frame()}};
    pool_->poll();  // frame 13 due, 10 the newest pair
    EXPECT_TRUE(sound_->calls.empty());
    EXPECT_FALSE(pool_->buffering());
    EXPECT_EQ(pool_->frame(), 10);
    now_ += 0.1;
    reference[13] = frame();
    for (const long long number : {11, 12, 13}) {
        test[number] = frame();
    }
    pool_->poll();  // caught up, the sound never stopped
    EXPECT_TRUE(sound_->calls.empty());
    EXPECT_FALSE(pool_->buffering());
    EXPECT_EQ(pool_->frame(), 13);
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
    EXPECT_FALSE(audio_running());
    EXPECT_EQ(pool_->frame(), 13);
    pool_->poll();
    EXPECT_EQ(sound_->calls.size(), 2U);  // the sound's seek still under way
    sound_->is_ready = true;
    pool_->poll();
    EXPECT_EQ(sound_->calls.back(), (std::pair<std::string, int>{"playing", 1}));
    EXPECT_TRUE(audio_running());
    EXPECT_FALSE(pool_->buffering());
    reference[14] = frame();
    test[14] = frame();
    sound_->position = 560;
    pool_->poll();
    EXPECT_EQ(pool_->frame(), 14);
    reference = {{13, frame()}, {14, frame()}};
    test.clear();
    for (long long number = 14; number <= 18; ++number) {
        test[number] = frame();
    }
    sound_->position = 720;  // frame 18 due
    pool_->poll();
    EXPECT_TRUE(test.contains(14));
    pool_->set_playing(false);
    set_buffering();
    pool_->poll();
    EXPECT_EQ(pool_->status().player, QStringLiteral("Test player"));
    EXPECT_EQ(pool_->status().presenter, QStringLiteral("Test presenter"));
    EXPECT_TRUE(pool_->status().locked);
    set_frame(15);  // sought to a frame not decoded yet
    pool_->poll();
    EXPECT_FALSE(pool_->status().locked);
    EXPECT_EQ(pool_->status().no_sound, std::nullopt);
    sound_->failure = {playback::NoSound::Kind::other, QStringLiteral("no sound device")};
    EXPECT_EQ(pool_->status().no_sound, sound_->failure);
    sound_->failure.reset();
    for (FakeVideo* video : videos_) {
        video->seeking_now = true;
        video->pulls = 0;
    }
    pool_->poll();
    for (FakeVideo* video : videos_) {
        EXPECT_EQ(video->pulls, 0);
    }
}

TEST_F(NativePoolTest, LosingTheAudioDeviceContinuesFromTheDisplayedFrame) {
    ASSERT_NO_FATAL_FAILURE(make_pool(1, true));
    play_on_the_clock(*pool_, now_);
    for (int number = 10; number <= 16; ++number) {
        source()[number] = frame();
        frames(0)[number] = frame();
    }
    now_ += 0.21;  // The original wall clock is two frames ahead of the device.
    sound_->position = 520;
    ASSERT_EQ(pool_->poll(), 520);
    sound_->failure = {playback::NoSound::Kind::other, QStringLiteral("no sound device")};
    sound_->is_ready = false;
    EXPECT_EQ(pool_->poll(), 520);
    EXPECT_FALSE(audio_running());
    EXPECT_TRUE(pool_->status().locked);
    EXPECT_EQ(pool_->status().no_sound, sound_->failure);
    now_ += 0.039;
    EXPECT_EQ(pool_->poll(), 520);
    now_ += 0.002;
    EXPECT_EQ(pool_->poll(), 560);
    EXPECT_TRUE(pool_->status().locked);
}

TEST_F(NativePoolTest, ANewSourceTimestampWaitsForFreshAudioBeforeStarting) {
    ASSERT_NO_FATAL_FAILURE(make_pool(1));
    show_first_pair();
    videos_.front()->first_ms = 125;
    pool_->set_playing(true);
    pool_->poll();
    EXPECT_FALSE(audio_running());
    ASSERT_EQ(sound_->calls, (std::vector<std::pair<std::string, int>>{{"seek", 400}}));
    sound_->is_ready = true;
    pool_->poll();
    EXPECT_TRUE(audio_running());
    EXPECT_EQ(sound_->calls.back(), (std::pair<std::string, int>{"playing", 1}));
}

TEST_F(NativePoolTest, ALateSourceTimestampGetsOneNewPrerollDeadline) {
    ASSERT_NO_FATAL_FAILURE(make_pool(1));
    now_ += 16;  // The original sound is ready, but the video's timestamp arrived late.
    videos_.front()->first_ms = 125;
    pool_->poll();
    ASSERT_FALSE(sound_->failure);
    now_ += 14.99;
    pool_->poll();
    EXPECT_FALSE(sound_->failure);
    now_ += 0.02;
    pool_->poll();
    ASSERT_TRUE(sound_->failure);
    EXPECT_EQ(sound_->failure->kind, playback::NoSound::Kind::preroll_timed_out);
    EXPECT_EQ(sound_->calls, (std::vector<std::pair<std::string, int>>{{"seek", 400}}));
}

TEST_F(NativePoolTest, ASoundWhosePrerollTimedOutIsTriedAgain) {
    ASSERT_NO_FATAL_FAILURE(make_pool(1));
    NativePool& pool = *pool_;
    pool.seek(2000);  // frame 50: the sound sought, not ready
    ASSERT_FALSE(sound_->is_ready);
    now_ += 16;  // past the preroll's 15 s
    pool.poll();
    ASSERT_TRUE(sound_->failure);
    EXPECT_EQ(sound_->failure->kind, playback::NoSound::Kind::preroll_timed_out);
    pool.seek(4000);
    EXPECT_FALSE(sound_->failure);  // tried again from there
    EXPECT_EQ(sound_->calls.back(), (std::pair<std::string, int>{"seek", 4000}));
    now_ += 16;
    pool.poll();
    ASSERT_TRUE(sound_->failure);
    sound_->calls.clear();
    pool.set_playing(true);
    EXPECT_FALSE(sound_->failure);
    ASSERT_FALSE(sound_->calls.empty());
    EXPECT_EQ(sound_->calls.front(), (std::pair<std::string, int>{"seek", 4000}));
}

TEST_F(NativePoolTest, AJumpSeeksThePairShownFirstAndTheOtherTestVideosOnceItIsShown) {
    ASSERT_NO_FATAL_FAILURE(make_pool(3));
    ASSERT_NO_FATAL_FAILURE(show_first_pair());
    pool_->poll();  // the other test videos start once a pair is shown
    ASSERT_EQ(videos_.size(), 4U);
    ASSERT_EQ(sides_[0], FrameSide::source);
    for (FakeVideo* video : videos_) {
        video->sought.clear();
    }
    pool_->seek(2000);  // frame 50
    EXPECT_EQ(videos_[0]->sought, std::vector<int>{2000});  // exact frame, including at a keyframe
    EXPECT_EQ(videos_[1]->sought, std::vector<int>{2000});
    EXPECT_TRUE(videos_[2]->sought.empty());
    EXPECT_TRUE(videos_[3]->sought.empty());
    videos_[2]->pulls = 0;
    pool_->poll();  // the pair's frames not there yet: the others still wait, their frames not taken
    EXPECT_TRUE(videos_[2]->sought.empty());
    EXPECT_EQ(videos_[2]->pulls, 0);
    videos_[0]->queue = {frame(16, 12, 2000)};
    videos_[1]->queue = {frame(16, 12, 2000)};
    pool_->poll();
    EXPECT_EQ(pool_->frame(), 50);
    EXPECT_EQ(videos_[2]->sought, std::vector<int>{2000});
    EXPECT_EQ(videos_[3]->sought, std::vector<int>{2000});
    for (FakeVideo* video : videos_) {
        video->sought.clear();
    }
    pool_->seek(4000);  // frame 100
    EXPECT_TRUE(videos_[2]->sought.empty());
    pool_->sync(1);
    const std::vector<int>& a = videos_[2]->sought;
    const std::vector<int>& b = videos_[3]->sought;
    EXPECT_TRUE((a == std::vector<int>{4000} && b.empty()) || (b == std::vector<int>{4000} && a.empty()));
}

}  // namespace vml::app
