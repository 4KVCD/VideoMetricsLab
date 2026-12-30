// Video Compare's FFmpeg fallback, using a fake clock and no media files.
#include "video_compare_view.h"

#include <QCoreApplication>
#include <QPointer>
#include <QSemaphore>
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <map>
#include <memory>
#include <optional>
#include <thread>

#include "test_data.h"
#include "test_scopes.h"
#include "vml/platform/blocking_calls.h"
#include "vml/platform/pipe.h"
#include "vml/platform/system.h"
#include "vml/seek_timing.h"

namespace vml::app {
namespace {

// The test queues pictures on the GUI thread. Only the finish signal crosses threads.
class FakeDecoder : public PlaybackDecoder {
public:
    FakeDecoder(long long start, QObject* parent) : PlaybackDecoder(parent), start_frame(start) {}
    void run() override { end.acquire(); }
    void cancel() override {
        cancelled = true;
        end.release();
    }
    FramePixels put(long long number) {
        return frames[number] = std::make_shared<std::vector<unsigned char>>(16 * 12 * 4);
    }
    std::optional<long long> latest_frame_number() const override {
        return frames.empty() ? std::nullopt : std::optional(frames.rbegin()->first);
    }
    std::vector<PlaybackFrame> drain_through(long long target) override {
        std::vector<PlaybackFrame> due;
        const auto after = frames.upper_bound(target);
        for (auto it = frames.begin(); it != after; ++it) due.push_back({it->first, it->second});
        frames.erase(frames.begin(), after);
        return due;
    }
    void recycle(FramePixels) override {}

    QSemaphore end;
    long long start_frame;
    bool cancelled = false;
    std::map<long long, FramePixels> frames;
};

FrameComparison comparison(const test::Folder& folder, Size size = {16, 12}) {
    FrameComparison pair;
    pair.source_info = test::video(size.first, size.second, folder / "source.mkv");
    pair.source_info.fps = pair.fps = 24;
    pair.frame_count = 240;
    pair.distorted_info = pair.source_info;
    pair.distorted_info.path = folder / "0.mkv";
    return pair;
}

}  // namespace

class PlaybackTest : public ::testing::Test {
protected:
    test::Folder folder;
    std::vector<FrameComparison> items{comparison(folder)};
    double now = 0;
    Zoom zoom;
    VideoCompareView view{[this] { return platform::path_text(folder / "ffmpeg.exe"); }, zoom};
    PlaybackTimeline& line = view.timeline_;
    auto& sound() { return view.audio_; }
    const auto& logged_sound() const { return view.logged_sound_; }
    const PlaybackStatus& status() const { return view.last_status_.value(); }
    const auto& ffmpeg() const { return std::get<playback::Ffmpeg>(status()); }
    FakeDecoder& source() { return *static_cast<FakeDecoder*>(view.pool_.at(view.desired_.at(0).key).decoder); }
    FakeDecoder& encode() { return *static_cast<FakeDecoder*>(view.pool_.at(view.selected_).decoder); }
    auto workers() { return std::array{&source(), &encode()}; }

    void SetUp() override {
#ifdef VML_NATIVE_PLAYBACK
        // Exercise FFmpeg fallback even on a display with native playback available.
        view.native_parts = [](const PreviewColorSettings&, QString& why) {
            why = QStringLiteral("Native playback unavailable");
            return std::nullopt;
        };
#endif
        view.clock = [this] { return now; };
        view.set_found([](const auto&) { return true; });
        view.make_decoder = [](const auto&, FrameSide, long long start, const auto&, auto, QObject* parent) {
            return new FakeDecoder(start, parent);
        };
        view.ask_repeats = [](const auto&, const auto&) { return false; };
        view.set_audio_enabled(false);
    }
    // Retiring decoders count against the pool limit until their finished signals arrive.
    void deliver() {
        view.stopping_.wait();
        QCoreApplication::sendPostedEvents(&view, QEvent::MetaCall);
    }
    bool load(int ms = 1000, std::size_t index = 0) {
        return view.load(items.at(index), ms, false, {}, items, true);
    }
    void add_neighbour() {
        items.push_back(items.front());
        items.back().distorted_info.path = folder / "1.mkv";
    }
    bool probed() {
        if (auto* watcher = view.repeats_check_) {
            watcher->waitForFinished();
            QCoreApplication::sendPostedEvents(watcher);
        }
        return !view.repeats_check_;  // a second request would already be pending
    }
    void pair(long long number) {
        for (auto* worker : workers()) worker->put(number);
    }
    void tick(long long expected) {
        view.tick();
        EXPECT_EQ(line.presented(), expected);
    }
    void expect_pixels(const FramePixels& left, const FramePixels& right) {
        EXPECT_TRUE(view.source_surface_->shows(left));
        EXPECT_TRUE(view.distorted_surface_->shows(right));
    }
    QPointer<FakeDecoder> finish_encode() {
        QPointer<FakeDecoder> worker(&encode());
        worker->end.release();
        EXPECT_TRUE(worker->wait());
        deliver();
        return worker;
    }
};

TEST_F(PlaybackTest, DelayedTestUsesItsFirstPictureUntilTheReferenceCatchesUp) {
    items.front().leads.source = 15;
    ASSERT_TRUE(load(0));
    EXPECT_EQ(source().start_frame, 0);
    ASSERT_EQ(encode().start_frame, 15);
    const auto first = encode().put(15);
    const auto second = encode().put(16);
    const auto start = source().put(0);
    tick(0);
    expect_pixels(start, first);
    const auto before = source().put(14);
    const auto aligned = source().put(15);
    const auto after = source().put(16);
    view.set_position(583);  // Frame 14 at 24 fps.
    expect_pixels(before, first);
    view.set_position(625);
    expect_pixels(aligned, first);
    view.set_position(667);
    expect_pixels(after, second);
    view.set_position(583);
    expect_pixels(before, first);
}

TEST_F(PlaybackTest, ShortReferenceEndsWhileTheFirstTestPictureIsStillHeld) {
    items.front().leads.source = 15;
    items.front().frame_count = 10;
    ASSERT_TRUE(load(0));
    view.set_playing(true);
    source().put(0);
    const auto last = source().put(9);
    const auto first = encode().put(15);
    finish_encode();  // No second test picture. Its first still covers the entire comparison.
    tick(0);
    ASSERT_TRUE(view.is_playing());
    now += 0.375;
    tick(9);
    expect_pixels(last, first);
    EXPECT_FALSE(view.is_playing());
    EXPECT_TRUE(std::holds_alternative<playback::Ended>(status()));
}

TEST_F(PlaybackTest, PausedStepsReuseExactPairsAndRetiredErrorsCannotReachANewSeek) {
    ASSERT_TRUE(load());
    const auto old = workers();
    const auto source24 = source().put(24);
    encode().put(25);
    tick(-1);
    EXPECT_TRUE(std::holds_alternative<playback::Buffering>(status()));
    const auto test24 = encode().put(24);
    tick(24);
    expect_pixels(source24, test24);

    source().put(25);
    const auto source26 = source().put(26);
    const auto test26 = encode().put(26);
    view.set_position(1083);
    expect_pixels(source26, test26);
    view.set_position(1000);
    tick(24);
    expect_pixels(source24, test24);
    view.set_playing(true);
    EXPECT_TRUE(ffmpeg().playing);
    view.set_playing(false);
    EXPECT_FALSE(ffmpeg().playing);
    EXPECT_EQ(workers(), old);

    source().put(27);  // only one side available
    view.set_position(1125);
    deliver();
    for (auto* worker : old) EXPECT_TRUE(worker->cancelled);
    for (auto* worker : workers()) EXPECT_EQ(worker->start_frame, 27);

    std::vector<QString> messages;
    QObject sink;
    QObject::connect(&view, &VideoCompareView::status_changed, &sink,
                     [&](const PlaybackStatus& s) { messages.push_back(playback_line(s, true)); });
    emit old[1]->failed("retired");
    emit encode().failed("device lost");
    emit source().failed("no such file");
    EXPECT_EQ(messages, (std::vector<QString>{"Video 1 could not play: device lost",
                                              "Selected video failed: no such file"}));
}

TEST_F(PlaybackTest, TheFasterSideWaitsAndPauseDuringBufferingResumesFromThePicture) {
    ASSERT_TRUE(load());
    view.set_audio_enabled(true);
    view.set_playing(true);
    EXPECT_EQ(line.waiting(24, true), PlaybackTimeline::Wait::hold_audio);
    pair(24);
    source().put(25);
    source().put(26);
    tick(24);
    now = 0.1;  // two frames behind is still within tolerance
    tick(24);
    EXPECT_FALSE(ffmpeg().no_sound);
    now = 0.125;  // three frames late, sound must wait
    tick(24);
    EXPECT_EQ(source().frames.size(), 2U);
    ASSERT_TRUE(ffmpeg().no_sound);
    EXPECT_EQ(ffmpeg().no_sound->why, "the video plays slower than real time");
    EXPECT_EQ(line.waiting(27, true), PlaybackTimeline::Wait::underrun);
    encode().put(25);
    tick(25);
    EXPECT_TRUE(source().frames.contains(26));
    now = 0.5;  // another underrun extends the sound cooldown to 1.5 s
    tick(25);
    EXPECT_FALSE(line.take_audio_restart(true, 1.25));
    now = 1.5;
    EXPECT_TRUE(line.take_audio_restart(true, now));
    EXPECT_FALSE(line.take_audio_restart(true, now));
    view.set_playing(false);
    EXPECT_FALSE(ffmpeg().no_sound);
    encode().put(26);
    for (int frame : {27, 28}) pair(frame);
    view.set_playing(true);
    EXPECT_FALSE(ffmpeg().no_sound);
    tick(25);
    now += 0.1;
    tick(27);
    now = 2.5;
    tick(28);
    EXPECT_EQ(line.due(now + 1, 24, true), 52);  // the clock caught up at 28
    ASSERT_TRUE(ffmpeg().no_sound);
    view.set_audio_enabled(false);
    EXPECT_FALSE(ffmpeg().no_sound);
    view.set_playing(false);
    EXPECT_FALSE(line.take_audio_restart(true, now + 2));
}

TEST_F(PlaybackTest, EarlyAndStatedEndsBothReplayAndSwitchingReleasesFinishedDecoders) {
    add_neighbour();
    view.set_decoded_videos(1);
    ASSERT_TRUE(load(9750));
    view.set_playing(true);
    EXPECT_EQ(view.position(), 9750);
    for (int frame : {234, 235, 236}) pair(frame);
    source().put(237);
    finish_encode();
    tick(234);
    EXPECT_FALSE(view.shown_video_ended());
    now += 1;
    tick(236);
    EXPECT_FALSE(view.is_playing());
    EXPECT_FALSE(view.playback_requested());
    EXPECT_TRUE(std::holds_alternative<playback::Ended>(status()));
    view.set_position(9750);
    EXPECT_FALSE(view.shown_video_ended());  // later pictures are still in history
    view.set_position(9833);
    for (const int end : {9833, 9958}) {  // early frame 236 and stated frame 239
        EXPECT_EQ(view.position(), end);
        view.set_playing(true);
        deliver();
        EXPECT_TRUE(view.playback_requested());
        EXPECT_EQ(view.position(), 0);
        for (auto* worker : workers()) EXPECT_EQ(worker->start_frame, 0);
        view.set_playing(false);
        if (end == 9833) view.set_position(9958);
    }
    const auto finished = finish_encode();
    ASSERT_TRUE(load(0, 1));
    QCoreApplication::sendPostedEvents(finished, QEvent::DeferredDelete);
    EXPECT_TRUE(finished.isNull());
}

TEST_F(PlaybackTest, MetadataAndTimestampProbesKeepDecodersUntilTheInputsChange) {
    add_neighbour();
    items.front().auto_crop_pending = true;
    auto asked = std::make_shared<std::vector<std::filesystem::path>>();
    view.ask_repeats = [asked](const auto&, const auto& file) {
        asked->push_back(file);
        return file.filename() == "0.mkv";
    };
    ASSERT_TRUE(load());
    const auto old = workers();
    ASSERT_TRUE(probed());
#ifdef VML_NATIVE_PLAYBACK
    std::ranges::sort(*asked);
    EXPECT_EQ(*asked, (std::vector{folder / "0.mkv", folder / "1.mkv", folder / "source.mkv"}));
    asked->clear();
#endif
    for (auto* video : {&items.front().source_info, &items.front().distorted_info}) {
        video->bit_rate = 8'000'000;
        video->bit_rate_estimated = true;
        video->stream_bytes = 1'000'000;
        video->level = 153;
        video->writing_library = "Lavf";
        video->encoder = "x265";
        video->format_name = "matroska,webm";
    }
    ASSERT_TRUE(load());
    EXPECT_EQ(workers(), old);
    const auto pending = items.front();
    items.front().auto_crop_pending = false;
    ASSERT_TRUE(load());
    EXPECT_EQ(workers(), old);
    for (auto* worker : old) EXPECT_FALSE(worker->cancelled);
    for (const auto* format : {"hevc", "mpegts"}) {
        auto changed = items.front();
        changed.distorted_info.format_name = format;
        EXPECT_FALSE(VideoCompareView::plays_alike(items.front(), changed));
    }
    auto changed = items.front();
    changed.distorted_info.path = folder / "other.mkv";
    EXPECT_FALSE(VideoCompareView::crops_change_nothing(pending, changed));
    changed = items.front();
    changed.distorted_info.width = 8;
    EXPECT_FALSE(VideoCompareView::plays_alike(items.front(), changed));

    view.set_position(2000);
    deliver();
    ASSERT_TRUE(probed());
    EXPECT_TRUE(asked->empty());
    for (auto* worker : old) EXPECT_TRUE(worker->cancelled);
    for (auto* worker : workers()) EXPECT_EQ(worker->start_frame, 48);
    const auto restarted = workers();
    for (auto& item : items) {
        item.distorted_info.format_name = "rawvideo";
        item.distorted_info.timed_raw = true;
    }
    ASSERT_TRUE(load());
    ASSERT_TRUE(probed());
#ifdef VML_NATIVE_PLAYBACK
    EXPECT_EQ(*asked, std::vector{folder / "source.mkv"});  // raw streams have no packet times
#endif
    for (auto* worker : restarted) EXPECT_TRUE(worker->cancelled);
    EXPECT_EQ(view.position(), 1000);
}

TEST_F(PlaybackTest, BothSurfacesShareFocusZoomAndFallbackStatus) {
    ASSERT_TRUE(load());
    view.show();
    const auto surfaces = view.findChildren<StreamSurface*>();
    ASSERT_EQ(surfaces.size(), 2);
    for (auto* surface : surfaces) EXPECT_EQ(surface->focusProxy(), &view);
    for (auto* widget = view.nextInFocusChain(); widget != &view; widget = widget->nextInFocusChain()) {
        EXPECT_FALSE(view.isAncestorOf(widget) && (widget->focusPolicy() & Qt::TabFocus) && !widget->focusProxy());
    }
    const auto starting = std::get<playback::FfmpegStarting>(status());
#ifdef VML_NATIVE_PLAYBACK
    EXPECT_FALSE(starting.native_problem.isEmpty());
#endif
    const auto old = workers();
    view.resize(4, 3);  // small enough to change the decoded size even at 2x device scale
    view.zoom_changed();
    deliver();
    for (auto* worker : old) EXPECT_TRUE(worker->cancelled);
    EXPECT_EQ(status(), PlaybackStatus(starting));
    pair(24);
    tick(24);
    EXPECT_EQ(ffmpeg().instead_of_native, !starting.native_problem.isEmpty());
    zoom.factor = 2.0;
    for (const Size& size : {Size{16, 12}, Size{32, 24}, Size{16, 16}}) {
        const auto place = view.zoom_placement(size);
        ASSERT_TRUE(place);
        EXPECT_DOUBLE_EQ(place->width, 32 / view.devicePixelRatioF());
        EXPECT_DOUBLE_EQ(place->height, (size.first == size.second ? 32 : 24) / view.devicePixelRatioF());
    }
}

TEST_F(PlaybackTest, AudioStartsOnlyForPossibleTracksAndLogsAnExitWithoutBlocking) {
    folder.write("ffplay.exe", "not a program");
    items.front().source_info.has_audio = false;
    ASSERT_TRUE(load());
    view.set_playing(true);
    view.set_audio_enabled(true);
    EXPECT_EQ(logged_sound(), "not started: the reference has no audio track");
    EXPECT_FALSE(sound());
    EXPECT_EQ(ffmpeg().no_sound, playback::no_audio_track());

    items.front().source_info.has_audio.reset();
    ASSERT_TRUE(load());
    view.set_playing(true);
    view.set_audio_enabled(true);
    EXPECT_NE(logged_sound().find("ffplay"), std::string::npos);
    EXPECT_FALSE(ffmpeg().no_sound);

    sound().emplace(platform::ChildProcess::start({VML_TEST_CHILD, "echo"}));
    ASSERT_TRUE(sound()->wait_for(std::chrono::seconds(30)));
    platform::watch_blocking_calls(std::this_thread::get_id(), [](std::string_view call) { ADD_FAILURE() << call; });
    tick(-1);
    platform::watch_blocking_calls({}, {});
    EXPECT_FALSE(sound());
    EXPECT_EQ(logged_sound(), "ended by itself (ffplay's exit code 3): to standard error");
}

namespace {

class PlaybackWorker : public ::testing::Test {
protected:
    static constexpr int side = 1450;
    static inline std::optional<test::Folder> folder;
    static inline FrameComparison pair;

    static void SetUpTestSuite() {
        // Probe one mock source once. The decoder tests use different output sizes
        // so the worker's failed-mode cache is independent of their order.
        pair = comparison(folder.emplace(), {side, side});
        const test::ScopedVariable probe("VML_TEST_PLAYBACK", "probe");
        seek_timing(VML_TEST_CHILD, pair.source_info);
    }
    static void TearDownTestSuite() { folder.reset(); }

    static playback::FfmpegDecoding decode(int width, const std::string& scenario) {
        const test::ScopedVariable playback("VML_TEST_PLAYBACK", scenario);
        const test::ScopedVariable size("VML_TEST_FRAME_BYTES", std::to_string(width * width * 4));
        playback::FfmpegDecoding result;
        StreamDecodeWorker worker(VML_TEST_CHILD, pair, FrameSide::source, 0, {},
                                  HardwareDecoding{"cuda", "cuda"}, Size{width, width});
        QObject::connect(&worker, &PlaybackDecoder::ready, &worker,
                         [&](const playback::FfmpegDecoding& mode) { result = mode; }, Qt::DirectConnection);
        worker.start();
        worker.wait();  // the direct ready callback has returned before we read result
        EXPECT_TRUE(worker.ended());
        return result;
    }
};

TEST_F(PlaybackWorker, ReadsEveryByteOfFramesLargerThanThePipe) {
    constexpr int bytes = side * side * 4;
    static_assert(bytes > platform::frame_pipe_bytes);
    const test::ScopedVariable size("VML_TEST_FRAME_BYTES", std::to_string(bytes));
    const test::ScopedVariable playback("VML_TEST_PLAYBACK", "software");
    StreamDecodeWorker worker(VML_TEST_CHILD, pair, FrameSide::source, 100, {}, HardwareDecoding{}, std::nullopt);
    worker.start();
    ASSERT_TRUE(worker.wait(30'000));  // two frames fit in the three-frame queue
    ASSERT_TRUE(worker.ended());
    for (int number : {100, 101}) {
        const auto frames = worker.drain_through(number);
        ASSERT_EQ(frames.size(), 1U);
        EXPECT_EQ(frames.front().number, number);
        ASSERT_TRUE(frames.front().pixels);
        ASSERT_EQ(frames.front().pixels->size(), bytes);
        EXPECT_EQ(std::ranges::count(*frames.front().pixels, static_cast<unsigned char>(number)), bytes);
    }
    EXPECT_FALSE(worker.latest_frame_number());
}

// On the second play interop would succeed, so the reported mode tells us if it ran.
TEST_F(PlaybackWorker, AFailedModeIsSkippedWithItsOriginalReason) {
    const playback::FfmpegDecoding transfer{PlaybackProcessing::transfer, "no interop here"};
    EXPECT_EQ(decode(12, "interop-error"), transfer);
    EXPECT_EQ(decode(12, "interop-ok"), transfer);
}

TEST_F(PlaybackWorker, ACleanEmptyEndIsRetried) {
    EXPECT_EQ(decode(24, "interop-empty").way, PlaybackProcessing::transfer);
    EXPECT_EQ(decode(24, "interop-ok").way, PlaybackProcessing::interop);
}

}  // namespace
}  // namespace vml::app
