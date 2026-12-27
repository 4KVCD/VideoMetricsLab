// Video Compare's playback with FFmpeg (playback_worker.h, video_compare_view.h).
#include "video_compare_view.h"

#include <QApplication>
#include <QDeadlineTimer>
#include <QPointer>
#include <QThread>

#include <gtest/gtest.h>

#include <algorithm>
#include <chrono>
#include <climits>
#include <condition_variable>
#include <filesystem>
#include <fstream>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include "test_scopes.h"
#include "vml/platform/blocking_calls.h"
#include "vml/platform/process.h"
#include "vml/platform/system.h"
#include "window_helpers.h"

namespace vml::app {

namespace {

// A decoder whose frames the test hands it: its thread waits until it is
// cancelled or finished.
class FakeDecoder : public PlaybackDecoder {
public:
    FakeDecoder(long long start, QObject* parent) : PlaybackDecoder(parent), start_frame(start) {}
    ~FakeDecoder() override {
        finish();
        wait();
    }

    void cancel() override {
        cancelled = true;
        finish();
    }
    void finish() {
        {
            const std::lock_guard lock(mutex_);
            stop_ = true;
        }
        stopped_.notify_all();
    }
    std::vector<PlaybackFrame> drain_through(long long frame) override {
        std::vector<PlaybackFrame> due;
        std::vector<PlaybackFrame> later;
        for (PlaybackFrame& item : frames) {
            (item.number <= frame ? due : later).push_back(std::move(item));
        }
        frames = std::move(later);
        return due;
    }
    void recycle(FramePixels /*pixels*/) override {}
    std::optional<long long> latest_frame_number() const override {
        if (frames.empty()) {
            return std::nullopt;
        }
        return std::max_element(frames.begin(), frames.end(), [](const auto& a, const auto& b) {
                   return a.number < b.number;
               })->number;
    }

    long long start_frame;
    bool cancelled = false;
    std::vector<PlaybackFrame> frames;

protected:
    void run() override {
        std::unique_lock lock(mutex_);
        stopped_.wait(lock, [this] { return stop_; });
    }

private:
    std::mutex mutex_;
    std::condition_variable stopped_;
    bool stop_ = false;
};

}  // namespace

// The view's parts, for its tests.
class PlaybackTest : public ::testing::Test {
protected:
    static void tick(VideoCompareView& view) { view.tick(); }
    static long long presented(const VideoCompareView& view) { return view.timeline_.presented(); }
    static const PlaybackStatus& last_status(const VideoCompareView& view) { return view.last_status_.value(); }
    // FFmpeg playback's status: playing or paused on a pair.
    static const playback::Ffmpeg& ffmpeg_status(const VideoCompareView& view) {
        return std::get<playback::Ffmpeg>(last_status(view));
    }
    static void set_clock_frame(VideoCompareView& view, long long frame) { view.timeline_.seek(frame); }
    // "s:": the source's; "d:0": the first test video's.
    static FakeDecoder& decoder(VideoCompareView& view, const std::string& side) {
        const VideoKey key = side == "s:" ? view.desired_.front().key : VideoKey(std::stoi(side.substr(2)));
        return *static_cast<FakeDecoder*>(view.pool_.at(key).decoder);
    }
    static std::vector<FakeDecoder*> decoders(VideoCompareView& view) {
        std::vector<FakeDecoder*> all;
        for (const auto& [key, video] : view.pool_) {
            all.push_back(static_cast<FakeDecoder*>(video.decoder));
        }
        return all;
    }
    static const FramePixels& shown(const StreamSurface& surface) { return surface.pixels_; }
    static const StreamSurface& source_surface(const VideoCompareView& view) { return *view.source_surface_; }
    static const StreamSurface& distorted_surface(const VideoCompareView& view) { return *view.distorted_surface_; }
    static void play_sound(VideoCompareView& view, platform::ChildProcess player) {
        view.audio_.emplace(std::move(player));
    }
    static bool sound_playing(const VideoCompareView& view) { return view.audio_.has_value(); }
    static void check_audio_ended(VideoCompareView& view) { view.check_audio_ended(); }
    static const std::string& logged_sound(const VideoCompareView& view) { return view.logged_sound_; }
    static bool asking_repeats(const VideoCompareView& view) { return view.repeats_check_ != nullptr; }
    static bool finished(const VideoCompareView& view, const FakeDecoder& worker) {
        return std::ranges::any_of(view.pool_, [&worker](const auto& played) {
            return played.second.decoder == &worker && played.second.finished;
        });
    }

    // The files asked whether their packets repeat timestamps, by the stand-in that gives no answer (as
    // ffprobe gives none for a file it can't read) but for `repeats`, whose do: shared with the pool's thread
    // that asks.
    struct Asked {
        std::mutex mutex;
        std::vector<std::filesystem::path> files;
        std::filesystem::path repeats;
        std::vector<std::filesystem::path> taken() {
            const std::lock_guard lock(mutex);
            return files;
        }
    };

    // Lets the events run until `done`, for at most 30 seconds.
    static bool wait_until(const std::function<bool()>& done) {
        const QDeadlineTimer deadline(30'000);
        while (!done()) {
            if (deadline.hasExpired()) {
                return false;
            }
            QApplication::processEvents(QEventLoop::AllEvents, 20);
            QThread::msleep(5);
        }
        return true;
    }

    // `count` test videos of 16x12 HDR10 at 24 fps beside one source, their
    // files there (empty: nothing reads them here).
    std::vector<FrameComparison> series(int count) const {
        VideoInfo source;
        source.path = folder_ / "source.mkv";
        source.width = 16;
        source.height = 12;
        source.fps = 24;
        source.duration = 10;
        source.nb_frames = 240;
        source.codec_name = "hevc";
        source.pix_fmt = "yuv420p10le";
        source.color_transfer = "smpte2084";
        source.color_primaries = "bt2020";
        source.color_space = "bt2020nc";
        std::ofstream(source.path).put('\0');
        std::vector<FrameComparison> items;
        for (int index = 0; index < count; ++index) {
            FrameComparison comparison;
            comparison.source_info = source;
            comparison.distorted_info = source;
            comparison.distorted_info.path = folder_ / (std::to_string(index) + ".mkv");
            std::ofstream(comparison.distorted_info.path).put('\0');
            comparison.fps = 24;
            comparison.frame_count = 240;
            items.push_back(comparison);
        }
        return items;
    }

    // A view of `count` test videos at 1 s, its decoders stand-ins.
    std::unique_ptr<VideoCompareView> make_view(int count, bool pending = false) {
        auto view = std::make_unique<VideoCompareView>([] { return std::string("ffmpeg"); }, zoom_);
        view->make_decoder = [](const FrameComparison&, FrameSide, long long start, const PreviewColorSettings&,
                                std::optional<Size>, QObject* parent) { return new FakeDecoder(start, parent); };
        view->ask_repeats = [asked = asked_](const std::string&, const std::filesystem::path& file) {
            const std::lock_guard lock(asked->mutex);
            asked->files.push_back(file);
            return file.filename() == asked->repeats;
        };
        view->set_audio_enabled(false);
        items_ = series(count);
        items_.front().auto_crop_pending = pending;
        EXPECT_TRUE(view->load(items_.front(), 1000, false, {}, items_, true));
        return view;
    }

    test::Folder folder_;
    Zoom zoom_;
    std::vector<FrameComparison> items_;
    std::shared_ptr<Asked> asked_ = std::make_shared<Asked>();
};

namespace {

FramePixels frame_pixels() { return std::make_shared<std::vector<unsigned char>>(16 * 12 * 4); }

}  // namespace

// A frame is shown only when the source and the test video both have it.
TEST(PlaybackTimeline, AudioCooldownExtendsAndCannotLeakAcrossPauseOrSeek) {
    PlaybackTimeline line;
    line.restart(9);
    line.present(9, 9, true, 1);
    line.displayed(true, 1);
    EXPECT_TRUE(line.take_audio_restart(true, 1));
    EXPECT_FALSE(line.take_audio_restart(true, 1));
    line.waiting(18, true);
    line.hold_audio(2);
    line.displayed(true, 2.5);
    EXPECT_FALSE(line.take_audio_restart(true, 2.9));
    line.hold_audio(2.8);
    EXPECT_FALSE(line.take_audio_restart(true, 3));
    EXPECT_TRUE(line.take_audio_restart(true, 3.9));
    line.waiting(30, true);
    line.displayed(true, 4);
    line.play(false, 30, 4);
    EXPECT_FALSE(line.take_audio_restart(true, 6));
    line.hold_audio(7);
    line.restart(1);
    line.present(1, 1, true, 7);
    line.displayed(true, 7);
    EXPECT_TRUE(line.take_audio_restart(true, 7));
}

TEST(PlaybackTimeline, PauseReverseResumeUnderrunAndEofWithoutSleeping) {
    PlaybackTimeline line;
    line.restart(100);
    line.play(true, 100, 0);
    EXPECT_EQ(line.due(6, 24, true), 100);
    EXPECT_EQ(line.waiting(100, true), PlaybackTimeline::Wait::hold_audio);
    EXPECT_FALSE(line.present(100, 100, true, 10));
    EXPECT_TRUE(line.displayed(true, 10));
    EXPECT_TRUE(line.take_audio_restart(true, 10));
    EXPECT_FALSE(line.repeated(102, true));
    EXPECT_FALSE(line.buffering());
    EXPECT_FALSE(line.take_audio_restart(true, 10));
    EXPECT_TRUE(line.repeated(103, true));
    EXPECT_TRUE(line.buffering());
    EXPECT_EQ(line.due(11, 24, true), 124);
    EXPECT_EQ(line.waiting(124, true), PlaybackTimeline::Wait::underrun);
    line.play(false, 124, 11);
    EXPECT_EQ(line.due(50, 24, false), 100);
    line.seek(7);
    line.present(7, 7, false, 51);
    EXPECT_FALSE(line.displayed(false, 51));
    line.play(true, 7, 55);
    EXPECT_EQ(line.due(56, 24, true), 31);
    EXPECT_TRUE(line.present(20, 31, true, 56));
    EXPECT_TRUE(line.displayed(true, 56));
    EXPECT_EQ(line.due(57, 24, true), 44);
    EXPECT_FALSE(line.ended(true, 21, 20));
    EXPECT_FALSE(line.ended(true, {}, 21));
    EXPECT_TRUE(line.ended(true, {}, 20));
}

TEST_F(PlaybackTest, APairIsShownOnlyAtAFrameBothVideosHave) {
    const auto view = make_view(1);
    // Each side's and frame's own, so that another's shown in its place is seen.
    const FramePixels source_24 = frame_pixels();
    const FramePixels test_24 = frame_pixels();
    const FramePixels test_25 = frame_pixels();
    decoder(*view, "s:").frames = {{24, source_24}};
    decoder(*view, "d:0").frames = {{25, test_25}};
    tick(*view);
    EXPECT_EQ(presented(*view), -1);
    decoder(*view, "d:0").frames.insert(decoder(*view, "d:0").frames.begin(), {24, test_24});
    tick(*view);
    EXPECT_EQ(presented(*view), 24);
    EXPECT_EQ(shown(source_surface(*view)), source_24);
    EXPECT_EQ(shown(distorted_surface(*view)), test_24);
}

// The video is one Tab stop, the view (which the tab's keys reach the panel
// from): its two surfaces, over it, give it their focus rather than being
// two more stops in the same place.
TEST_F(PlaybackTest, TheVideoIsOneTabStop) {
    const auto view = make_view(1);
    view->resize(160, 120);
    view->show();
    const QList<StreamSurface*> surfaces = view->findChildren<StreamSurface*>();
    ASSERT_EQ(surfaces.size(), 2);
    for (StreamSurface* surface : surfaces) {
        surface->show();
        EXPECT_EQ(surface->focusProxy(), view.get());  // a click on it focuses the view
    }
    int stops = 0;  // in the view, besides itself
    for (QWidget* widget = view->nextInFocusChain(); widget != view.get(); widget = widget->nextInFocusChain()) {
        if (view->isAncestorOf(widget) && (widget->focusPolicy() & Qt::TabFocus) && widget->focusProxy() == nullptr) {
            ++stops;
        }
    }
    EXPECT_EQ(stops, 0);
}

// The same pairs again with facts about their files found since (as the
// window hands them over on opening the tab: bit rates, level, writing
// library, encoder, the container) keep every decoder: nothing playing reads
// them. They were all started again, and played natively, the whole pool
// with its soundtrack.
TEST_F(PlaybackTest, FactsNothingPlayingReadsKeepTheDecoders) {
    const auto view = make_view(2);
    const std::vector<FakeDecoder*> old = decoders(*view);
    ASSERT_FALSE(old.empty());
    std::vector<FrameComparison> rated = items_;
    for (FrameComparison& item : rated) {
        for (VideoInfo* info : {&item.source_info, &item.distorted_info}) {
            info->bit_rate = 8'000'000;
            info->bit_rate_estimated = true;
            info->stream_bytes = 1'000'000;
            info->level = 153;
            info->writing_library = "Lavf";
            info->encoder = "x265";
            info->format_name = info->format_name.empty() ? "matroska,webm" : "";
        }
    }
    EXPECT_FALSE(rated.front() == items_.front());
    EXPECT_TRUE(VideoCompareView::plays_alike(items_.front(), rated.front()));
    ASSERT_TRUE(view->load(rated.front(), 1000, false, {}, rated, true));
    EXPECT_EQ(decoders(*view), old);
    for (const FakeDecoder* worker : old) {
        EXPECT_FALSE(worker->cancelled);
    }
    // Anything else that differs still loads them afresh, a container that
    // makes the file a raw stream among them, and an MPEG-TS's, which seeks
    // otherwise (a saved run's container is read after it is shown).
    std::vector<FrameComparison> other = rated;
    other.front().distorted_info.width = 8;
    EXPECT_FALSE(VideoCompareView::plays_alike(rated.front(), other.front()));
    other = rated;
    other.front().distorted_info.format_name = "hevc";
    EXPECT_FALSE(VideoCompareView::plays_alike(rated.front(), other.front()));
    other = rated;
    other.front().distorted_info.format_name = "mpegts";
    EXPECT_FALSE(VideoCompareView::plays_alike(rated.front(), other.front()));
}

TEST_F(PlaybackTest, ResolvingANoopCropKeepsOnlyTheSameVideo) {
    const auto view = make_view(1, true);
    const auto old = decoders(*view);
    ASSERT_FALSE(old.empty());
    auto resolved = items_.front();
    resolved.auto_crop_pending = false;
    ASSERT_TRUE(view->load(resolved, 1000, false, {}, {resolved}, true));
    EXPECT_EQ(decoders(*view), old);
    resolved.distorted_info.path = folder_.write("other.mkv", "another video of the same size");
    ASSERT_TRUE(view->load(resolved, 2000, false, {}, {resolved}, true));
    for (auto* worker : old) EXPECT_TRUE(worker->cancelled);
    EXPECT_EQ(view->position(), 2000);
}

TEST_F(PlaybackTest, PausedStepsReuseOnlyCompletePairsAndResumeAtTheRequestedFrame) {
    const auto view = make_view(1);
    const auto old = decoders(*view);
    for (FakeDecoder* worker : old) {
        worker->frames = {{24, frame_pixels()}, {25, frame_pixels()}, {26, frame_pixels()}};
    }
    tick(*view);
    view->set_position(1083);
    EXPECT_EQ(presented(*view), 26);
    view->set_position(1000);
    tick(*view);
    EXPECT_EQ(presented(*view), 24);
    EXPECT_EQ(decoders(*view), old);
    view->set_playing(true);
    view->set_playing(false);
    EXPECT_EQ(presented(*view), 24);
    decoder(*view, "s:").frames = {{27, frame_pixels()}};
    view->set_position(1125);
    for (const auto* worker : old) {
        EXPECT_TRUE(worker->cancelled);
    }
}

// An unbuffered seek starts every decoder again at the new frame; a pause keeps them,
// and says so at once (paused by minimizing the window, it went on saying
// "Playing").
TEST_F(PlaybackTest, ASeekReplacesEveryDecoderAndAPauseDoesNot) {
    const auto view = make_view(2);
    const std::vector<FakeDecoder*> old = decoders(*view);
    view->set_playing(true);
    EXPECT_TRUE(ffmpeg_status(*view).playing);
    view->set_playing(false);
    EXPECT_EQ(decoders(*view), old);
    EXPECT_FALSE(ffmpeg_status(*view).playing);
    view->set_position(2000);
    for (const FakeDecoder* worker : old) {
        EXPECT_TRUE(worker->cancelled);
    }
    ASSERT_FALSE(decoders(*view).empty());
    for (const FakeDecoder* worker : decoders(*view)) {
        EXPECT_EQ(std::find(old.begin(), old.end(), worker), old.end()) << "an old decoder kept";
        EXPECT_EQ(worker->start_frame, 48);
    }
}

// Decoded again at another size (the view resized, the zoom changed), FFmpeg's
// playback still says why it plays, and not the native player: both were
// forgotten, the reason while it starts and "SDR preview (native playback
// unavailable)" after.
TEST_F(PlaybackTest, AnotherSizeKeepsWhyFfmpegPlays) {
    const auto view = make_view(1);
    const auto starting = std::get<playback::FfmpegStarting>(last_status(*view));
#ifdef VML_NATIVE_PLAYBACK
    EXPECT_FALSE(starting.native_problem.isEmpty());  // none offscreen
#endif
    const std::vector<FakeDecoder*> old = decoders(*view);
    view->resize(8, 6);  // half the video's
    view->zoom_changed();
    EXPECT_TRUE(old.front()->cancelled);
    EXPECT_EQ(std::get<playback::FfmpegStarting>(last_status(*view)), starting);
    ASSERT_TRUE(wait_until([&view] { return decoders(*view).size() == 2; }));
    const FramePixels pixels = frame_pixels();
    decoder(*view, "s:").frames = {{24, pixels}};
    decoder(*view, "d:0").frames = {{24, pixels}};
    tick(*view);
    ASSERT_EQ(presented(*view), 24);
    EXPECT_EQ(ffmpeg_status(*view).instead_of_native, !starting.native_problem.isEmpty());
}

// A file ffprobe gives no answer for (a raw .yuv it can't read, an AV2 file, a share too slow for its time
// limit) is asked once for what is loaded: it was asked again as soon as the answer was missing, without end,
// a process started dozens of times a second beside playback. A raw stream is not asked (it has no packet
// times; it is counted from its start anyway). A fresh load asks once more.
TEST_F(PlaybackTest, AFileWithNoAnswerIsAskedOnceALoad) {
#ifndef VML_NATIVE_PLAYBACK
    GTEST_SKIP() << "only native playback asks: the answer says whether to hand a file to FFmpeg's programs";
#endif
    const auto view = make_view(2);
    const auto settled = [&view] {
        // Several turns of the event loop with nothing being asked: a new ask would have started by then.
        for (int turn = 0; turn < 5; ++turn) {
            if (!wait_until([&view] { return !asking_repeats(*view); })) {
                return false;
            }
            QApplication::processEvents();
        }
        return !asking_repeats(*view);
    };
    ASSERT_TRUE(settled());
    std::vector<std::filesystem::path> asked = asked_->taken();
    std::ranges::sort(asked);
    const std::vector<std::filesystem::path> files{folder_ / "0.mkv", folder_ / "1.mkv", folder_ / "source.mkv"};
    EXPECT_EQ(asked, files);
    view->set_playing(true);  // restarts the decoders, which asks the unknown files: not these again
    view->set_position(2000);
    ASSERT_TRUE(settled());
    EXPECT_EQ(asked_->taken().size(), 3U);

    std::vector<FrameComparison> raw = items_;
    for (FrameComparison& item : raw) {
        item.distorted_info.format_name = "rawvideo";
        item.distorted_info.timed_raw = true;  // its frame rate entered: it plays
    }
    ASSERT_TRUE(view->load(raw.front(), 1000, false, {}, raw, true));  // a fresh load: only the source again
    ASSERT_TRUE(settled());
    asked = asked_->taken();
    ASSERT_EQ(asked.size(), 4U);
    EXPECT_EQ(asked.back(), folder_ / "source.mkv");
}

// A video found to repeat its packets' timestamps while FFmpeg plays it: its decoders go on, as each had asked the
// same itself before it started. Started again, the view went black for the same frames.
TEST_F(PlaybackTest, RepeatedTimestampsFoundKeepFfmpegsDecoders) {
    asked_->repeats = "0.mkv";
    const auto view = make_view(1);
    const std::vector<FakeDecoder*> before = decoders(*view);
    ASSERT_TRUE(wait_until([&view] { return !asking_repeats(*view); }));
    EXPECT_EQ(decoders(*view), before);
    for (const FakeDecoder* decoder : before) {
        EXPECT_FALSE(decoder->cancelled);
    }
}

// A test video that ends 3 frames before its stated length (a count estimated from the file's duration, or a
// scored pair's count raised to it): playback ends at its last frame. Its decoder finished and no new pair came,
// which was taken for falling behind: "Playing" for good, the button on Pause. Play there starts again from
// the first frame, as at the stated end.
TEST_F(PlaybackTest, AVideoEndingBeforeItsStatedLengthEndsPlaybackThere) {
    const auto view = make_view(1);
    double now = 100.0;
    view->clock = [&now] { return now; };
    view->set_position(9750);  // frame 234 of 240
    view->set_playing(true);
    ASSERT_TRUE(wait_until([&view] { return decoders(*view).size() == 2; }));
    const FramePixels pixels = frame_pixels();
    FakeDecoder& test_video = decoder(*view, "d:0");
    decoder(*view, "s:").frames = {{234, pixels}, {235, pixels}, {236, pixels}, {237, pixels}};
    test_video.frames = {{234, pixels}, {235, pixels}, {236, pixels}};  // its last: 236, not 239
    test_video.finish();
    ASSERT_TRUE(wait_until([&view, &test_video] { return finished(*view, test_video); }));
    tick(*view);
    ASSERT_EQ(presented(*view), 234);
    now += 1.0;  // well past the end by the clock
    tick(*view);
    ASSERT_EQ(presented(*view), 236);
    tick(*view);  // no new pair: the end
    EXPECT_FALSE(view->is_playing());
    EXPECT_FALSE(view->playback_requested());
    EXPECT_TRUE(std::holds_alternative<playback::Ended>(last_status(*view)));
    view->set_playing(true);
    EXPECT_EQ(view->position(), 0);
    EXPECT_TRUE(view->playback_requested());
}

// Play on the last frame starts again from the first frame (Brian
// 2026-11-15): it stayed on the last frame, ended again at once.
TEST_F(PlaybackTest, PlayAtTheEndStartsAgainFromTheFirstFrame) {
    const auto view = make_view(1);
    view->set_position(9958);  // frame 239 of 240 at 24 fps: the last
    ASSERT_EQ(view->position(), 9958);
    view->set_playing(true);
    EXPECT_EQ(view->position(), 0);
    // Started once the decoders just stopped have gone (the limit counts them)
    ASSERT_TRUE(wait_until([&view] { return !decoders(*view).empty(); }));
    for (const FakeDecoder* worker : decoders(*view)) {
        EXPECT_EQ(worker->start_frame, 0);
    }
    // Elsewhere, Play goes on from the frame shown
    view->set_playing(false);
    view->set_position(2000);
    view->set_playing(true);
    EXPECT_EQ(view->position(), 2000);
}

// A faster video's frames are not dropped while the other is still decoding
// them: the pair goes on frame by frame.
TEST_F(PlaybackTest, AFasterVideosFramesWaitForItsPartner) {
    const auto view = make_view(1);
    set_clock_frame(*view, 30);
    const FramePixels pixels = frame_pixels();
    FakeDecoder& source = decoder(*view, "s:");
    FakeDecoder& test = decoder(*view, "d:0");
    source.frames = {{24, pixels}, {25, pixels}, {26, pixels}};
    test.frames = {{24, pixels}};
    tick(*view);
    EXPECT_EQ(presented(*view), 24);
    ASSERT_EQ(source.frames.size(), 2U);
    EXPECT_EQ(source.frames[0].number, 25);
    EXPECT_EQ(source.frames[1].number, 26);
    test.frames = {{25, pixels}};
    tick(*view);
    EXPECT_EQ(presented(*view), 25);
}

// A failed decoder's message names a test video by its number in the list, and a failed source as the pair shown's.
TEST_F(PlaybackTest, AVideoThatCannotPlayIsNamedAsTheUserKnowsIt) {
    const auto view = make_view(2);
    std::vector<PlaybackStatus> said;
    QObject::connect(view.get(), &VideoCompareView::status_changed, view.get(),
                     [&said](const PlaybackStatus& status) { said.push_back(status); });
    emit decoder(*view, "d:0").failed("device lost");
    emit decoder(*view, "s:").failed("no such file");
    ASSERT_EQ(said.size(), 2U);
    EXPECT_EQ(said[0], PlaybackStatus(playback::Failed{1, "device lost"}));
    EXPECT_EQ(playback_line(said[0], true).toStdString(), "Video 1 could not play: device lost");
    EXPECT_EQ(playback_line(said[1], true).toStdString(), "Selected video failed: no such file");
}

// A decoder that has finished (at the end of a short clip, or failed) is deleted once the test video shown no longer
// needs it. It was kept until the window closed, with the frames it had queued: one more decoder at every switch of
// test video.
TEST_F(PlaybackTest, AFinishedDecoderNoLongerWantedIsLetGo) {
    const auto view = make_view(3);
    view->set_decoded_videos(1);
    FakeDecoder& worker = decoder(*view, "d:0");
    const QPointer<PlaybackDecoder> kept = &worker;
    worker.finish();
    // Until the view has heard so: its thread no longer runs just before it says that it has finished.
    ASSERT_TRUE(wait_until([&view, &worker] { return finished(*view, worker); }));
    EXPECT_TRUE(view->load(items_[1], 1000, false, {}, items_, true));
    QCoreApplication::sendPostedEvents(nullptr, QEvent::DeferredDelete);
    EXPECT_TRUE(kept.isNull()) << "a finished decoder kept";
}

// Zoomed, playback's frames are drawn at the tab's zoom: a source decoded at
// twice the size at the same size, one of another shape keeping its shape.
TEST_F(PlaybackTest, BothVideosArePlacedByTheSharedZoom) {
    const auto view = make_view(1);
    view->resize(20, 10);
    zoom_.factor = 2.0;  // the 16 x 12 comparison at 32 x 24
    const double ratio = view->devicePixelRatioF();
    const std::optional<Placement> place = view->zoom_placement({16, 12});
    ASSERT_TRUE(place);
    EXPECT_DOUBLE_EQ(place->width, 32 / ratio);
    EXPECT_DOUBLE_EQ(place->height, 24 / ratio);
    const std::optional<Placement> larger = view->zoom_placement({32, 24});
    ASSERT_TRUE(larger);
    EXPECT_DOUBLE_EQ(larger->width, place->width);
    EXPECT_DOUBLE_EQ(larger->height, place->height);
    const std::optional<Placement> taller = view->zoom_placement({16, 16});
    ASSERT_TRUE(taller);
    EXPECT_DOUBLE_EQ(taller->width, 32 / ratio);
    EXPECT_DOUBLE_EQ(taller->height, 32 / ratio);
}

// A video played through FFmpeg comes in whole frames, however much bigger
// than the pipe they come through, each numbered as FFmpeg wrote it. FFmpeg
// here is a stand-in that writes numbered frames, each filled with its number.
TEST_F(PlaybackTest, FramesBiggerThanThePipeComeWhole) {
    constexpr int side = 1450;  // RGBA: 8.41 MB a frame, more than platform::frame_pipe_bytes
    FrameComparison comparison = series(1).front();
    comparison.source_info.width = comparison.source_info.height = side;
    comparison.distorted_info.width = comparison.distorted_info.height = side;
    const test::ScopedVariable bytes("VML_TEST_FRAME_BYTES", std::to_string(side * side * 4));
    const test::ScopedVariable fps("VML_TEST_FPS", "24");
    const test::ScopedVariable playback("VML_TEST_PLAYBACK", "software=2:0:0:");
    StreamDecodeWorker worker(VML_TEST_CHILD, comparison, FrameSide::source, 100, {},
                              HardwareDecoding{std::nullopt, std::nullopt}, std::nullopt);
    std::vector<PlaybackFrame> frames;
    const auto take = [&] {
        for (PlaybackFrame& frame : worker.drain_through(LLONG_MAX)) {
            frames.push_back(std::move(frame));
        }
    };
    worker.start();
    ASSERT_TRUE(wait_until([&] {
        take();
        return worker.isFinished();
    }));
    take();
    ASSERT_EQ(frames.size(), 2U);
    for (std::size_t index = 0; index < frames.size(); ++index) {
        const auto number = static_cast<long long>(100 + index);
        EXPECT_EQ(frames[index].number, number);
        const std::vector<unsigned char>& pixels = *frames[index].pixels;
        EXPECT_EQ(std::count(pixels.begin(), pixels.end(), static_cast<unsigned char>(number % 251)),
                  static_cast<std::ptrdiff_t>(pixels.size()));
    }
    EXPECT_TRUE(worker.ended());
}

namespace {

// A video played by a stand-in for FFmpeg that fails or plays as `playback` says
// of each way of decoding (VML_TEST_PLAYBACK, test_child.cpp) and notes each
// way started.
class WaysOfDecoding {
public:
    WaysOfDecoding(FrameComparison comparison, const std::string& playback)
        : comparison_(std::move(comparison)), playback_("VML_TEST_PLAYBACK", playback) {
        comparison_.source_info.path = folder_.write("video.mkv", "its failed ways are kept by its path");
    }
    // Played from its start to its end: what the player said of the decoding.
    playback::FfmpegDecoding play() const {
        StreamDecodeWorker worker(VML_TEST_CHILD, comparison_, FrameSide::source, 0, {},
                                  HardwareDecoding{std::string("cuda"), std::string("cuda")}, std::nullopt);
        playback::FfmpegDecoding decoding;
        std::mutex mutex;
        QObject::connect(
            &worker, &PlaybackDecoder::ready, &worker,
            [&](const playback::FfmpegDecoding& said) {
                const std::lock_guard lock(mutex);
                decoding = said;
            },
            Qt::DirectConnection);
        worker.start();
        EXPECT_TRUE(worker.wait(QDeadlineTimer(30'000)));  // one frame: the queue never fills
        const std::lock_guard lock(mutex);
        return decoding;
    }
    // How often `way` was started.
    int started(const std::string& way) const {
        int count = 0;
        for (const auto& entry : std::filesystem::directory_iterator(log_.path())) {
            std::ifstream file(entry.path());
            const std::string text((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
            count += text.starts_with(way + " ") ? 1 : 0;
        }
        return count;
    }

private:
    test::Folder folder_;
    test::Folder log_;
    FrameComparison comparison_;
    test::ScopedVariable tool_log_{"VML_TEST_TOOL_LOG", platform::path_text(log_.path())};
    test::ScopedVariable bytes_{"VML_TEST_FRAME_BYTES", std::to_string(16 * 12 * 4)};  // series' size, RGBA
    test::ScopedVariable fps_{"VML_TEST_FPS", "24"};
    test::ScopedVariable playback_;
};

}  // namespace

// A way of decoding that failed for a file without giving a frame is not
// tried again for it: every start of playback (a seek, a loop played again)
// tried CUDA's interop first again, where it can't work, and waited for its
// failure before the frames came. Its error is still said.
TEST_F(PlaybackTest, AWayThatFailedForAFileIsNotTriedAgain) {
    const WaysOfDecoding ways(series(1).front(), "interop=0:1:0:no interop here;transfer=1:0:0:");
    const playback::FfmpegDecoding transfer{PlaybackProcessing::transfer, "no interop here"};
    EXPECT_EQ(ways.play(), transfer);
    EXPECT_EQ(ways.started("interop"), 1);
    EXPECT_EQ(ways.started("transfer"), 1);
    EXPECT_EQ(ways.play(), transfer);  // a seek, the loop again: interop not tried, its error still said
    EXPECT_EQ(ways.started("interop"), 1);
    EXPECT_EQ(ways.started("transfer"), 2);
}

// An attempt that ends with no frames, no error and exit code 0 (a start at
// the stream's end, say) is no failure of the way: it is tried again next time
// (#221's review: it was skipped for the file until the app restarted).
TEST_F(PlaybackTest, AWayThatEndedWithoutAnErrorIsTriedAgain) {
    const WaysOfDecoding ways(series(1).front(), "interop=0:0:0:;transfer=1:0:0:");
    ways.play();
    ways.play();  // a seek, say: interop tried again, as its end was no failure
    EXPECT_EQ(ways.started("interop"), 2);
}

// Issue #220: paused while playback was behind (the frames late on the clock,
// buffering left set), Play did nothing: the clock waited for a pair to come,
// and only pairs due by the clock are taken. Now it starts from the pair on
// screen, and the next pairs come as they are due.
TEST_F(PlaybackTest, PlayAfterAPauseWhileBehindGoesOn) {
    const auto view = make_view(1);  // at frame 24
    double now = 0.0;
    view->clock = [&now] { return now; };
    const FramePixels pixels = frame_pixels();
    view->set_playing(true);
    for (const char* side : {"s:", "d:0"}) {
        decoder(*view, side).frames = {{24, pixels}, {25, pixels}};
    }
    tick(*view);
    ASSERT_EQ(presented(*view), 24);
    now = 1.0;  // a second on: frame 48 due, only 25 there
    tick(*view);
    ASSERT_EQ(presented(*view), 25);
    now = 1.5;  // the clock went on from 25 as it was shown: 37 due, nothing newer there
    tick(*view);  // behind: buffering
    view->set_playing(false);
    for (const char* side : {"s:", "d:0"}) {
        decoder(*view, side).frames = {{26, pixels}, {27, pixels}, {28, pixels}};
    }
    view->set_playing(true);
    tick(*view);
    EXPECT_EQ(presented(*view), 25);  // none due yet
    now += 0.1;  // 2.4 frames on: 27 due
    tick(*view);
    EXPECT_EQ(presented(*view), 27);
}

// Issue #204: while the frames are behind the clock, the sound waits for them
// to keep up, and the status says so (the frame line shows it as "No sound:
// ..."). Not said while paused, nor once
// played again.
TEST_F(PlaybackTest, SoundHeldBackForSlowFramesIsSaid) {
    const auto view = make_view(1);
    view->set_audio_enabled(true);  // no ffplay beside this FFmpeg: nothing plays, which is not the point
    double now = 0.0;
    view->clock = [&now] { return now; };
    const FramePixels pixels = frame_pixels();
    view->set_playing(true);
    for (const char* side : {"s:", "d:0"}) {
        decoder(*view, side).frames = {{24, pixels}};
    }
    tick(*view);
    ASSERT_EQ(presented(*view), 24);
    const auto held = [&view] {
        const std::optional<playback::NoSound>& none = ffmpeg_status(*view).no_sound;
        return none && none->why == "the video plays slower than real time";
    };
    EXPECT_FALSE(held());
    now = 1.0;
    tick(*view);  // nothing newer: behind
    EXPECT_TRUE(held());
    view->set_playing(false);
    EXPECT_FALSE(held());
    view->set_playing(true);
    EXPECT_FALSE(held());
    // Audio unticked while it is held back: not said.
    now += 1.0;
    tick(*view);
    ASSERT_TRUE(held());
    view->set_audio_enabled(false);
    EXPECT_FALSE(held());
}

// ffplay found ended by itself is logged with its exit code and last error
// line, read without a blocking call on the window's thread: a second wait
// for its end was logged as one on every play to the end (KI-4).
TEST_F(PlaybackTest, SoundThatEndedByItselfIsLoggedWithoutABlockingCall) {
    const auto view = make_view(1);
    platform::ChildProcess player = platform::ChildProcess::start({VML_TEST_CHILD, "echo"});  // exits with 3
    ASSERT_TRUE(player.wait_for(std::chrono::seconds(30)));
    play_sound(*view, std::move(player));
    std::vector<std::string> told;
    platform::watch_blocking_calls(std::this_thread::get_id(),
                                   [&told](std::string_view what) { told.emplace_back(what); });
    check_audio_ended(*view);
    platform::watch_blocking_calls({}, {});
    EXPECT_EQ(told, std::vector<std::string>{});
    EXPECT_FALSE(sound_playing(*view));
    EXPECT_EQ(logged_sound(*view), "ended by itself (ffplay's exit code 3): to standard error");
}

// A reference without an audio stream: no ffplay is started for it (it could
// only fail to open the soundtrack), and the status says why, in native
// playback's words. One whose streams were not read starts it as before.
TEST_F(PlaybackTest, NoSoundIsStartedForAReferenceWithoutAudio) {
    // An "ffplay" beside this FFmpeg that cannot start: one start tried says so.
    std::ofstream(folder_ / "ffplay.exe").put('\0');
    for (const std::optional<bool> has_audio : {std::optional(false), std::optional<bool>()}) {
        SCOPED_TRACE(has_audio ? "no audio" : "not read");
        const std::string ffmpeg = platform::path_text(folder_ / "ffmpeg.exe");
        VideoCompareView view([ffmpeg] { return ffmpeg; }, zoom_);
        view.make_decoder = [](const FrameComparison&, FrameSide, long long start, const PreviewColorSettings&,
                               std::optional<Size>, QObject* parent) { return new FakeDecoder(start, parent); };
        view.ask_repeats = [](const std::string&, const std::filesystem::path&) { return false; };
        items_ = series(1);
        items_.front().source_info.has_audio = has_audio;
        ASSERT_TRUE(view.load(items_.front(), 1000, false, {}, items_, true));
        view.set_playing(true);
        view.set_audio_enabled(true);  // while playing: the soundtrack starts at once
        if (has_audio) {
            EXPECT_EQ(logged_sound(view), "not started: the reference has no audio track");
            EXPECT_FALSE(sound_playing(view));
            EXPECT_EQ(ffmpeg_status(view).no_sound, playback::no_audio_track());
        } else {
            // Tried: "could not start ffplay" (Windows refuses the file at once).
            EXPECT_TRUE(logged_sound(view).find("ffplay") != std::string::npos) << logged_sound(view);
            EXPECT_EQ(ffmpeg_status(view).no_sound, std::nullopt);
        }
        view.set_playing(false);
    }
}

}  // namespace vml::app
