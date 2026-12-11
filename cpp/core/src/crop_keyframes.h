// A video's keyframe previews (crop_previews.h), decoded ahead on threads of their
// own: FFmpeg's command for one, how many at once, and their workers. Private to
// crop_detect's files.
#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <deque>
#include <exception>
#include <filesystem>
#include <functional>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include "crop_detect_parts.h"
#include "crop_previews.h"
#include "vml/app_log.h"
#include "vml/append.h"
#include "vml/av2_stream.h"
#include "vml/black_bars_rule.h"
#include "vml/cancel.h"
#include "vml/crop_detect.h"
#include "vml/ffmpeg_tools.h"
#include "vml/frame_sync.h"
#include "vml/joining_thread.h"
#include "vml/keyframe_previews.h"
#include "vml/number_format.h"
#include "vml/platform/system.h"
#include "vml/python_text.h"
#include "vml/video.h"

namespace vml::crop_parts {

// The beginning of a command that decodes the keyframe at or before `start` alone, through `filters`; its output's
// options follow. With
// -noaccurate_seek the first picture is that keyframe, where the seek lands;
// -skip_frame nokey decodes no frame after it (HEVC would decode the ones it
// holds back to put the pictures in order); slice threads keep one picture in
// flight (about 100 MB for 4K); and in software, as FFmpeg starts a GPU's
// decoder in more time than it takes to decode one picture. preview_command's
// exact frame decodes every frame from that keyframe up to `start`: for a 4K
// HEVC film's ten previews, 6.2 s against 1.9 s for their keyframes.
inline std::vector<std::string> one_keyframe_command(const std::string& ffmpeg, const std::string& path,
                                                     const std::vector<std::string>& input, double start,
                                                     const std::string& filters) {
    std::vector<std::string> command = ffmpeg_command_start(ffmpeg, {"-nostats"});
    append(command, input);
    command.insert(command.end(), {"-thread_type", "slice", "-skip_frame", "nokey", "-noaccurate_seek", "-ss",
                                   format_fixed(start, 3), as_stored, "-i", path, "-map",
                                   "0:" + std::string(video_stream), "-frames:v", "1", "-vf", filters});
    return command;
}

// A keyframe preview's: its luma alone.
inline std::vector<std::string> keyframe_preview_command(const std::string& ffmpeg, const std::string& path,
                                                         const std::vector<std::string>& input, double start,
                                                         const BeforeSampling& before) {
    std::vector<std::string> command = one_keyframe_command(ffmpeg, path, input, start, before.luma({}));
    append(command, luma_output);
    return command;
}

// How many of a video's keyframe previews are decoded at once: a keyframe's
// decode runs mostly on one thread, so ten in turn leave the CPU idle. Half
// the CPU's threads, at most five (the ten previews in two rounds): on 8
// cores, two 4K HEVC videos detected at once take 1.19 s four at a time
// against 2.65 s one at a time (three at a time: 1.36 s, as much CPU), and
// 1.04 s five at a time against 1.16 s four at a time. A CPU of 8 threads,
// often 4 cores with two threads each, keeps four.
inline unsigned keyframe_preview_jobs() {
    return std::clamp(std::thread::hardware_concurrency() / 2, 1U, 5U);
}

// Whether `info` is an AV2 video's, which only the app reads (av2_stream.h)
// and splot decodes.
inline bool is_av2(const VideoInfo& info) { return ascii_lower(info.codec_name) == "av2"; }

// As many for `info`, fewer where its decoder takes much memory: VVdeC keeps
// about 45 bytes a pixel and 40 MB besides for a keyframe given to it alone
// (75 MB at 1920x1080 and 360 MB at 3840x2160 on 10 cores, against 60 MB for
// FFmpeg's HEVC at 3840x2160; twice that where it needs the packets after),
// so its keyframes take at most the 1.7 GB a video that one VVdeC feeding all
// its previews took at 3840x2160: five at 1920x1080, four at 3840x2160, one
// at 7680x4320. AV2's splot decodes each picture on all
// the CPU's threads, which one keyframe leaves partly idle: two at most, a
// second filling them, more crowding an 8 to 16 thread PC (and splot's
// memory is taken as VVdeC's).
inline unsigned keyframe_preview_jobs(const VideoInfo& info) {
    if (!samples_through_the_app(info)) {
        return keyframe_preview_jobs();
    }
    constexpr double budget = 1.7 * 1024 * 1024 * 1024;
    const double each = 40.0 * 1024 * 1024 + 45.0 * std::max(1, info.width) * std::max(1, info.height);
    const unsigned most = is_av2(info) ? std::min(2U, keyframe_preview_jobs()) : keyframe_preview_jobs();
    return std::clamp(static_cast<unsigned>(budget / each), 1U, most);
}

// A video's keyframe previews (keyframe_preview_command, in software),
// decoded ahead on threads of their own, keyframe_preview_jobs(info) at a time
// and in order, for take_keyframe to take one by one. Each answers
// as it would in turn: a preview that ran out of time (which the others
// running beside it can cause) is run again when taken, on the taking
// thread, with the others mostly done. Once stopped after a preview
// (its keyframes are not used from there), no later one starts and those
// running are ended.
//
// Previews whose keyframe turns out to be an earlier one's are given their own
// frames instead (queue_own_frames), decoded by the same workers after the
// keyframes wanted, beside the other previews: in this process where they can
// be (software_previews_luma: those of one keyframe decoded once for them
// all), else by ffmpeg.exe.
class KeyframePrefetch {
public:
    KeyframePrefetch(const std::string& ffmpeg, const VideoInfo& info, const std::vector<double>& times,
                     const CancelToken& cancel, const BeforeSampling& before)
        : path_(platform::path_text(info.path)),
          file_(info.path),
          av2_(is_av2(info) ? std::optional(info) : std::nullopt),
          // Where ffmpeg.exe would take the luma plane as it is (from a file, not a raw stream); an AV2 video's
          // is read by the app itself, from a raw stream too
          here_((av2_ || info.input_options().empty()) && before.luma({}) == "extractplanes=y"),
          own_here_(!av2_ && here_.load()),
          ffmpeg_decodes_(!samples_through_the_app(info)),
          run_cancel_(cancel),
          slots_(times.size()) {
        for (std::size_t at = 0; at < times.size(); ++at) {
            if (!av2_) {
                slots_[at].command = keyframe_preview_command(ffmpeg, path_, info.input_options(), times[at], before);
            }
            slots_[at].start = format_fixed(times[at], 3);
            slots_[at].cancel = cancel.child();
        }
        end_ = slots_.size();
        if (av2_ && here_) {
            // Its keyframes found once, here: each worker would scan the whole file for them at once
            try {
                av2::closed_keyframes(info.path);
            } catch (const av2::Av2StreamError&) {
                // each preview says so (av2_keyframe_luma)
            }
        }
        const std::size_t jobs = std::min<std::size_t>(keyframe_preview_jobs(info), slots_.size());
        // Nothing may throw from here on: the workers wait to be told to end by the destructor, which does not run
        // for a constructor that throws.
        workers_ = start_threads(
            jobs, [this] { work(); }, "Black bars in " + platform::path_text(info.path.filename()) + ", previews");
    }
    ~KeyframePrefetch() {
        stop_after(std::nullopt);
        {
            const std::lock_guard lock(mutex_);
            for (OwnFrames& own : own_) {
                if (!own.done) {
                    own.cancel.cancel();
                }
            }
            closing_ = true;
        }
        wanted_.notify_all();
    }  // then workers_, the last member, are joined
    KeyframePrefetch(const KeyframePrefetch&) = delete;
    KeyframePrefetch& operator=(const KeyframePrefetch&) = delete;

    // Own frames to decode: the two pictures from `time` on (run_preview's
    // own frames), and ffmpeg.exe's command for them, decoding in software
    // (empty: none)
    struct Wanted {
        double time;
        std::vector<std::string> software;
    };

    // Has the workers decode those of `group`, previews of one keyframe in
    // the order of their times, after the keyframes wanted: in this process
    // where they can, else by their commands, else not at all. own_frames
    // takes them by number, counted from 0 in the order queued.
    void queue_own_frames(std::vector<Wanted> group) {
        {
            const std::lock_guard lock(mutex_);
            std::vector<OwnFrames*>& queued = own_wanted_.emplace_back();
            for (Wanted& wanted : group) {
                OwnFrames& own = own_.emplace_back();  // a deque: the workers' references to the others stay
                own.start = format_fixed(wanted.time, 3);
                own.software = std::move(wanted.software);
                own.cancel = run_cancel_.child();
                queued.push_back(&own);
            }
        }
        wanted_.notify_one();
    }

    // queue_own_frames' pictures, waiting for them; none where they were
    // not decoded (no `software` command to run). Throws what decoding them
    // threw (CropDetectError, VideoSizeChanged, Cancelled).
    std::optional<Pictures> own_frames(std::size_t number) {
        std::unique_lock lock(mutex_);
        decoded_.wait(lock, [&] { return own_[number].done; });
        OwnFrames& own = own_[number];
        const int threads = own_frames_threads(decoding_ + 1);
        lock.unlock();
        if (own.failure) {
            try {
                std::rethrow_exception(own.failure);
            } catch (const DetectionTimedOut&) {
                return decode(own, threads);  // as it would run alone
            }
        }
        return std::move(own.pictures);
    }

    // Preview `at`'s pictures, waiting for them; throws what decoding it
    // threw (CropDetectError, VideoSizeChanged, Cancelled).
    Pictures take(std::size_t at) {
        std::unique_lock lock(mutex_);
        decoded_.wait(lock, [&] { return slots_[at].done; });
        Slot& slot = slots_[at];
        lock.unlock();
        if (slot.failure) {
            try {
                std::rethrow_exception(slot.failure);
            } catch (const DetectionTimedOut&) {
                return decode(slot);  // as it would run alone
            }
        }
        return std::move(slot.pictures);
    }

    // No preview after `last` (none at all for nothing) is wanted.
    void stop_after(std::optional<std::size_t> last) {
        const std::size_t end = last ? *last + 1 : 0;
        const std::lock_guard lock(mutex_);
        end_ = std::min(end_, end);
        for (std::size_t at = end; at < slots_.size(); ++at) {
            if (!slots_[at].done) {
                slots_[at].cancel.cancel();  // one not started yet never starts
            }
        }
    }

private:
    struct Slot {
        std::vector<std::string> command;
        std::string start;   // -ss's time in the command
        CancelToken cancel;  // a part of the run's: ends this preview alone
        bool done = false;
        Pictures pictures;
        std::exception_ptr failure;
    };

    // A preview's own frames (queue_own_frames)
    struct OwnFrames {
        std::string start;                  // -ss's time
        std::vector<std::string> software;  // ffmpeg.exe's command, in software; empty: none
        CancelToken cancel;                 // a part of the run's: ends this preview alone
        bool done = false;
        std::optional<Pictures> pictures;   // none: not decoded
        std::exception_ptr failure;
    };

    // How long a preview may run (paused time not counted): a busy PC may
    // need more than a keyframe's decode takes. Its own frames, from the
    // keyframe up to its time, as long as run_preview gives them.
    static constexpr std::chrono::seconds limit = 10s;
    static constexpr std::chrono::seconds own_frames_limit = 60s;

    // The threads of an own-frame preview's decoder started while `decoding`
    // previews (it too) are decoded: their share of the CPU's threads, at
    // most FFmpeg's own number (`-threads auto`'s 16). One left to decode
    // alone gets them all, as ffmpeg.exe would: a 4K film whose one such
    // preview is decoded last took 1.49 s on two threads against ffmpeg.exe's
    // 1.22 s.
    static int own_frames_threads(std::size_t decoding) {
        const std::size_t share = std::thread::hardware_concurrency() / std::max<std::size_t>(1, decoding);
        return static_cast<int>(std::clamp<std::size_t>(share, 1, 16));
    }

    // A decode's `stop` here: held while the run is paused; true once
    // `cancel` is cancelled or the decode has run for `seconds`, paused time
    // not counted.
    static std::function<bool()> stopper(const CancelToken& cancel, std::chrono::seconds seconds) {
        const auto running = [&cancel] { return cancel.now() - cancel.paused_seconds(); };
        const double began = running();
        return [&cancel, running, began, seconds] {
            while (cancel.paused() && !cancel.cancelled()) {
                std::this_thread::sleep_for(50ms);  // held, as Pause holds ffmpeg.exe
            }
            return cancel.cancelled() || running() - began >= static_cast<double>(seconds.count());
        };
    }

    // An own-frame preview's pictures, decoded in this process where it can
    // be (its decoder on `threads` threads), else by its ffmpeg.exe command,
    // if it has one.
    std::optional<Pictures> decode(const OwnFrames& own, int threads) {
        if (own_here_.load()) {
            std::vector<Pictures> pictures = own_frames_here({&own}, threads);
            if (!pictures.empty()) {
                return std::move(pictures.front());
            }
        }
        if (own.software.empty()) {
            return std::nullopt;
        }
        std::optional<std::string> software;
        return run_detection([&](const std::optional<std::string>&) { return own.software; }, path_, own.cancel,
                             software, own_frames_limit);
    }

    // The own frames of the previews of one keyframe, the pictures of as many
    // of them as one decode gives kept for own_frames. Of those left (none can
    // be had so, or their keyframe is another that looks the same, as in a
    // still picture's video), the first as decode gives it, the others given
    // back to the workers, each alone.
    void decode_group(std::vector<OwnFrames*> group, int threads) {
        if (group.size() > 1 && own_here_.load()) {
            std::vector<Pictures> decoded;
            try {
                decoded = own_frames_here({group.begin(), group.end()}, threads);
            } catch (...) {
                // each says so itself
            }
            {
                const std::lock_guard lock(mutex_);
                for (std::size_t at = 0; at < decoded.size(); ++at) {
                    group[at]->pictures = std::move(decoded[at]);
                    group[at]->done = true;
                }
                decoding_ -= decoded.size() == group.size() ? 1 : 0;
            }
            decoded_.notify_all();
            group.erase(group.begin(), group.begin() + static_cast<std::ptrdiff_t>(decoded.size()));
        }
        if (group.empty()) {
            return;
        }
        if (group.size() > 1) {
            {
                const std::lock_guard lock(mutex_);
                for (auto own = group.end() - 1; own != group.begin(); --own) {
                    own_wanted_.push_front({*own});  // before the later keyframes'
                }
            }
            wanted_.notify_all();
        }
        OwnFrames& own = *group.front();
        finish(own.pictures, own.failure, own.done, [&] { return decode(own, threads); });
    }

    // The two pictures of each of the first of `group` decoded in this
    // process (software_previews_luma): the same lumas as their ffmpeg.exe
    // commands'. None where FFmpeg here leaves them to ffmpeg.exe, which then
    // decodes this video's own frames from here on. Throws as decode_here.
    std::vector<Pictures> own_frames_here(const std::vector<const OwnFrames*>& group, int threads) {
        const CancelToken& cancel = group.front()->cancel;
        cancel.throw_if_cancelled();
        std::vector<long long> starts;
        for (const OwnFrames* own : group) {
            starts.push_back(microseconds_of(own->start).value());  // as FFmpeg reads -ss's text
        }
        std::vector<LumaPicture> lumas;
        const auto target = [&lumas](int width, int height, std::string_view pix_fmt) -> unsigned char* {
            if (!luma_in_its_own_depth(std::string(pix_fmt))) {
                return nullptr;  // ffmpeg.exe's command would not take its luma as it is either
            }
            LumaPicture& picture = lumas.emplace_back();
            picture.width = width;
            picture.height = height;
            picture.luma.resize(static_cast<std::size_t>(width) * static_cast<std::size_t>(height));
            return picture.luma.data();
        };
        const std::string about = "Black bars in " + platform::path_text(file_.filename()) + ": ";
        std::vector<int> counts;
        std::string why;
        const KeyframeLuma decoded = software_previews_luma(file_, starts, 2, threads, stopper(cancel, own_frames_limit),
                                                            target, counts, why);
        if (decoded == KeyframeLuma::stopped) {
            cancel.throw_if_cancelled();
            throw DetectionTimedOut("Crop detection timed out (" + path_ + ")");
        }
        std::vector<Pictures> previews;
        if (decoded == KeyframeLuma::refused) {
            if (own_here_.exchange(false)) {
                logger.info(about + "own frames not decoded in this process from here: " + why);
            }
            return previews;
        }
        auto picture = lumas.begin();
        for (std::size_t at = 0; at < counts.size(); ++at) {
            logger.info(about + "the frames at " + group[at]->start + " s decoded in this process");
            Pictures& pictures = previews.emplace_back();
            for (int taken = 0; taken < counts[at]; ++taken) {
                add_picture(pictures, std::move(*picture++), Keep::edges);
            }
        }
        return previews;
    }

    // Decoded in this process where it can be, else by ffmpeg.exe; a
    // video whose codec the app decodes itself (VVC: VVdeC) only here, its
    // previews then their own frames (keyframe_previews).
    Pictures decode(const Slot& slot) {
        if (here_.load()) {
            if (std::optional<Pictures> pictures = decode_here(slot)) {
                return std::move(*pictures);
            }
        }
        if (!ffmpeg_decodes_) {
            throw CropDetectError("its keyframes are not decoded by the app's decoder here");
        }
        std::optional<std::string> software;
        return run_detection([&](const std::optional<std::string>&) { return slot.command; }, path_, slot.cancel,
                             software, limit);
    }

    // The command's picture decoded in this process (software_keyframe_luma):
    // the same luma, without starting a program. Nothing where FFmpeg here
    // leaves it to ffmpeg.exe, which then decodes this video's previews from
    // here on. Throws as run_detection throws for a preview stopped or out of
    // time.
    std::optional<Pictures> decode_here(const Slot& slot) {
        const CancelToken& cancel = slot.cancel;
        cancel.throw_if_cancelled();
        const std::function<bool()> stop = stopper(cancel, limit);
        LumaPicture picture;
        const auto target = [&picture](int width, int height, std::string_view pix_fmt) -> unsigned char* {
            if (!luma_in_its_own_depth(std::string(pix_fmt))) {
                return nullptr;  // ffmpeg.exe's command would not take its luma as it is either
            }
            picture.width = width;
            picture.height = height;
            picture.luma.resize(static_cast<std::size_t>(width) * static_cast<std::size_t>(height));
            return picture.luma.data();
        };
        const std::string about = "Black bars in " + platform::path_text(file_.filename()) + ": ";
        std::string why;
        const long long start_us = microseconds_of(slot.start).value();  // as FFmpeg reads -ss's text
        const KeyframeLuma decoded =
            av2_ ? av2_keyframe_luma(*av2_, static_cast<double>(start_us) / 1e6, stop, target, why)
                 : software_keyframe_luma(file_, start_us, stop, target, why);
        switch (decoded) {
        case KeyframeLuma::picture: {
            logger.info(about + "the keyframe before " + slot.start + " s decoded in this process");
            Pictures pictures;
            add_picture(pictures, std::move(picture), Keep::edges);
            return pictures;
        }
        case KeyframeLuma::none:
            logger.info(about + "no keyframe from " + slot.start + " s, by a decode in this process");
            return Pictures{};
        case KeyframeLuma::stopped:
            cancel.throw_if_cancelled();
            throw DetectionTimedOut("Crop detection timed out (" + path_ + ")");
        case KeyframeLuma::refused:
            break;
        }
        if (here_.exchange(false)) {
            logger.info(about + "keyframes not decoded in this process from here: " + why);
        }
        return std::nullopt;
    }

    // A worker: decodes the next keyframe preview wanted, else the next own
    // frames queued (a keyframe's together), until the prefetch ends.
    void work() {
        while (true) {
            std::unique_lock lock(mutex_);
            wanted_.wait(lock, [&] { return next_ < end_ || !own_wanted_.empty() || closing_; });
            if (next_ < end_) {
                Slot& slot = slots_[next_++];
                ++decoding_;
                lock.unlock();
                finish(slot.pictures, slot.failure, slot.done, [&] { return decode(slot); });
            } else if (!own_wanted_.empty()) {
                std::vector<OwnFrames*> group = std::move(own_wanted_.front());
                own_wanted_.pop_front();
                const int threads = own_frames_threads(++decoding_);
                lock.unlock();
                decode_group(std::move(group), threads);
            } else {
                return;
            }
        }
    }

    // A preview's decode run on a worker, its last for now: its pictures or
    // what it threw kept for the taking thread (under the lock), which is
    // then woken.
    template <typename Result, typename Decode>
    void finish(Result& pictures, std::exception_ptr& failure, bool& done, const Decode& decode_it) {
        Result decoded{};
        std::exception_ptr thrown;
        try {
            decoded = decode_it();
        } catch (...) {
            thrown = std::current_exception();
        }
        {
            const std::lock_guard lock(mutex_);
            pictures = std::move(decoded);
            failure = thrown;
            done = true;
            --decoding_;
        }
        decoded_.notify_all();
    }

    std::string path_;
    std::filesystem::path file_;
    std::optional<VideoInfo> av2_;  // an AV2 video's: its keyframes by av2_keyframe_luma
    std::atomic<bool> here_;        // previews still decoded in this process (decode_here)
    std::atomic<bool> own_here_;    // own frames still decoded in this process (own_frames_here)
    bool ffmpeg_decodes_;           // whether ffmpeg.exe may decode them where this process does not
    CancelToken run_cancel_;        // the run's: the own frames' tokens are parts of it
    std::mutex mutex_;
    std::condition_variable wanted_;  // a preview queued, or the prefetch ending
    std::deque<OwnFrames> own_;
    std::deque<std::vector<OwnFrames*>> own_wanted_;  // those not started, a keyframe's together
    std::size_t decoding_ = 0;  // the decodes the workers are running
    bool closing_ = false;      // no more work: the workers end
    std::condition_variable decoded_;
    std::vector<Slot> slots_;
    std::size_t next_ = 0;  // the next preview a worker takes
    std::size_t end_ = 0;   // the previews from here are not wanted
    std::vector<JoiningThread> workers_;
};

}  // namespace vml::crop_parts
