// Implementations of parallel background keyframe prefetching for crop detection (crop_keyframes.h).
#include "crop_keyframes.h"

#include <algorithm>
#include <string_view>
#include <thread>
#include <utility>

#include "vml/app_log.h"
#include "vml/append.h"
#include "vml/av2_stream.h"
#include "vml/black_bars_rule.h"
#include "vml/crop_detect.h"
#include "vml/ffmpeg_tools.h"
#include "vml/frame_sync.h"
#include "vml/keyframe_previews.h"
#include "vml/number_format.h"
#include "vml/platform/system.h"
#include "vml/python_text.h"

namespace vml::crop_parts {

std::vector<std::string> one_keyframe_command(const std::string& ffmpeg, const std::string& path,
                                              const std::vector<std::string>& input, double start,
                                              const std::string& filters) {
    std::vector<std::string> command = ffmpeg_command_start(ffmpeg, {"-nostats"});
    append(command, input);
    command.insert(command.end(), {"-thread_type", "slice", "-skip_frame", "nokey", "-noaccurate_seek", "-ss",
                                   format_fixed(start, 3), as_stored, "-i", path, "-map",
                                   "0:" + std::string(video_stream), "-frames:v", "1", "-vf", filters});
    return command;
}

std::vector<std::string> keyframe_preview_command(const std::string& ffmpeg, const std::string& path,
                                                  const std::vector<std::string>& input, double start,
                                                  const BeforeSampling& before) {
    std::vector<std::string> command = one_keyframe_command(ffmpeg, path, input, start, before.luma({}));
    append(command, luma_output);
    return command;
}

unsigned keyframe_preview_jobs() {
    return std::clamp(std::thread::hardware_concurrency() / 2, 1U, 5U);
}

bool is_av2(const VideoInfo& info) { return ascii_lower(info.codec_name) == "av2"; }

unsigned keyframe_preview_jobs(const VideoInfo& info) {
    if (!samples_through_the_app(info)) {
        return keyframe_preview_jobs();
    }
    constexpr double budget = 1.7 * 1024 * 1024 * 1024;
    const double each = 40.0 * 1024 * 1024 + 45.0 * std::max(1, info.width) * std::max(1, info.height);
    const unsigned most = is_av2(info) ? std::min(2U, keyframe_preview_jobs()) : keyframe_preview_jobs();
    return std::clamp(static_cast<unsigned>(budget / each), 1U, most);
}

// ------------------------------------------------------------ KeyframePrefetch

KeyframePrefetch::KeyframePrefetch(const std::string& ffmpeg, const VideoInfo& info, const std::vector<double>& times,
                                   const CancelToken& cancel, const BeforeSampling& before)
    : path_(platform::path_text(info.path)),
      file_(info.path),
      av2_(is_av2(info) ? std::optional(info) : std::nullopt),
      // In-process decoding is used when luma can be read directly without filters.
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
        // Populate the AV2 keyframe index once before workers start so they don't all scan the file.
        try {
            av2::closed_keyframes(info.path);
        } catch (const av2::Av2StreamError&) {
            // each preview says so (av2_keyframe_luma)
        }
    }
    const std::size_t jobs = std::min<std::size_t>(keyframe_preview_jobs(info), slots_.size());
    // Must not throw after spawning workers: ~KeyframePrefetch won't run on ctor exception.
    workers_ = start_threads(
        jobs, [this] { work(); }, "Black bars in " + platform::path_text(info.path.filename()) + ", previews");
}

KeyframePrefetch::~KeyframePrefetch() {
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

void KeyframePrefetch::queue_own_frames(std::vector<Wanted> group) {
    {
        const std::lock_guard lock(mutex_);
        std::vector<OwnFrames*>& queued = own_wanted_.emplace_back();
        for (Wanted& wanted : group) {
            OwnFrames& own = own_.emplace_back();  // deque preserves element addresses for workers
            own.start = format_fixed(wanted.time, 3);
            own.software = std::move(wanted.software);
            own.cancel = run_cancel_.child();
            queued.push_back(&own);
        }
    }
    wanted_.notify_one();
}

std::optional<Pictures> KeyframePrefetch::own_frames(std::size_t number) {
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

Pictures KeyframePrefetch::take(std::size_t at) {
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

void KeyframePrefetch::stop_after(std::optional<std::size_t> last) {
    const std::size_t end = last ? *last + 1 : 0;
    const std::lock_guard lock(mutex_);
    end_ = std::min(end_, end);
    for (std::size_t at = end; at < slots_.size(); ++at) {
        if (!slots_[at].done) {
            slots_[at].cancel.cancel();  // one not started yet never starts
        }
    }
}

int KeyframePrefetch::own_frames_threads(std::size_t decoding) {
    const std::size_t share = std::thread::hardware_concurrency() / std::max<std::size_t>(1, decoding);
    return static_cast<int>(std::clamp<std::size_t>(share, 1, 16));
}

std::function<bool()> KeyframePrefetch::stopper(const CancelToken& cancel, std::chrono::seconds seconds) {
    const auto running = [&cancel] { return cancel.now() - cancel.paused_seconds(); };
    const double began = running();
    return [&cancel, running, began, seconds] {
        while (cancel.paused() && !cancel.cancelled()) {
            std::this_thread::sleep_for(50ms);  // held, as Pause holds ffmpeg.exe
        }
        return cancel.cancelled() || running() - began >= static_cast<double>(seconds.count());
    };
}

std::optional<Pictures> KeyframePrefetch::decode(const OwnFrames& own, int threads) {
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

void KeyframePrefetch::decode_group(std::vector<OwnFrames*> group, int threads) {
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

std::vector<Pictures> KeyframePrefetch::own_frames_here(const std::vector<const OwnFrames*>& group, int threads) {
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

Pictures KeyframePrefetch::decode(const Slot& slot) {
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

std::optional<Pictures> KeyframePrefetch::decode_here(const Slot& slot) {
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

void KeyframePrefetch::work() {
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

template <typename Result, typename Decode>
void KeyframePrefetch::finish(Result& pictures, std::exception_ptr& failure, bool& done, const Decode& decode_it) {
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

}  // namespace vml::crop_parts
