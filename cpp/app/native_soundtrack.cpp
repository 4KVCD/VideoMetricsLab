#include "native_soundtrack.h"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <exception>
#include <memory>
#include <utility>

#include "ffmpeg_api.h"
#include "native_probe.h"
#include "sound_converter.h"
#include "sound_output.h"
#include "sound_queue.h"
#include "vml/app_log.h"
#include "vml/platform/system.h"
#include "window_helpers.h"

namespace vml::app {

namespace {

// Log soundtrack failures once per (reference, reason) pair so repeated restarts
// don't spam the log (#204); UI status line and Advanced info report them too.
void log_failure(const std::filesystem::path& reference, const QString& why) {
    static std::mutex mutex;
    static std::pair<std::filesystem::path, QString> last;
    {
        const std::lock_guard lock(mutex);
        if (last.first == reference && last.second == why) {
            return;
        }
        last = {reference, why};
    }
    app_log::write(app_log::Level::info, "vml.native_playback", "Video Compare plays no sound: " + why.toStdString());
}

// Target decoded audio buffer ahead of the device, and preroll threshold.
constexpr double queued_ms = 300;
constexpr double ready_ms = 100;

// Demuxer and decoder state for the soundtrack stream.
struct Reader {
    OwnedInput format;
    OwnedCodec codec;
    OwnedPacket packet;
    OwnedFrame frame;
    int stream = -1;
    // Video stream index used for fast cue-based seeking (mkvmerge indexes video only).
    int video = -1;
    AVRational time_base{};
    double file_start_ms = 0;  // Container start_time in ms.
    bool draining = false;
    bool ended = false;
};

}  // namespace

FfmpegSoundtrack::FfmpegSoundtrack(std::filesystem::path path, int start_ms, bool enabled) : path_(std::move(path)) {
    enabled_ = enabled;
    wanted_ms_ = std::max(0, start_ms);  // File-relative until first-frame offset arrives.
    thread_ = std::thread([this] { run(); });
}

FfmpegSoundtrack::~FfmpegSoundtrack() {
    {
        const std::lock_guard lock(mutex_);
        stop_ = true;
    }
    changed_.notify_all();
    thread_.join();
}

std::optional<playback::NoSound> FfmpegSoundtrack::failed() const {
    const std::lock_guard lock(mutex_);
    return failed_;
}

void FfmpegSoundtrack::fail_locked(const playback::NoSound& why) {
    if (!failed_) {
        log_failure(path_, why.why);
    }
    failed_ = why;
    ready_ = false;
    clock_ms_.reset();
}

void FfmpegSoundtrack::set_failed(const playback::NoSound& why) {
    {
        const std::lock_guard lock(mutex_);
        // A timeout decision may race a completed preroll or a fatal error.
        if (why.kind == playback::NoSound::Kind::preroll_timed_out && (ready_ || failed_)) {
            return;
        }
        fail_locked(why);
        want_playing_ = false;
    }
    changed_.notify_all();
    clock_.set_playing(false);
}

void FfmpegSoundtrack::clear_failed() {
    const std::lock_guard lock(mutex_);
    if (failed_ && failed_->kind == playback::NoSound::Kind::preroll_timed_out) {
        failed_.reset();
    }
}

void FfmpegSoundtrack::set_offset(int first_ms, int position_ms) {
    clock_.set_offset(first_ms);
    if (!failed()) {
        seek(position_ms);
    }
}

void FfmpegSoundtrack::seek(int position_ms) {
    clock_.restart();
    {
        const std::lock_guard lock(mutex_);
        ready_ = false;
        clock_ms_.reset();
        wanted_ms_ = std::max(0, position_ms + clock_.offset_ms());
    }
    changed_.notify_all();
}

void FfmpegSoundtrack::set_playing(bool playing) {
    if (failed()) {
        return;
    }
    clock_.set_playing(playing);
    {
        const std::lock_guard lock(mutex_);
        want_playing_ = playing;
    }
    changed_.notify_all();
}

void FfmpegSoundtrack::set_enabled(bool enabled) {
    const std::lock_guard lock(mutex_);
    enabled_ = enabled;
}

SoundSample FfmpegSoundtrack::poll() {
    SoundSample sample;
    std::optional<double> reading;
    {
        const std::lock_guard lock(mutex_);
        if (failed_) {
            sample.state = SoundState::failed;
        } else if (ready_) {
            sample.state = SoundState::ready;
            reading = clock_ms_;
        }
    }
    sample.position_ms = clock_.poll(reading, seconds_now());
    sample.reading_ms = clock_.reading_ms();
    return sample;
}

bool FfmpegSoundtrack::stopping() const {
    const std::lock_guard lock(mutex_);
    return stop_;
}

int FfmpegSoundtrack::interrupted(void* self) { return static_cast<FfmpegSoundtrack*>(self)->stopping() ? 1 : 0; }

// Worker-thread soundtrack player: demuxes/decodes audio, feeds WASAPI/AudioQueue,
// handles seeks, and publishes the device playback clock.
class FfmpegSoundtrack::Player {
public:
    explicit Player(FfmpegSoundtrack& soundtrack) : soundtrack_(soundtrack) {}
    Player(const Player&) = delete;
    Player& operator=(const Player&) = delete;

    // Open audio stream and output device; returns false on failure.
    bool open() {
        if (!open_file()) {
            return false;
        }
        return open_device();
    }
    // Run playback loop until stopped or an error occurs.
    void play();
    void fail(const QString& why) { fail(playback::NoSound{playback::NoSound::Kind::other, why}); }
    void fail(const playback::NoSound& why);

private:
    bool open_file();
    bool open_device();
    double queued_sound_ms() const { return static_cast<double>(queue_.frames()) * 1000.0 / output_->rate(); }
    bool make_seek(double position_ms);
    bool fill_queue();
    bool decode_some();
    bool submit_packet();
    bool decoder_result(int result);
    int take_sound();
    bool audio_error(int result);  // Report a fatal audio error and return false.
    bool reopen_device();

    FfmpegSoundtrack& soundtrack_;
    Reader reader_;
    bool damaged_said_ = false;  // Log damaged-frame skip once.

    std::unique_ptr<SoundOutput> output_;
    SoundQueue queue_;
    std::optional<SoundConverter> converter_;
    double target_ms_ = 0;  // First device sample on the file timeline after the last seek.
    bool anchored_ = false;
    bool started_ = false;
    bool ready_ = false;
};

void FfmpegSoundtrack::run() {
    Player player(*this);
    try {
        if (player.open()) {
            player.play();
        }
    } catch (const std::exception& error) {
        // Report failure and keep video playing silently instead of terminating.
        player.fail(QStringLiteral("the reference's audio could not be read: %1")
                        .arg(QString::fromLocal8Bit(error.what())));
    }
}

void FfmpegSoundtrack::Player::fail(const playback::NoSound& why) {
    const std::lock_guard lock(soundtrack_.mutex_);
    soundtrack_.fail_locked(why);
}

bool FfmpegSoundtrack::Player::open_file() {
    const MediaOpening opening =
        open_media(reader_.format, soundtrack_.path_, AVIOInterruptCB{&FfmpegSoundtrack::interrupted, &soundtrack_});
    if (!opening) {
        if (opening.step == MediaOpening::Step::out_of_memory) {
            fail(QStringLiteral("Out of memory"));
        } else if (!soundtrack_.stopping()) {
            fail(QStringLiteral("the reference's audio could not be read: %1").arg(av_error_text(opening.error)));
        }
        return false;
    }
    const AVCodec* decoder = nullptr;
    reader_.stream = av_find_best_stream(reader_.format.get(), AVMEDIA_TYPE_AUDIO, -1, -1, &decoder, 0);
    if (reader_.stream < 0 || decoder == nullptr) {
        fail(playback::no_audio_track());
        return false;
    }
    reader_.video = av_find_best_stream(reader_.format.get(), AVMEDIA_TYPE_VIDEO, -1, -1, nullptr, 0);
    read_only(*reader_.format, reader_.stream);
    const AVStream* stream = reader_.format->streams[reader_.stream];
    reader_.time_base = stream->time_base;
    reader_.file_start_ms =
        reader_.format->start_time == AV_NOPTS_VALUE ? 0 : static_cast<double>(reader_.format->start_time) / 1000;
    reader_.codec = codec_for_stream(decoder, *stream);
    reader_.packet.reset(av_packet_alloc());
    reader_.frame.reset(av_frame_alloc());
    if (!reader_.codec || !reader_.packet || !reader_.frame) {
        fail(QStringLiteral("Out of memory"));
        return false;
    }
    if (const int result = avcodec_open2(reader_.codec.get(), decoder, nullptr); result < 0) {
        fail(QStringLiteral("the reference's audio could not be read: %1").arg(av_error_text(result)));
        return false;
    }
    // Log selected audio stream metadata for troubleshooting (#204).
    app_log::write(app_log::Level::info, "vml.playback",
                   "Video Compare's sound (native): the reference's track " + std::to_string(reader_.stream) + ", " +
                       decoder->name + ", " + std::to_string(reader_.codec->ch_layout.nb_channels) + " channels, " +
                       std::to_string(reader_.codec->sample_rate) + " Hz");
    return true;
}

// Negotiate the device format. The decoded frames supply the input format.
bool FfmpegSoundtrack::Player::open_device() {
    output_ = make_sound_output();
    AVChannelLayout out_layout{};
    const QString error = output_->open(reader_.codec->sample_rate, out_layout);
    if (!error.isEmpty()) {
        av_channel_layout_uninit(&out_layout);
        fail(error);
        return false;
    }
    const int channels = out_layout.nb_channels;
    const AVSampleFormat sample_format = output_->floating_point() ? AV_SAMPLE_FMT_FLT : AV_SAMPLE_FMT_S16;
    converter_.emplace(queue_, std::move(out_layout), sample_format, output_->rate());
    app_log::write(app_log::Level::info, "vml.playback",
                   "Video Compare's sound (native): the sound device opened, " + std::to_string(channels) +
                       " channels, " + std::to_string(output_->rate()) + " Hz");
    return true;
}

bool FfmpegSoundtrack::Player::reopen_device() {
    output_.reset();
    started_ = false;
    if (!open_device()) {
        return false;
    }
    // Restore the heard position through the normal seek path. A user seek
    // arriving while the device was opening always takes precedence.
    const std::lock_guard lock(soundtrack_.mutex_);
    if (!soundtrack_.wanted_ms_) {
        soundtrack_.wanted_ms_ = soundtrack_.clock_ms_.value_or(target_ms_);
    }
    return true;
}

void FfmpegSoundtrack::Player::play() {
    while (!soundtrack_.stopping()) {
        if (output_->needs_reopen() && !reopen_device()) {
            return;
        }
        std::optional<double> seek;
        bool want_playing = false;
        bool enabled = true;
        {
            const std::lock_guard lock(soundtrack_.mutex_);
            seek = std::exchange(soundtrack_.wanted_ms_, std::nullopt);
        }
        if (seek && !make_seek(*seek)) return;
        if (!fill_queue()) {
            return;
        }
        const bool prepared = reader_.ended || queued_sound_ms() >= ready_ms;
        {
            // File I/O can outlast a seek, pause, mute or preroll timeout.
            // Never start the old buffer with an earlier playback request.
            const std::lock_guard lock(soundtrack_.mutex_);
            if (soundtrack_.stop_ || soundtrack_.wanted_ms_) {
                continue;
            }
            want_playing = soundtrack_.want_playing_ && !soundtrack_.failed_;
            enabled = soundtrack_.enabled_;
            if (!ready_ && prepared && !soundtrack_.failed_) {
                ready_ = true;
                soundtrack_.ready_ = true;
                soundtrack_.clock_ms_ = target_ms_;
            }
        }
        if (want_playing && ready_ && !started_) {
            if (!output_->start(queue_, enabled, reader_.ended)) {
                fail(QStringLiteral("the sound device can't play"));
                return;
            }
            started_ = true;
        } else if (!want_playing && started_) {
            output_->pause();
            started_ = false;
        }
        if (!started_) {
            std::unique_lock lock(soundtrack_.mutex_);
            // Wait for state changes; periodic timeout polls macOS device changes.
            soundtrack_.changed_.wait_for(lock, std::chrono::milliseconds(100), [this, want_playing] {
                return soundtrack_.stop_ || soundtrack_.wanted_ms_ ||
                       (soundtrack_.want_playing_ && !soundtrack_.failed_) != want_playing;
            });
            continue;
        }
        if (!output_->pump(queue_, enabled, reader_.ended)) {
            fail(QStringLiteral("the sound device can't play"));
            return;
        }
        if (const auto elapsed = output_->elapsed_ms()) {
            const std::lock_guard lock(soundtrack_.mutex_);
            if (!soundtrack_.wanted_ms_ && !soundtrack_.failed_) {
                soundtrack_.clock_ms_ = target_ms_ + *elapsed;
            }
        }
    }
    if (started_) {
        output_->pause();
    }
}

// Reset device/queue/decoder and seek to `position_ms` on the file timeline.
bool FfmpegSoundtrack::Player::make_seek(double position_ms) {
    output_->reset(started_);
    started_ = false;
    converter_->reset();
    reader_.draining = false;
    reader_.ended = false;
    avcodec_flush_buffers(reader_.codec.get());
    target_ms_ = position_ms;
    anchored_ = false;
    ready_ = false;
    // Seek via the video stream when present: mkvmerge writes cues for video only,
    // so audio-only seeks linearly scan the file and time out preroll (#204).
    // Temporarily un-discard video during the seek, then trim pre-target audio.
    const double seconds = (position_ms + reader_.file_start_ms) / 1000;
    if (reader_.video >= 0) {
        AVStream* video = reader_.format->streams[reader_.video];
        video->discard = AVDISCARD_DEFAULT;
        const auto stamp = static_cast<std::int64_t>(seconds * AV_TIME_BASE);
        const int sought = avformat_seek_file(reader_.format.get(), -1, INT64_MIN, stamp, stamp, 0);
        video->discard = AVDISCARD_ALL;
        if (sought >= 0) return true;
    }
    const auto stamp = static_cast<std::int64_t>(seconds / av_q2d(reader_.time_base));
    const int result = av_seek_frame(reader_.format.get(), reader_.stream, stamp, AVSEEK_FLAG_BACKWARD);
    return result >= 0 || audio_error(result);
}

// Decode until `queued_ms` is buffered, EOF is reached, or a new seek arrives.
bool FfmpegSoundtrack::Player::fill_queue() {
    while (!reader_.ended && queued_sound_ms() < queued_ms) {
        if (!decode_some() || soundtrack_.stopping()) {
            return false;
        }
        const std::lock_guard lock(soundtrack_.mutex_);
        if (soundtrack_.wanted_ms_) {
            break;  // Yield to handle the newly requested seek.
        }
    }
    return true;
}

bool FfmpegSoundtrack::Player::audio_error(int result) {
    if (!soundtrack_.stopping()) {
        fail(QStringLiteral("the reference's audio could not be read: %1").arg(av_error_text(result)));
    }
    return false;
}

// Only read a packet after receive_frame has requested input. FFmpeg guarantees
// send_packet cannot then return EAGAIN, so no pending packet is lost on a seek.
bool FfmpegSoundtrack::Player::submit_packet() {
    const int read = av_read_frame(reader_.format.get(), reader_.packet.get());
    if (read == AVERROR_EOF) {
        reader_.draining = true;
        const int sent = avcodec_send_packet(reader_.codec.get(), nullptr);
        return sent >= 0 || audio_error(sent);
    }
    if (read < 0) return audio_error(read);
    int result = 0;
    if (reader_.packet->stream_index == reader_.stream) {
        result = avcodec_send_packet(reader_.codec.get(), reader_.packet.get());
    }
    av_packet_unref(reader_.packet.get());
    return decoder_result(result);
}

bool FfmpegSoundtrack::Player::decode_some() {
    const int result = avcodec_receive_frame(reader_.codec.get(), reader_.frame.get());
    if (result == AVERROR_EOF) {
        // First exhaust the codec, then the resampler. Only then can the
        // device safely treat the last queued samples as the end of the track.
        const int flushed = converter_->finish();
        if (flushed < 0) return audio_error(flushed);
        reader_.ended = true;
        return true;
    }
    if (result >= 0) {
        const int made = take_sound();
        av_frame_unref(reader_.frame.get());
        return made >= 0 || audio_error(made);
    }
    if (result == AVERROR(EAGAIN) && !reader_.draining) return submit_packet();
    return decoder_result(result);
}

bool FfmpegSoundtrack::Player::decoder_result(int result) {
    if (result >= 0) return true;
    if (result == AVERROR_INVALIDDATA) {
        if (!damaged_said_) {
            damaged_said_ = true;
            app_log::write(app_log::Level::info, "vml.playback",
                           "Video Compare's sound (native): a damaged frame of the reference's audio passed over");
        }
        return true;
    }
    return audio_error(result);
}

int FfmpegSoundtrack::Player::take_sound() {
    const auto& frame = *reader_.frame;
    if (!anchored_) {
        const auto stamp = frame.best_effort_timestamp == AV_NOPTS_VALUE ? frame.pts : frame.best_effort_timestamp;
        if (stamp != AV_NOPTS_VALUE) {
            const double first_ms = av_q2d(reader_.time_base) * static_cast<double>(stamp) * 1000 - reader_.file_start_ms;
            converter_->start_at(first_ms - target_ms_);
        }
        anchored_ = true;
    }
    return converter_->append(frame);
}

}  // namespace vml::app
