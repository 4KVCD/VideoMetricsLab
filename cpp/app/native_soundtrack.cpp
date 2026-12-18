#include "native_soundtrack.h"

#ifdef _WIN32
#include <audioclient.h>
#include <mmdeviceapi.h>
#include <wrl/client.h>
#else
#include <AudioToolbox/AudioToolbox.h>
#include <Block.h>
#include <CoreAudio/CoreAudio.h>
#include <CoreFoundation/CoreFoundation.h>
#include <dispatch/dispatch.h>
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cmath>
#include <exception>
#include <memory>
#include <utility>
#include <vector>

#include "ffmpeg_api.h"
#include "native_probe.h"
#include "sound_queue.h"
#include "vml/app_log.h"
#include "vml/platform/system.h"
#include "window_helpers.h"

#ifdef _WIN32
using Microsoft::WRL::ComPtr;
#endif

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
#ifdef _WIN32
// WASAPI shared-mode buffer duration: 100 ms (in 100 ns units).
constexpr REFERENCE_TIME buffer_hns = 1'000'000;
#else
// CoreAudio AudioQueue buffers: 4 x 25 ms = 100 ms total, matching Windows.
constexpr int queue_buffers = 4;
constexpr double queue_buffer_ms = 25;
#endif

QString error_text(int code) {
    std::array<char, AV_ERROR_MAX_STRING_SIZE> text{};
    av_strerror(code, text.data(), text.size());
    return QString::fromUtf8(text.data());
}

// Demuxer, decoder, and resampler state for the soundtrack stream.
struct Reader {
    AVFormatContext* format = nullptr;
    AVCodecContext* codec = nullptr;
    AVPacket* packet = nullptr;
    AVFrame* frame = nullptr;
    SwrContext* resampler = nullptr;
    int stream = -1;
    // Video stream index used for fast cue-based seeking (mkvmerge indexes video only).
    int video = -1;
    AVRational time_base{};
    double file_start_ms = 0;  // Container start_time in ms.
    bool draining = false;
    bool ended = false;

    Reader() = default;
    Reader(const Reader&) = delete;
    Reader& operator=(const Reader&) = delete;
    ~Reader() {
        swr_free(&resampler);
        av_frame_free(&frame);
        av_packet_free(&packet);
        avcodec_free_context(&codec);
        avformat_close_input(&format);
    }
};

#ifdef _WIN32
// RAII wrapper for a Win32 event handle.
struct EventHandle {
    HANDLE handle = nullptr;
    EventHandle() : handle(CreateEventW(nullptr, FALSE, FALSE, nullptr)) {}
    ~EventHandle() {
        if (handle != nullptr) {
            CloseHandle(handle);
        }
    }
    EventHandle(const EventHandle&) = delete;
    EventHandle& operator=(const EventHandle&) = delete;
};
#endif

#ifdef __APPLE__
// Mapping between CoreAudio speaker labels and FFmpeg AVChannel (matches FFmpeg's AudioToolbox).
constexpr std::array<std::pair<AudioChannelLabel, AVChannel>, 11> speakers{{
    {kAudioChannelLabel_Left, AV_CHAN_FRONT_LEFT},
    {kAudioChannelLabel_Right, AV_CHAN_FRONT_RIGHT},
    {kAudioChannelLabel_Center, AV_CHAN_FRONT_CENTER},
    {kAudioChannelLabel_LFEScreen, AV_CHAN_LOW_FREQUENCY},
    {kAudioChannelLabel_LeftSurround, AV_CHAN_SIDE_LEFT},
    {kAudioChannelLabel_RightSurround, AV_CHAN_SIDE_RIGHT},
    {kAudioChannelLabel_RearSurroundLeft, AV_CHAN_BACK_LEFT},
    {kAudioChannelLabel_RearSurroundRight, AV_CHAN_BACK_RIGHT},
    {kAudioChannelLabel_CenterSurround, AV_CHAN_BACK_CENTER},
    {kAudioChannelLabel_LeftCenter, AV_CHAN_FRONT_LEFT_OF_CENTER},
    {kAudioChannelLabel_RightCenter, AV_CHAN_FRONT_RIGHT_OF_CENTER},
}};

// Returns true for non-speaker / discrete CoreAudio channel labels (e.g. built-in Mac devices).
bool unlabelled(AudioChannelLabel label) {
    return label == kAudioChannelLabel_Unknown || label == kAudioChannelLabel_Unused ||
           label == kAudioChannelLabel_UseCoordinates || label == kAudioChannelLabel_Discrete ||
           (label >> 16) == 1;  // kAudioChannelLabel_Discrete_N
}

// Default macOS output device's speaker labels and total output latency.
struct OutputDevice {
    std::vector<unsigned> labels;
    double latency_ms = 0;
};

std::optional<AudioObjectID> default_output_device() {
    const AudioObjectPropertyAddress where{kAudioHardwarePropertyDefaultOutputDevice, kAudioObjectPropertyScopeGlobal,
                                           kAudioObjectPropertyElementMain};
    AudioObjectID device = kAudioObjectUnknown;
    UInt32 size = sizeof device;
    if (AudioObjectGetPropertyData(kAudioObjectSystemObject, &where, 0, nullptr, &size, &device) != noErr ||
        device == kAudioObjectUnknown) {
        return std::nullopt;
    }
    return device;
}

// Read a UInt32 CoreAudio property, returning 0 if unavailable.
UInt32 number_of(AudioObjectID object, AudioObjectPropertySelector selector, AudioObjectPropertyScope scope) {
    const AudioObjectPropertyAddress where{selector, scope, kAudioObjectPropertyElementMain};
    UInt32 value = 0;
    UInt32 size = sizeof value;
    return AudioObjectGetPropertyData(object, &where, 0, nullptr, &size, &value) == noErr ? value : 0;
}

// Extract speaker channel labels from an AudioChannelLayout (expanding tags/bitmaps
// via AudioFormatGetProperty), clamped to the buffer's actual byte size.
std::vector<unsigned> labels_of(const AudioChannelLayout& layout, std::size_t bytes) {
    const AudioChannelLayout* spelled = &layout;
    std::vector<char> expanded;
    if (layout.mChannelLayoutTag != kAudioChannelLayoutTag_UseChannelDescriptions) {
        const bool bitmap = layout.mChannelLayoutTag == kAudioChannelLayoutTag_UseChannelBitmap;
        const AudioFormatPropertyID property =
            bitmap ? kAudioFormatProperty_ChannelLayoutForBitmap : kAudioFormatProperty_ChannelLayoutForTag;
        const void* given = bitmap ? static_cast<const void*>(&layout.mChannelBitmap)
                                   : static_cast<const void*>(&layout.mChannelLayoutTag);
        UInt32 size = 0;
        if (AudioFormatGetPropertyInfo(property, sizeof(UInt32), given, &size) != noErr || size == 0) {
            return {};
        }
        expanded.resize(size);
        if (AudioFormatGetProperty(property, sizeof(UInt32), given, &size, expanded.data()) != noErr) {
            return {};
        }
        spelled = reinterpret_cast<const AudioChannelLayout*>(expanded.data());
        bytes = size;
    }
    constexpr std::size_t head = offsetof(AudioChannelLayout, mChannelDescriptions);
    const std::size_t held = bytes < head ? 0 : (bytes - head) / sizeof(AudioChannelDescription);
    std::vector<unsigned> labels;
    for (std::size_t i = 0; i < std::min<std::size_t>(spelled->mNumberChannelDescriptions, held); ++i) {
        labels.push_back(spelled->mChannelDescriptions[i].mChannelLabel);
    }
    return labels;
}

OutputDevice default_output() {
    OutputDevice found;
    const std::optional<AudioObjectID> device = default_output_device();
    if (!device) {
        return found;
    }
    const AudioObjectPropertyAddress layout_at{kAudioDevicePropertyPreferredChannelLayout,
                                               kAudioObjectPropertyScopeOutput, kAudioObjectPropertyElementMain};
    UInt32 size = 0;
    if (AudioObjectGetPropertyDataSize(*device, &layout_at, 0, nullptr, &size) == noErr &&
        size >= offsetof(AudioChannelLayout, mChannelDescriptions)) {
        std::vector<char> bytes(size);
        if (AudioObjectGetPropertyData(*device, &layout_at, 0, nullptr, &size, bytes.data()) == noErr) {
            found.labels = labels_of(*reinterpret_cast<const AudioChannelLayout*>(bytes.data()),
                                     std::min<std::size_t>(size, bytes.size()));
        }
    }
    // Query device + first output stream latency at the device's nominal sample rate.
    const AudioObjectPropertyAddress streams_at{kAudioDevicePropertyStreams, kAudioObjectPropertyScopeOutput,
                                                kAudioObjectPropertyElementMain};
    AudioStreamID stream = kAudioObjectUnknown;
    UInt32 stream_size = sizeof stream;
    UInt32 stream_frames = 0;
    if (AudioObjectGetPropertyData(*device, &streams_at, 0, nullptr, &stream_size, &stream) == noErr &&
        stream_size >= sizeof stream) {
        stream_frames = number_of(stream, kAudioStreamPropertyLatency, kAudioObjectPropertyScopeGlobal);
    }
    const AudioObjectPropertyAddress rate_at{kAudioDevicePropertyNominalSampleRate, kAudioObjectPropertyScopeGlobal,
                                             kAudioObjectPropertyElementMain};
    Float64 rate = 0;
    UInt32 rate_size = sizeof rate;
    if (AudioObjectGetPropertyData(*device, &rate_at, 0, nullptr, &rate_size, &rate) != noErr) {
        rate = 0;
    }
    found.latency_ms = output_latency_ms(
        number_of(*device, kAudioDevicePropertyLatency, kAudioObjectPropertyScopeOutput), stream_frames, rate);
    return found;
}
#endif

}  // namespace

#ifdef __APPLE__
std::vector<unsigned> soundtrack_output_labels(const std::vector<unsigned>& device_labels) {
    std::vector<unsigned> speakers_found;
    for (const unsigned label : device_labels) {
        if (unlabelled(label)) {
            continue;  // Ignore unlabelled/discrete channels.
        }
        if (ffmpeg_channel_of(label) < 0) {
            return {};  // Unknown speaker label; fall back to stereo.
        }
        if (std::find(speakers_found.begin(), speakers_found.end(), label) != speakers_found.end()) {
            return {};  // Duplicate speaker label; fall back to stereo.
        }
        speakers_found.push_back(label);
    }
    if (speakers_found.size() < 3 || speakers_found.size() > 8) {
        return {};
    }
    return speakers_found;
}

int ffmpeg_channel_of(unsigned label) {
    for (const auto& [speaker, channel] : speakers) {
        if (speaker == label) {
            return static_cast<int>(channel);
        }
    }
    return -1;
}

void soundtrack_output_layout(const std::vector<unsigned>& output, AVChannelLayout* layout) {
    if (output.empty() || av_channel_layout_custom_init(layout, static_cast<int>(output.size())) < 0) {
        av_channel_layout_default(layout, 2);
        return;
    }
    for (std::size_t i = 0; i < output.size(); ++i) {
        layout->u.map[i].id = static_cast<AVChannel>(ffmpeg_channel_of(output[i]));
    }
}

double output_latency_ms(unsigned device_frames, unsigned stream_frames, double rate) {
    return rate > 0 ? (static_cast<double>(device_frames) + stream_frames) * 1000 / rate : 0;
}
#endif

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

bool FfmpegSoundtrack::ready() const {
    const std::lock_guard lock(mutex_);
    return ready_;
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
        fail_locked(why);
        want_playing_ = false;
    }
    changed_.notify_all();
    clock_.set_playing(false);
}

void FfmpegSoundtrack::clear_failed() {
    const std::lock_guard lock(mutex_);
    failed_.reset();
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

std::optional<double> FfmpegSoundtrack::poll() {
    std::optional<double> reading;
    {
        const std::lock_guard lock(mutex_);
        reading = clock_ms_;
    }
    return clock_.poll(reading, seconds_now());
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
#ifndef _WIN32
        // Register device listener before opening so mid-open switches aren't missed.
        watch_device();
#endif
        return open_device();
    }
    // Run playback loop until stopped or an error occurs.
    void play();
    void fail(const QString& why) { fail(playback::NoSound{playback::NoSound::Kind::other, why}); }
    void fail(const playback::NoSound& why);

private:
    bool open_file();
    bool open_device();
    double queued_sound_ms() const { return static_cast<double>(queue_.frames()) * 1000.0 / rate_; }
    // Convert `ms` to audio frames, clamped to avoid overflow on corrupt timestamps.
    std::size_t frames_in(double ms) const {
        return static_cast<std::size_t>(std::llround(std::clamp(ms * rate_ / 1000, 0.0, 1e15)));
    }
    void make_seek(double position_ms);
    bool fill_queue();
    bool decode_some();
    void take_sound();
    bool feed_device(bool enabled);
    void read_clock();

    FfmpegSoundtrack& soundtrack_;
    Reader reader_;
    bool damaged_said_ = false;  // Log damaged-frame skip once.

#ifdef _WIN32
    // Default shared-mode WASAPI render endpoint in its native mix format.
    ComPtr<IMMDeviceEnumerator> devices_;
    ComPtr<IMMDevice> device_;
    ComPtr<IAudioClient> client_;
    int channels_ = 0;
    int rate_ = 0;
    std::size_t frame_bytes_ = 0;
    EventHandle ready_event_;
    UINT32 buffer_frames_ = 0;
    ComPtr<IAudioRenderClient> render_;
    ComPtr<IAudioClock> clock_;
    UINT64 frequency_ = 0;
#else
public:
    ~Player();

private:
    // AudioQueue buffer-completion callback (fires on this thread's CFRunLoop).
    static void played(void* self, AudioQueueRef queue, AudioQueueBufferRef buffer);
    // CoreAudio AudioQueue targeting the default output at the stream's sample rate.
    AudioQueueRef sound_queue_ = nullptr;
    std::array<AudioQueueBufferRef, queue_buffers> buffers_{};
    std::array<bool, queue_buffers> queued_{};
    // Total frames enqueued since clock reset, and silent underrun frames to
    // subtract from AudioQueue's sample time in read_clock().
    double given_frames_ = 0;
    double starved_frames_ = 0;
    // Active speaker labels (empty = stereo) and output hardware latency (ms).
    std::vector<unsigned> output_;
    double latency_ms_ = 0;
    // Flag set by CoreAudio default-device listener; shared_ptr outlives listener removal.
    std::shared_ptr<std::atomic<bool>> device_changed_ = std::make_shared<std::atomic<bool>>(false);
    AudioObjectPropertyListenerBlock listener_ = nullptr;
    dispatch_queue_t listener_queue_ = nullptr;
    void watch_device();
    bool follow_device();
    int channels_ = 0;
    int rate_ = 0;
    std::size_t frame_bytes_ = 0;
    std::size_t buffer_frames_ = 0;
#endif

    SoundQueue queue_;
    // Timeline anchor after last seek (`base_ms_`), next decoded timestamp, and seek target.
    double base_ms_ = 0;
    std::optional<double> next_ms_;
    double target_ms_ = 0;
    bool started_ = false;
    bool ready_ = false;
    std::vector<std::uint8_t> converted_;
};

void FfmpegSoundtrack::run() {
#ifdef _WIN32
    const HRESULT com = CoInitializeEx(nullptr, COINIT_MULTITHREADED);
#endif
    {
        // Destroy `player` before CoUninitialize().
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
#ifdef _WIN32
    if (SUCCEEDED(com)) {
        CoUninitialize();
    }
#endif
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
            fail(QStringLiteral("the reference's audio could not be read: %1").arg(error_text(opening.error)));
        }
        return false;
    }
    const AVCodec* decoder = nullptr;
    reader_.stream = av_find_best_stream(reader_.format, AVMEDIA_TYPE_AUDIO, -1, -1, &decoder, 0);
    if (reader_.stream < 0 || decoder == nullptr) {
        fail(playback::no_audio_track());
        return false;
    }
    reader_.video = av_find_best_stream(reader_.format, AVMEDIA_TYPE_VIDEO, -1, -1, nullptr, 0);
    read_only(*reader_.format, reader_.stream);
    const AVStream* stream = reader_.format->streams[reader_.stream];
    reader_.time_base = stream->time_base;
    reader_.file_start_ms =
        reader_.format->start_time == AV_NOPTS_VALUE ? 0 : static_cast<double>(reader_.format->start_time) / 1000;
    reader_.codec = avcodec_alloc_context3(decoder);
    reader_.packet = av_packet_alloc();
    reader_.frame = av_frame_alloc();
    if (reader_.codec == nullptr || reader_.packet == nullptr || reader_.frame == nullptr ||
        avcodec_parameters_to_context(reader_.codec, stream->codecpar) < 0) {
        fail(QStringLiteral("Out of memory"));
        return false;
    }
    reader_.codec->pkt_timebase = stream->time_base;
    if (const int result = avcodec_open2(reader_.codec, decoder, nullptr); result < 0) {
        fail(QStringLiteral("the reference's audio could not be read: %1").arg(error_text(result)));
        return false;
    }
    // Log selected audio stream metadata for troubleshooting (#204).
    app_log::write(app_log::Level::info, "vml.playback",
                   "Video Compare's sound (native): the reference's track " + std::to_string(reader_.stream) + ", " +
                       decoder->name + ", " + std::to_string(reader_.codec->ch_layout.nb_channels) + " channels, " +
                       std::to_string(reader_.codec->sample_rate) + " Hz");
    return true;
}

// Open the OS audio output device and initialize the SwrContext resampler.
bool FfmpegSoundtrack::Player::open_device() {
#ifdef _WIN32
    WAVEFORMATEX* mix = nullptr;
    if (FAILED(CoCreateInstance(__uuidof(MMDeviceEnumerator), nullptr, CLSCTX_ALL, IID_PPV_ARGS(&devices_))) ||
        FAILED(devices_->GetDefaultAudioEndpoint(eRender, eConsole, &device_)) ||
        FAILED(device_->Activate(__uuidof(IAudioClient), CLSCTX_ALL, nullptr, &client_)) ||
        FAILED(client_->GetMixFormat(&mix))) {
        fail(QStringLiteral("no sound device"));
        return false;
    }
    channels_ = mix->nChannels;
    rate_ = static_cast<int>(mix->nSamplesPerSec);
    bool floats = mix->wFormatTag == WAVE_FORMAT_IEEE_FLOAT;
    if (mix->wFormatTag == WAVE_FORMAT_EXTENSIBLE) {
        floats = reinterpret_cast<const WAVEFORMATEXTENSIBLE*>(mix)->SubFormat == KSDATAFORMAT_SUBTYPE_IEEE_FLOAT;
    }
    const bool shorts = !floats && mix->wBitsPerSample == 16;
    const HRESULT made =
        floats || shorts ? client_->Initialize(AUDCLNT_SHAREMODE_SHARED,
                                               AUDCLNT_STREAMFLAGS_EVENTCALLBACK | AUDCLNT_STREAMFLAGS_NOPERSIST,
                                               buffer_hns, 0, mix, nullptr)
                         : E_FAIL;
    CoTaskMemFree(mix);
    if (FAILED(made) || ready_event_.handle == nullptr || FAILED(client_->SetEventHandle(ready_event_.handle)) ||
        FAILED(client_->GetBufferSize(&buffer_frames_)) || FAILED(client_->GetService(IID_PPV_ARGS(&render_))) ||
        FAILED(client_->GetService(IID_PPV_ARGS(&clock_))) || FAILED(clock_->GetFrequency(&frequency_)) ||
        frequency_ == 0) {
        fail(QStringLiteral("the sound device can't play"));
        return false;
    }
    const AVSampleFormat sample_format = floats ? AV_SAMPLE_FMT_FLT : AV_SAMPLE_FMT_S16;
    frame_bytes_ = static_cast<std::size_t>(channels_) * (floats ? 4 : 2);
#else
    const OutputDevice device = default_output();
    output_ = soundtrack_output_labels(device.labels);
    latency_ms_ = device.latency_ms;
    rate_ = reader_.codec->sample_rate > 0 ? reader_.codec->sample_rate : 48000;
    const AVSampleFormat sample_format = AV_SAMPLE_FMT_FLT;
    // Create AudioQueue with the device's speaker layout (set before allocating
    // buffers so the queue clock starts), falling back to stereo if unsupported.
    const auto make_queue = [this]() {
        channels_ = output_.empty() ? 2 : static_cast<int>(output_.size());
        frame_bytes_ = static_cast<std::size_t>(channels_) * 4;
        AudioStreamBasicDescription format{};
        format.mSampleRate = rate_;
        format.mFormatID = kAudioFormatLinearPCM;
        format.mFormatFlags = kLinearPCMFormatFlagIsFloat | kLinearPCMFormatFlagIsPacked;
        format.mBytesPerPacket = static_cast<UInt32>(frame_bytes_);
        format.mFramesPerPacket = 1;
        format.mBytesPerFrame = static_cast<UInt32>(frame_bytes_);
        format.mChannelsPerFrame = static_cast<UInt32>(channels_);
        format.mBitsPerChannel = 32;
        // Callbacks run on this thread's CFRunLoop in play().
        if (AudioQueueNewOutput(&format, &Player::played, this, CFRunLoopGetCurrent(), kCFRunLoopCommonModes, 0,
                                &sound_queue_) != noErr) {
            sound_queue_ = nullptr;
            output_.clear();  // Retry in stereo.
            return false;
        }
        if (output_.empty()) {
            return true;
        }
        std::vector<char> bytes(offsetof(AudioChannelLayout, mChannelDescriptions) +
                                output_.size() * sizeof(AudioChannelDescription));
        auto* layout = reinterpret_cast<AudioChannelLayout*>(bytes.data());
        layout->mChannelLayoutTag = kAudioChannelLayoutTag_UseChannelDescriptions;
        layout->mNumberChannelDescriptions = static_cast<UInt32>(output_.size());
        for (std::size_t i = 0; i < output_.size(); ++i) {
            layout->mChannelDescriptions[i].mChannelLabel = output_[i];
        }
        if (AudioQueueSetProperty(sound_queue_, kAudioQueueProperty_ChannelLayout, layout,
                                  static_cast<UInt32>(bytes.size())) == noErr) {
            return true;
        }
        AudioQueueDispose(sound_queue_, true);
        sound_queue_ = nullptr;
        output_.clear();  // Fall back to stereo rather than misrouting channels.
        return false;
    };
    // First attempt uses device layout; second retries in stereo if cleared.
    if (!make_queue() && !make_queue()) {
        fail(QStringLiteral("no sound device"));
        return false;
    }
    app_log::write(app_log::Level::info, "vml.native_playback",
                   "Soundtrack: " + std::to_string(channels_) + " channels to the default output, heard " +
                       std::to_string(std::lround(latency_ms_)) + " ms after the queue plays them");
    buffer_frames_ = static_cast<std::size_t>(std::llround(queue_buffer_ms * rate_ / 1000));
    for (AudioQueueBufferRef& buffer : buffers_) {
        if (AudioQueueAllocateBuffer(sound_queue_, static_cast<UInt32>(buffer_frames_ * frame_bytes_), &buffer) != noErr) {
            fail(QStringLiteral("the sound device can't play"));
            return false;
        }
    }
#endif
    queue_.reset(frame_bytes_);
    AVChannelLayout out_layout{};
#ifdef _WIN32
    av_channel_layout_default(&out_layout, channels_);
#else
    // Match the AudioQueue's custom speaker order (or stereo).
    soundtrack_output_layout(output_, &out_layout);
#endif
    AVChannelLayout in_layout{};
    if (reader_.codec->ch_layout.order == AV_CHANNEL_ORDER_UNSPEC) {
        av_channel_layout_default(&in_layout, reader_.codec->ch_layout.nb_channels);
    } else {
        av_channel_layout_copy(&in_layout, &reader_.codec->ch_layout);
    }
    const int result = swr_alloc_set_opts2(&reader_.resampler, &out_layout, sample_format, rate_, &in_layout,
                                           reader_.codec->sample_fmt, reader_.codec->sample_rate, 0, nullptr);
    av_channel_layout_uninit(&in_layout);
    av_channel_layout_uninit(&out_layout);
    if (result < 0 || swr_init(reader_.resampler) < 0) {
        fail(QStringLiteral("the sound device can't play"));
        return false;
    }
    app_log::write(app_log::Level::info, "vml.playback",
                   "Video Compare's sound (native): the sound device opened, " + std::to_string(channels_) +
                       " channels, " + std::to_string(rate_) + " Hz");
    return true;
}

#ifndef _WIN32
FfmpegSoundtrack::Player::~Player() {
    if (listener_ != nullptr) {
        // Remove listener and drain its serial queue before freeing `listener_`.
        const AudioObjectPropertyAddress where{kAudioHardwarePropertyDefaultOutputDevice,
                                               kAudioObjectPropertyScopeGlobal, kAudioObjectPropertyElementMain};
        AudioObjectRemovePropertyListenerBlock(kAudioObjectSystemObject, &where, listener_queue_, listener_);
        dispatch_sync(listener_queue_, ^{
                      });
        Block_release(listener_);
        dispatch_release(listener_queue_);
    }
    if (sound_queue_ != nullptr) {
        AudioQueueDispose(sound_queue_, true);  // Also frees allocated buffers.
    }
}

void FfmpegSoundtrack::Player::watch_device() {
    // Listen for default output device changes to update latency or channel layout.
    listener_queue_ = dispatch_queue_create("vml.soundtrack.device", DISPATCH_QUEUE_SERIAL);
    std::shared_ptr<std::atomic<bool>> changed = device_changed_;
    listener_ = Block_copy(^(UInt32, const AudioObjectPropertyAddress*) {
      changed->store(true);
    });
    const AudioObjectPropertyAddress where{kAudioHardwarePropertyDefaultOutputDevice, kAudioObjectPropertyScopeGlobal,
                                           kAudioObjectPropertyElementMain};
    if (AudioObjectAddPropertyListenerBlock(kAudioObjectSystemObject, &where, listener_queue_, listener_) != noErr) {
        Block_release(listener_);
        dispatch_release(listener_queue_);
        listener_ = nullptr;
        listener_queue_ = nullptr;
    }
}

bool FfmpegSoundtrack::Player::follow_device() {
    // Update latency in place if channel layout is unchanged; otherwise rebuild queue/resampler.
    const OutputDevice device = default_output();
    if (soundtrack_output_labels(device.labels) == output_) {
        latency_ms_ = device.latency_ms;
        return true;
    }
    std::optional<double> position;
    {
        // Skip re-seeking if a new seek is already pending.
        const std::lock_guard lock(soundtrack_.mutex_);
        if (!soundtrack_.wanted_ms_) {
            position = soundtrack_.clock_ms_.value_or(target_ms_);
        }
    }
    AudioQueueDispose(sound_queue_, true);
    sound_queue_ = nullptr;
    buffers_ = {};
    queued_.fill(false);
    started_ = false;
    swr_free(&reader_.resampler);
    if (!open_device()) {
        return false;
    }
    if (position) {
        make_seek(*position);
    }
    return true;
}

void FfmpegSoundtrack::Player::played(void* self, AudioQueueRef queue, AudioQueueBufferRef buffer) {
    auto* player = static_cast<Player*>(self);
    if (queue != player->sound_queue_) {
        return;  // Stale callback from a disposed queue.
    }
    for (std::size_t index = 0; index < player->buffers_.size(); ++index) {
        if (player->buffers_[index] == buffer) {
            player->queued_[index] = false;
        }
    }
}
#endif

void FfmpegSoundtrack::Player::play() {
    while (!soundtrack_.stopping()) {
#ifndef _WIN32
        if (device_changed_->exchange(false) && !follow_device()) {
            return;
        }
#endif
        std::optional<double> seek;
        bool want_playing = false;
        bool enabled = true;
        {
            const std::lock_guard lock(soundtrack_.mutex_);
            seek = std::exchange(soundtrack_.wanted_ms_, std::nullopt);
            want_playing = soundtrack_.want_playing_ && !soundtrack_.failed_;
            enabled = soundtrack_.enabled_;
        }
        if (seek) {
            make_seek(*seek);
        }
        if (!fill_queue()) {
            return;
        }
        if (!ready_ && (reader_.ended || queued_sound_ms() >= ready_ms)) {
            ready_ = true;
            const std::lock_guard lock(soundtrack_.mutex_);
            if (!soundtrack_.wanted_ms_) {
                soundtrack_.ready_ = true;
                soundtrack_.clock_ms_ = base_ms_;
            }
        }
        if (want_playing && ready_ && !started_) {
#ifdef _WIN32
            const bool started_ok = SUCCEEDED(client_->Start());
#else
            // Prime buffers before starting AudioQueue so playback begins immediately.
            const bool started_ok = feed_device(enabled) && AudioQueueStart(sound_queue_, nullptr) == noErr;
#endif
            if (!started_ok) {
                fail(QStringLiteral("the sound device can't play"));
                return;
            }
            started_ = true;
        } else if (!want_playing && started_) {
#ifdef _WIN32
            client_->Stop();
#else
            AudioQueuePause(sound_queue_);  // Preserves queue clock, matching WASAPI Stop().
#endif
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
#ifdef _WIN32
        WaitForSingleObject(ready_event_.handle, 20);
#else
        // Pump AudioQueue buffer-completion callbacks.
        CFRunLoopRunInMode(kCFRunLoopDefaultMode, 0.02, true);
#endif
        if (!feed_device(enabled)) {
            return;
        }
        read_clock();
    }
    if (started_) {
#ifdef _WIN32
        client_->Stop();
#else
        AudioQueueStop(sound_queue_, true);
#endif
    }
}

// Reset device/queue/decoder and seek to `position_ms` on the file timeline.
void FfmpegSoundtrack::Player::make_seek(double position_ms) {
#ifdef _WIN32
    if (started_) {
        client_->Stop();
        started_ = false;
    }
    client_->Reset();
#else
    // Stop resets AudioQueue buffers and clock to 0, matching WASAPI Reset().
    AudioQueueStop(sound_queue_, true);
    started_ = false;
    queued_.fill(false);
    given_frames_ = 0;
    starved_frames_ = 0;
#endif
    queue_.clear();
    reader_.draining = false;
    reader_.ended = false;
    avcodec_flush_buffers(reader_.codec);
    swr_close(reader_.resampler);
    swr_init(reader_.resampler);
    target_ms_ = position_ms;
    base_ms_ = position_ms;
    next_ms_.reset();
    ready_ = false;
    // Seek via the video stream when present: mkvmerge writes cues for video only,
    // so audio-only seeks linearly scan the file and time out preroll (#204).
    // Temporarily un-discard video during the seek, then trim pre-target audio.
    const double seconds = (position_ms + reader_.file_start_ms) / 1000;
    if (reader_.video >= 0) {
        AVStream* video = reader_.format->streams[reader_.video];
        video->discard = AVDISCARD_DEFAULT;
        const auto stamp = static_cast<std::int64_t>(seconds * AV_TIME_BASE);
        const int sought = avformat_seek_file(reader_.format, -1, INT64_MIN, stamp, stamp, 0);
        video->discard = AVDISCARD_ALL;
        if (sought >= 0) {
            return;
        }
    }
    av_seek_frame(reader_.format, reader_.stream, static_cast<std::int64_t>(seconds / av_q2d(reader_.time_base)),
                  AVSEEK_FLAG_BACKWARD);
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

// Read and decode one packet into `queue_`; returns false on fatal read/decode error.
bool FfmpegSoundtrack::Player::decode_some() {
    if (!reader_.draining) {
        const int result = av_read_frame(reader_.format, reader_.packet);
        if (result == AVERROR_EOF) {
            reader_.draining = true;
            avcodec_send_packet(reader_.codec, nullptr);
        } else if (result < 0) {
            if (!soundtrack_.stopping()) {
                fail(QStringLiteral("the reference's audio could not be read: %1").arg(error_text(result)));
            }
            return false;
        } else {
            if (reader_.packet->stream_index == reader_.stream) {
                avcodec_send_packet(reader_.codec, reader_.packet);
            }
            av_packet_unref(reader_.packet);
        }
    }
    while (true) {
        const int result = avcodec_receive_frame(reader_.codec, reader_.frame);
        if (result == AVERROR(EAGAIN)) {
            return true;
        }
        if (result == AVERROR_EOF) {
            reader_.ended = true;
            return true;
        }
        if (result == AVERROR_INVALIDDATA) {
            // Skip corrupt audio frames rather than aborting (logged once).
            if (!damaged_said_) {
                damaged_said_ = true;
                app_log::write(app_log::Level::info, "vml.playback",
                               "Video Compare's sound (native): a damaged frame of the reference's audio passed over");
            }
            continue;
        }
        if (result < 0) {
            // Report fatal decode error rather than treating it as EOF (#204).
            if (!soundtrack_.stopping()) {
                fail(QStringLiteral("the reference's audio could not be read: %1").arg(error_text(result)));
            }
            return false;
        }
        take_sound();
    }
}

// Resample `reader_.frame` into `queue_`, padding leading silence if audio starts
// after `target_ms_` and trimming samples before `target_ms_`.
void FfmpegSoundtrack::Player::take_sound() {
    std::int64_t stamp = reader_.frame->best_effort_timestamp;
    if (stamp == AV_NOPTS_VALUE) {
        stamp = reader_.frame->pts;
    }
    if (!next_ms_ && stamp != AV_NOPTS_VALUE) {
        next_ms_ = av_q2d(reader_.time_base) * static_cast<double>(stamp) * 1000 - reader_.file_start_ms;
        queue_.add_silence(frames_in(*next_ms_ - target_ms_));  // No-op if audio precedes target.
    }
    if (!next_ms_) {
        next_ms_ = target_ms_;
    }
    const int most = swr_get_out_samples(reader_.resampler, reader_.frame->nb_samples);
    converted_.resize(static_cast<std::size_t>(std::max(most, 0)) * frame_bytes_);
    std::uint8_t* out = converted_.data();
    const int made_frames =
        swr_convert(reader_.resampler, &out, most, reader_.frame->extended_data, reader_.frame->nb_samples);
    av_frame_unref(reader_.frame);
    if (made_frames <= 0) {
        return;
    }
    // Drop resampled frames preceding `target_ms_`.
    const auto made = static_cast<std::size_t>(made_frames);
    const std::size_t skip = std::min(made, frames_in(target_ms_ - *next_ms_));
    queue_.add(converted_.data() + skip * frame_bytes_, made - skip);
    *next_ms_ += made_frames * 1000.0 / rate_;
}

// Write buffered audio to the output device (writing silence after EOF or when
// muted so the master clock keeps advancing). Returns false on device error.
bool FfmpegSoundtrack::Player::feed_device(bool enabled) {
#ifndef _WIN32
    for (std::size_t index = 0; index < buffers_.size(); ++index) {
        if (queued_[index]) {
            continue;
        }
        const std::size_t given = reader_.ended ? buffer_frames_ : std::min(buffer_frames_, queue_.frames());
        if (given == 0) {
            return true;
        }
        AudioQueueBufferRef buffer = buffers_[index];
        const std::size_t from_queue = queue_.copy(static_cast<std::uint8_t*>(buffer->mAudioData), given, enabled);
        buffer->mAudioDataByteSize = static_cast<UInt32>(given * frame_bytes_);
        // Account for any silent underrun gap where AudioQueue's clock ran ahead.
        AudioTimeStamp now{};
        if (started_ && AudioQueueGetCurrentTime(sound_queue_, nullptr, &now, nullptr) == noErr &&
            (now.mFlags & kAudioTimeStampSampleTimeValid) != 0 && now.mSampleTime > given_frames_ + starved_frames_) {
            starved_frames_ = now.mSampleTime - given_frames_;
        }
        if (AudioQueueEnqueueBuffer(sound_queue_, buffer, 0, nullptr) != noErr) {
            fail(QStringLiteral("the sound device can't play"));
            return false;
        }
        given_frames_ += static_cast<double>(given);
        queued_[index] = true;
        queue_.drop(from_queue);
    }
    return true;
#else
    UINT32 padding = 0;
    if (FAILED(client_->GetCurrentPadding(&padding))) {
        fail(QStringLiteral("the sound device can't play"));
        return false;
    }
    const UINT32 room = buffer_frames_ - padding;
    const auto given = static_cast<UINT32>(std::min<std::size_t>(room, reader_.ended ? room : queue_.frames()));
    if (given == 0) {
        return true;
    }
    BYTE* data = nullptr;
    if (FAILED(render_->GetBuffer(given, &data))) {
        fail(QStringLiteral("the sound device can't play"));
        return false;
    }
    const std::size_t from_queue = queue_.copy(data, given, enabled);
    render_->ReleaseBuffer(given, 0);
    queue_.drop(from_queue);
    return true;
#endif
}

// Publish the output device's current playback position (ms on file timeline).
void FfmpegSoundtrack::Player::read_clock() {
#ifndef _WIN32
    AudioTimeStamp played{};
    if (AudioQueueGetCurrentTime(sound_queue_, nullptr, &played, nullptr) == noErr &&
        (played.mFlags & kAudioTimeStampSampleTimeValid) != 0 && played.mSampleTime >= 0) {
        // Subtract underrun silence and clamp to actually enqueued frames.
        const double frames = std::clamp(played.mSampleTime - starved_frames_, 0.0, given_frames_);
        // Subtract hardware output latency so the clock reflects heard audio.
        const double heard_ms = std::max(0.0, frames * 1000 / rate_ - latency_ms_);
        const std::lock_guard lock(soundtrack_.mutex_);
        if (!soundtrack_.wanted_ms_) {
            soundtrack_.clock_ms_ = base_ms_ + heard_ms;
        }
    }
#else
    UINT64 position = 0;
    UINT64 counter = 0;
    if (SUCCEEDED(clock_->GetPosition(&position, &counter))) {
        const std::lock_guard lock(soundtrack_.mutex_);
        if (!soundtrack_.wanted_ms_) {
            soundtrack_.clock_ms_ = base_ms_ + static_cast<double>(position) * 1000 / static_cast<double>(frequency_);
        }
    }
#endif
}

}  // namespace vml::app
