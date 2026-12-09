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
#include <cstring>
#include <memory>
#include <utility>
#include <vector>

#include "ffmpeg_api.h"
#include "native_probe.h"
#include "vml/app_log.h"
#include "vml/platform/system.h"
#include "window_helpers.h"

#ifdef _WIN32
using Microsoft::WRL::ComPtr;
#endif

namespace vml::app {

namespace {

// Why the soundtrack can't play: without it, a Video Compare that plays
// silently left nothing in the log to say why (issue #204). Said once for a
// reference and reason in a row: each restart of playback (another test
// video, say) makes another player, which fails alike. Advanced info and the status line say it too
// (NativePool::description, FrameComparePanel).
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

// How much decoded sound is kept ahead of the device, and how much a seek
// waits for before the soundtrack counts as ready to play.
constexpr double queued_ms = 300;
constexpr double ready_ms = 100;
#ifdef _WIN32
// The device's buffer: 100 ms (in 100 ns units).
constexpr REFERENCE_TIME buffer_hns = 1'000'000;
#else
// The sound queue's buffers on macOS: four of 25 ms, 100 ms in all, as
// Windows' device buffer.
constexpr int queue_buffers = 4;
constexpr double queue_buffer_ms = 25;
#endif

QString error_text(int code) {
    std::array<char, AV_ERROR_MAX_STRING_SIZE> text{};
    av_strerror(code, text.data(), text.size());
    return QString::fromUtf8(text.data());
}

// What reads and decodes the soundtrack.
struct Reader {
    AVFormatContext* format = nullptr;
    AVCodecContext* codec = nullptr;
    AVPacket* packet = nullptr;
    AVFrame* frame = nullptr;
    SwrContext* resampler = nullptr;
    int stream = -1;
    // The video stream a seek goes by (its index, mkvmerge's cues, is the
    // video's alone); -1 for a file without one.
    int video = -1;
    AVRational time_base{};
    // The file's start on its timeline (ms): positions count from it.
    double file_start_ms = 0;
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
// Closes an event handle.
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
// CoreAudio's speakers and FFmpeg's names for them, paired as FFmpeg's own
// AudioToolbox code pairs them (its side channels are CoreAudio's surround).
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

// Whether a channel's label names no speaker: the Mac's own devices label
// theirs so.
bool unlabelled(AudioChannelLabel label) {
    return label == kAudioChannelLabel_Unknown || label == kAudioChannelLabel_Unused ||
           label == kAudioChannelLabel_UseCoordinates || label == kAudioChannelLabel_Discrete ||
           (label >> 16) == 1;  // kAudioChannelLabel_Discrete_N
}

// The default output device as the soundtrack plays to it: its channels'
// labels, in its order, and its latency.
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

// A property of `object` that is one UInt32; 0 where it has none.
UInt32 number_of(AudioObjectID object, AudioObjectPropertySelector selector, AudioObjectPropertyScope scope) {
    const AudioObjectPropertyAddress where{selector, scope, kAudioObjectPropertyElementMain};
    UInt32 value = 0;
    UInt32 size = sizeof value;
    return AudioObjectGetPropertyData(object, &where, 0, nullptr, &size, &value) == noErr ? value : 0;
}

// A channel layout's labels (`bytes` long): from its descriptions, or from
// its tag or bitmap, as CoreAudio spells those out; never more descriptions
// than the bytes hold, whatever the layout counts.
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
    // The latencies (the queue's clock is where the device is, before them):
    // the device's and its first output stream's, at its own rate.
    const AudioObjectPropertyAddress streams_at{kAudioDevicePropertyStreams, kAudioObjectPropertyScopeOutput,
                                                kAudioObjectPropertyElementMain};
    AudioStreamID stream = kAudioObjectUnknown;
    UInt32 stream_size = sizeof stream;  // the first one is all it takes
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
            continue;  // a channel the queue cannot be told where it goes
        }
        if (ffmpeg_channel_of(label) < 0) {
            return {};  // a speaker FFmpeg has no name for: stereo, rather than sound in the wrong place
        }
        if (std::find(speakers_found.begin(), speakers_found.end(), label) != speakers_found.end()) {
            return {};  // a speaker named twice (L R L R): the resampler would leave the second silent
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
    wanted_ms_ = std::max(0, start_ms);  // counted from the file's start until the offset is known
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

std::optional<QString> FfmpegSoundtrack::failed() const {
    const std::lock_guard lock(mutex_);
    return failed_;
}

void FfmpegSoundtrack::set_failed(const QString& why) {
    {
        const std::lock_guard lock(mutex_);
        if (!failed_) {
            log_failure(path_, why);
        }
        failed_ = why;
        want_playing_ = false;
        clock_ms_.reset();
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

// The soundtrack played, on its thread: the file read and decoded, the sound
// device fed, seeks made, and the device's clock read.
class FfmpegSoundtrack::Player {
public:
    explicit Player(FfmpegSoundtrack& soundtrack) : soundtrack_(soundtrack) {}
    Player(const Player&) = delete;
    Player& operator=(const Player&) = delete;

    // Opens the soundtrack and the sound device; false when either cannot
    // be (fail() then says why).
    bool open() {
        if (!open_file()) {
            return false;
        }
#ifndef _WIN32
        // Before the device is read: a change while it opens is followed
        // (the play loop's first pass), not missed.
        watch_device();
#endif
        return open_device();
    }
    // Plays until stopped, or until the device or the file fails.
    void play();

private:
    bool open_file();
    bool open_device();
    void fail(const QString& why);
    std::size_t queued_frames() const { return (queue_.size() - queue_start_) / frame_bytes_; }
    double queued_sound_ms() const { return static_cast<double>(queued_frames()) * 1000.0 / rate_; }
    void make_seek(double position_ms);
    bool fill_queue();
    bool decode_some();
    void take_sound();
    bool feed_device(bool enabled);
    std::size_t copy_queued(std::uint8_t* data, std::size_t given, bool enabled) const;
    void drop_queued(std::size_t frames);
    void read_clock();

    FfmpegSoundtrack& soundtrack_;
    Reader reader_;
    bool damaged_said_ = false;  // a damaged frame passed over was logged

#ifdef _WIN32
    // The sound device: Windows' default, shared, in its own format.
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
    // A buffer the queue has played, free to fill again (on this thread: its
    // run loop calls back).
    static void played(void* self, AudioQueueRef queue, AudioQueueBufferRef buffer);
    // The sound queue: CoreAudio's, to the Mac's default output, which it
    // follows, stereo float at the soundtrack's own rate (the queue resamples
    // for the device).
    AudioQueueRef sound_queue_ = nullptr;
    std::array<AudioQueueBufferRef, queue_buffers> buffers_{};
    std::array<bool, queue_buffers> queued_{};
    // The frames given to the queue since its clock last started from 0, and
    // how far its clock ran on past them while it had none to play (a slow
    // read): its timeline goes on in silence, and what is given after plays
    // that much later, so the clock leaves the gap out (read_clock).
    double given_frames_ = 0;
    double starved_frames_ = 0;
    // The speakers of the channels played, in their order (none: stereo), as
    // soundtrack_output_labels gives them for the device; and how far behind
    // the queue's clock its sound is heard.
    std::vector<unsigned> output_;
    double latency_ms_ = 0;
    // Another default output device chosen (the listener, on its own queue):
    // its latency taken, and the queue made again for other channels
    // (follow_device). Shared with the listener's block, so a call its
    // removal did not wait for cannot outlive it.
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

    // The sound decoded, in the device's format, not yet given to it.
    std::vector<std::uint8_t> queue_;
    std::size_t queue_start_ = 0;  // bytes already given
    // Where the first sample after the last seek is on the file's timeline
    // (ms); where the next sample decoded is; and the samples before the
    // seek's target, which are left out.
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
        // Freed before COM goes.
        Player player(*this);
        if (player.open()) {
            player.play();
        }
    }
#ifdef _WIN32
    if (SUCCEEDED(com)) {
        CoUninitialize();
    }
#endif
}

// It cannot play: its clock goes too, so that the frames follow the wall
// clock rather than a clock that stopped.
void FfmpegSoundtrack::Player::fail(const QString& why) {
    const std::lock_guard lock(soundtrack_.mutex_);
    if (!soundtrack_.failed_) {
        log_failure(soundtrack_.path_, why);
    }
    soundtrack_.failed_ = why;
    soundtrack_.ready_ = false;
    soundtrack_.clock_ms_.reset();
}

bool FfmpegSoundtrack::Player::open_file() {
    reader_.format = avformat_alloc_context();
    if (reader_.format == nullptr || !restrict_probe_decoders(*reader_.format)) {
        fail(QStringLiteral("Out of memory"));
        return false;
    }
    reader_.format->interrupt_callback = AVIOInterruptCB{&FfmpegSoundtrack::interrupted, &soundtrack_};
    const std::string name = platform::path_text(soundtrack_.path_);
    int result = avformat_open_input(&reader_.format, name.c_str(), nullptr, nullptr);
    if (result >= 0) {
        result = avformat_find_stream_info(reader_.format, nullptr);
    }
    if (result < 0) {
        if (!soundtrack_.stopping()) {
            fail(QStringLiteral("the reference's audio could not be read: %1").arg(error_text(result)));
        }
        return false;
    }
    const AVCodec* decoder = nullptr;
    reader_.stream = av_find_best_stream(reader_.format, AVMEDIA_TYPE_AUDIO, -1, -1, &decoder, 0);
    if (reader_.stream < 0 || decoder == nullptr) {
        fail(qt_text(no_audio_track_reason));
        return false;
    }
    reader_.video = av_find_best_stream(reader_.format, AVMEDIA_TYPE_VIDEO, -1, -1, nullptr, 0);
    for (unsigned index = 0; index < reader_.format->nb_streams; ++index) {
        if (static_cast<int>(index) != reader_.stream) {
            reader_.format->streams[index]->discard = AVDISCARD_ALL;
        }
    }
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
    result = avcodec_open2(reader_.codec, decoder, nullptr);
    if (result < 0) {
        fail(QStringLiteral("the reference's audio could not be read: %1").arg(error_text(result)));
        return false;
    }
    // Which of the reference's tracks plays, and what it is (issue #204: a
    // 7.1 TrueHD default track among eleven was suspected).
    app_log::write(app_log::Level::info, "vml.playback",
                   "Video Compare's sound (native): the reference's track " + std::to_string(reader_.stream) + ", " +
                       decoder->name + ", " + std::to_string(reader_.codec->ch_layout.nb_channels) + " channels, " +
                       std::to_string(reader_.codec->sample_rate) + " Hz");
    return true;
}

// The sound device, and the resampler that turns the soundtrack into its
// format.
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
    // The queue, in the device's channels where it names their speakers, told
    // which speaker each is (before its buffers: told later, its clock never
    // starts); in stereo where it does not, or will not be told.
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
        // Called back on this thread, in play()'s run loop.
        if (AudioQueueNewOutput(&format, &Player::played, this, CFRunLoopGetCurrent(), kCFRunLoopCommonModes, 0,
                                &sound_queue_) != noErr) {
            sound_queue_ = nullptr;
            output_.clear();  // tried again in stereo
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
        output_.clear();  // stereo, rather than channels in unknown places
        return false;
    };
    // A queue that could not be made in the device's channels, or would not
    // be told its speakers, is made again in stereo.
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
    AVChannelLayout out_layout{};
#ifdef _WIN32
    av_channel_layout_default(&out_layout, channels_);
#else
    // The device's speakers, in its order (as the queue was told), or stereo.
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
        // The same block and queue it was added with; then a block running
        // now finishes before the player goes.
        const AudioObjectPropertyAddress where{kAudioHardwarePropertyDefaultOutputDevice,
                                               kAudioObjectPropertyScopeGlobal, kAudioObjectPropertyElementMain};
        AudioObjectRemovePropertyListenerBlock(kAudioObjectSystemObject, &where, listener_queue_, listener_);
        dispatch_sync(listener_queue_, ^{
                      });
        Block_release(listener_);
        dispatch_release(listener_queue_);
    }
    if (sound_queue_ != nullptr) {
        AudioQueueDispose(sound_queue_, true);  // its buffers with it
    }
}

void FfmpegSoundtrack::Player::watch_device() {
    // Another default output (headphones, AirPods, a display): the queue
    // follows it by itself; its latency, or its channels, are the player's
    // to follow (follow_device).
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
    // Played in the same channels: only the new device's latency. In others:
    // the queue made again, and the sound taken up again where it was.
    const OutputDevice device = default_output();
    if (soundtrack_output_labels(device.labels) == output_) {
        latency_ms_ = device.latency_ms;
        return true;
    }
    std::optional<double> position;
    {
        // A seek asked for is made next anyway.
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
        return;  // one made before another device's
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
            // The queue's buffers filled first, so that it starts with sound.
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
            AudioQueuePause(sound_queue_);  // its clock kept, as WASAPI's Stop keeps it
#endif
            started_ = false;
        }
        if (!started_) {
            std::unique_lock lock(soundtrack_.mutex_);
            soundtrack_.changed_.wait_for(lock, std::chrono::milliseconds(10));
            continue;
        }
#ifdef _WIN32
        WaitForSingleObject(ready_event_.handle, 20);
#else
        // The queue's calls back for buffers played, made here.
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

// Seeks to `position_ms` on the file's timeline: the device and the queue
// emptied, the decoder started again from the key frame before it.
void FfmpegSoundtrack::Player::make_seek(double position_ms) {
#ifdef _WIN32
    if (started_) {
        client_->Stop();
        started_ = false;
    }
    client_->Reset();
#else
    // Stopped, the queue lets go of its buffers and starts its clock again
    // from 0, as WASAPI's Reset.
    AudioQueueStop(sound_queue_, true);
    started_ = false;
    queued_.fill(false);
    given_frames_ = 0;
    starved_frames_ = 0;
#endif
    queue_.clear();
    queue_start_ = 0;
    reader_.draining = false;
    reader_.ended = false;
    avcodec_flush_buffers(reader_.codec);
    swr_close(reader_.resampler);
    swr_init(reader_.resampler);
    target_ms_ = position_ms;
    base_ms_ = position_ms;
    next_ms_.reset();
    ready_ = false;
    // By the video's index, where there is a video: mkvmerge writes cues for
    // the video track only, so a seek by the audio stream reads its way
    // through the file to the time (minutes into a long film on a share:
    // the preroll timed out, issue #204), and one by the video stream finds
    // it at once, but only while that stream is read. It lands on the video's
    // key frame before the time; the sound before target_ms_ is dropped.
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

// Decodes until queued_ms of sound is queued, the soundtrack ends or another
// seek is asked for. False when playing is to end (stopped, or the file
// could not be read).
bool FfmpegSoundtrack::Player::fill_queue() {
    while (!reader_.ended && queued_sound_ms() < queued_ms) {
        if (!decode_some() || soundtrack_.stopping()) {
            return false;
        }
        const std::lock_guard lock(soundtrack_.mutex_);
        if (soundtrack_.wanted_ms_) {
            break;  // another seek: made first
        }
    }
    return true;
}

// Decodes some sound into the queue; at the soundtrack's end, marks it.
// False when the file could not be read (fail() then says why).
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
            // One damaged frame: passed over, the next decoded (said once).
            if (!damaged_said_) {
                damaged_said_ = true;
                app_log::write(app_log::Level::info, "vml.playback",
                               "Video Compare's sound (native): a damaged frame of the reference's audio passed over");
            }
            continue;
        }
        if (result < 0) {
            // Said, not taken for the end: the sound stopped there with no
            // reason in the log or the status line (issue #204).
            if (!soundtrack_.stopping()) {
                fail(QStringLiteral("the reference's audio could not be read: %1").arg(error_text(result)));
            }
            return false;
        }
        take_sound();
    }
}

// Queues the sound decoded into reader_.frame, converted to the device's
// format, from the seek's target on: silence first where the sound starts
// after it.
void FfmpegSoundtrack::Player::take_sound() {
    std::int64_t stamp = reader_.frame->best_effort_timestamp;
    if (stamp == AV_NOPTS_VALUE) {
        stamp = reader_.frame->pts;
    }
    if (!next_ms_ && stamp != AV_NOPTS_VALUE) {
        next_ms_ = av_q2d(reader_.time_base) * static_cast<double>(stamp) * 1000 - reader_.file_start_ms;
        if (*next_ms_ > target_ms_) {
            const auto gap =
                static_cast<std::size_t>(std::llround((*next_ms_ - target_ms_) * rate_ / 1000)) * frame_bytes_;
            queue_.insert(queue_.end(), gap, 0);
        }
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
    // Left out up to the target.
    std::size_t skip = 0;
    if (*next_ms_ < target_ms_) {
        skip = std::min(static_cast<std::size_t>(made_frames),
                        static_cast<std::size_t>(std::llround((target_ms_ - *next_ms_) * rate_ / 1000)));
    }
    queue_.insert(queue_.end(), converted_.begin() + static_cast<std::ptrdiff_t>(skip * frame_bytes_),
                  converted_.begin() + static_cast<std::ptrdiff_t>(made_frames) * static_cast<std::ptrdiff_t>(frame_bytes_));
    *next_ms_ += made_frames * 1000.0 / rate_;
}

// Writes `given` frames for the device into `data`: the queue's first, as
// many as it has, then silence; silence alone while muted (not `enabled`).
// Returns how many came from the queue, which drop_queued takes once the
// device has them.
std::size_t FfmpegSoundtrack::Player::copy_queued(std::uint8_t* data, std::size_t given, bool enabled) const {
    const std::size_t from_queue = std::min(given, queued_frames());
    if (enabled) {
        std::memcpy(data, queue_.data() + queue_start_, from_queue * frame_bytes_);
        std::memset(data + from_queue * frame_bytes_, 0, (given - from_queue) * frame_bytes_);
    } else {
        std::memset(data, 0, given * frame_bytes_);
    }
    return from_queue;
}

// The queue's first `frames` given to the device. The vector lets go of
// what was played only once that is half of it, not at every buffer.
void FfmpegSoundtrack::Player::drop_queued(std::size_t frames) {
    queue_start_ += frames * frame_bytes_;
    if (queue_start_ > queue_.size() / 2) {
        queue_.erase(queue_.begin(), queue_.begin() + static_cast<std::ptrdiff_t>(queue_start_));
        queue_start_ = 0;
    }
}

// Gives the device as much sound as it has room for: as far as decoded,
// then, past the soundtrack's end, silence, so that its clock goes on timing
// the frames; silence too while muted (not `enabled`). False when the device
// went (fail() then says so).
bool FfmpegSoundtrack::Player::feed_device(bool enabled) {
#ifndef _WIN32
    for (std::size_t index = 0; index < buffers_.size(); ++index) {
        if (queued_[index]) {
            continue;
        }
        const std::size_t given = reader_.ended ? buffer_frames_ : std::min(buffer_frames_, queued_frames());
        if (given == 0) {
            return true;
        }
        AudioQueueBufferRef buffer = buffers_[index];
        const std::size_t from_queue = copy_queued(static_cast<std::uint8_t*>(buffer->mAudioData), given, enabled);
        buffer->mAudioDataByteSize = static_cast<UInt32>(given * frame_bytes_);
        // A queue that had nothing left to play has gone on in silence: this
        // buffer plays from where its clock is, not from where the last one
        // ended.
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
        drop_queued(from_queue);
    }
    return true;
#else
    UINT32 padding = 0;
    if (FAILED(client_->GetCurrentPadding(&padding))) {
        fail(QStringLiteral("the sound device can't play"));
        return false;
    }
    const UINT32 room = buffer_frames_ - padding;
    const auto given = static_cast<UINT32>(std::min<std::size_t>(room, reader_.ended ? room : queued_frames()));
    if (given == 0) {
        return true;
    }
    BYTE* data = nullptr;
    if (FAILED(render_->GetBuffer(given, &data))) {
        fail(QStringLiteral("the sound device can't play"));
        return false;
    }
    const std::size_t from_queue = copy_queued(data, given, enabled);
    render_->ReleaseBuffer(given, 0);
    drop_queued(from_queue);
    return true;
#endif
}

// The clock: where the device has played to, on the file's timeline (ms),
// unless a seek waits.
void FfmpegSoundtrack::Player::read_clock() {
#ifndef _WIN32
    // The samples the queue has played since it started (its timeline).
    AudioTimeStamp played{};
    if (AudioQueueGetCurrentTime(sound_queue_, nullptr, &played, nullptr) == noErr &&
        (played.mFlags & kAudioTimeStampSampleTimeValid) != 0 && played.mSampleTime >= 0) {
        // The sound played, less the silence the queue went on in while it
        // had none, and never past the sound given.
        const double frames = std::clamp(played.mSampleTime - starved_frames_, 0.0, given_frames_);
        // Heard the device's latency later; never before the start or seek.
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
