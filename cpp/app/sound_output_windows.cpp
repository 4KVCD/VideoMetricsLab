#include "sound_output.h"

#include <audioclient.h>
#include <mmdeviceapi.h>
#include <wrl/client.h>

#include <algorithm>

#include "ffmpeg_api.h"
#include "sound_queue.h"

using Microsoft::WRL::ComPtr;

namespace vml::app {
namespace {

// WASAPI shared-mode buffer duration: 100 ms (in 100 ns units).
constexpr REFERENCE_TIME buffer_hns = 1'000'000;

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

struct ComApartment {
    const HRESULT result = CoInitializeEx(nullptr, COINIT_MULTITHREADED);
    ~ComApartment() {
        if (SUCCEEDED(result)) {
            CoUninitialize();
        }
    }
};

class WasapiOutput final : public SoundOutput {
public:
    QString open(int, AVChannelLayout& layout) override;
    bool start(SoundQueue&, bool, bool) override { return SUCCEEDED(client_->Start()); }
    void pause() override { client_->Stop(); }
    void reset(bool started) override {
        if (started) {
            pause();
        }
        client_->Reset();
    }
    bool pump(SoundQueue& samples, bool enabled, bool ended) override;
    std::optional<double> elapsed_ms() const override;

private:
    // Release the clients before closing their event and leaving COM.
    ComApartment apartment_;
    EventHandle ready_event_;
    // Default shared-mode WASAPI render endpoint in its native mix format.
    ComPtr<IMMDeviceEnumerator> devices_;
    ComPtr<IMMDevice> device_;
    ComPtr<IAudioClient> client_;
    UINT32 buffer_frames_ = 0;
    ComPtr<IAudioRenderClient> render_;
    ComPtr<IAudioClock> clock_;
    UINT64 frequency_ = 0;
};

QString WasapiOutput::open(int, AVChannelLayout& layout) {
    WAVEFORMATEX* mix = nullptr;
    if (FAILED(CoCreateInstance(__uuidof(MMDeviceEnumerator), nullptr, CLSCTX_ALL, IID_PPV_ARGS(&devices_))) ||
        FAILED(devices_->GetDefaultAudioEndpoint(eRender, eConsole, &device_)) ||
        FAILED(device_->Activate(__uuidof(IAudioClient), CLSCTX_ALL, nullptr, &client_)) ||
        FAILED(client_->GetMixFormat(&mix))) {
        return QStringLiteral("no sound device");
    }
    const int channels = mix->nChannels;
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
        return QStringLiteral("the sound device can't play");
    }
    floats_ = floats;
    frame_bytes_ = static_cast<std::size_t>(channels) * (floats ? 4 : 2);
    av_channel_layout_default(&layout, channels);
    return {};
}

bool WasapiOutput::pump(SoundQueue& samples, bool enabled, bool ended) {
    WaitForSingleObject(ready_event_.handle, 20);
    UINT32 padding = 0;
    if (FAILED(client_->GetCurrentPadding(&padding))) {
        return false;
    }
    const UINT32 room = buffer_frames_ - padding;
    const auto given = static_cast<UINT32>(std::min<std::size_t>(room, ended ? room : samples.frames()));
    if (given == 0) {
        return true;
    }
    BYTE* data = nullptr;
    if (FAILED(render_->GetBuffer(given, &data))) {
        return false;
    }
    const std::size_t from_queue = samples.copy(data, given, enabled);
    if (FAILED(render_->ReleaseBuffer(given, 0))) {
        return false;
    }
    samples.drop(from_queue);
    return true;
}

std::optional<double> WasapiOutput::elapsed_ms() const {
    UINT64 position = 0;
    UINT64 counter = 0;
    if (SUCCEEDED(clock_->GetPosition(&position, &counter))) {
        return static_cast<double>(position) * 1000 / static_cast<double>(frequency_);
    }
    return std::nullopt;
}

}  // namespace

std::unique_ptr<SoundOutput> make_sound_output() { return std::make_unique<WasapiOutput>(); }

}  // namespace vml::app
