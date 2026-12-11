#include "native_presentation.h"

#include <d3d11.h>

#include <stdexcept>

#include "native_common.h"
#include "native_device.h"
#include "video_surround.h"
#include "vml/app_log.h"
#include "vml/model_select.h"
#include "vml/platform/driver_threads.h"
#include "vml/platform/library.h"

namespace vml::app {

namespace {

// The colour around a frame: black, as the views' (video_surround.h).
constexpr std::array<float, 4> background = video_surround_rgba;
// DXGI colour spaces: SDR (sRGB-coded BT.709) and HDR10 (PQ in BT.2020).
constexpr int sdr_space = 0;
constexpr int hdr10_space = 12;

// The presenter's functions (native/d3d11_tonemap.cpp).
struct PresenterApi {
    using Prepare = int (*)();
    using Create = void* (*)(ID3D11Device*, HWND, int);
    using Follow = void (*)(void*, HWND);
    using Wait = int (*)(void*, unsigned);
    using Frame = int (*)(void*, ID3D11Resource*, unsigned, const int*, const int*, const int*, const float*,
                          const float*, int, const float*);
    using Destroy = void (*)(void*);
    using Clear = int (*)(void*, const float*);
    Prepare prepare = nullptr;
    Create create = nullptr;
    Clear clear = nullptr;
    Follow follow = nullptr;
    Wait wait = nullptr;
    Frame frame = nullptr;
    Destroy destroy = nullptr;
    std::optional<QString> problem;
};

// Loads the presenter once per process.
const PresenterApi& presenter_api() {
    static const PresenterApi api = [] {
        PresenterApi loaded;
        static std::optional<platform::DynamicLibrary> library;
        try {
            library.emplace(resource_folder() / "native" / "d3d11_tonemap.dll");
        } catch (const std::exception&) {
            loaded.problem = QStringLiteral("the native video presenter is not built (d3d11_tonemap.dll)");
            return loaded;
        }
        const auto bind = [&](auto& function, const char* name) {
            function = reinterpret_cast<std::remove_reference_t<decltype(function)>>(library->find(name));
            return function != nullptr;
        };
        if (!(bind(loaded.create, "vmaf_present_create") && bind(loaded.follow, "vmaf_present_follow") &&
              bind(loaded.wait, "vmaf_present_wait") && bind(loaded.frame, "vmaf_present_frame") &&
              bind(loaded.destroy, "vmaf_present_destroy"))) {
            loaded.problem = QStringLiteral("the native video presenter is out of date (d3d11_tonemap.dll)");
        }
        bind(loaded.prepare, "vmaf_present_prepare");  // an older build compiles them for its first presenter
        bind(loaded.clear, "vmaf_present_clear");      // an older build's window shows nothing of its own at first
        return loaded;
    }();
    return api;
}

// Ends a presenter: its swapchain goes now, its window with the view's.
void destroy_presenter(NativeDevice& device, void* presenter) {
    const std::lock_guard lock(device.lock());
    presenter_api().destroy(presenter);
}

}  // namespace

std::optional<QString> NativePresentation::unavailable() { return presenter_api().problem; }

void NativePresentation::prepare() {
    const PresenterApi& api = presenter_api();
    if (!api.problem && api.prepare != nullptr) {
        api.prepare();
    }
}

NativePresentation::NativePresentation(std::shared_ptr<NativeDevice> device, HWND__* window, bool hdr_display)
    : device_(std::move(device)), window_(window) {
    const PresenterApi& api = presenter_api();
    if (api.problem) {
        throw std::runtime_error(api.problem->toStdString());
    }
    {
        const std::lock_guard lock(device_->lock());
        presenter_ = api.create(device_->device(), window_, hdr_display ? 1 : 0);
        // Its window covers the view from now on: until the first frame, the
        // views' background rather than what was drawn there last (the
        // Videos tab, while a pool's decoders start).
        if (presenter_ != nullptr && api.clear != nullptr) {
            api.clear(presenter_, background.data());
        }
    }
    if (presenter_ == nullptr) {
        throw std::runtime_error("Could not set up the native video presentation");
    }
    // Now that it has presented: the display's driver starts its threads with that where the display is another
    // GPU's than the device (a laptop with two). None started later, while it played.
    if (const int raised = platform::raise_driver_threads(); raised > 0) {
        app_log::write(app_log::Level::info, "vml.native_playback",
                       std::to_string(raised) + " threads of the graphics driver given normal priority");
    }
    try {
        thread_ = std::thread([this] { present_paced(); });
    } catch (...) {
        destroy_presenter(*device_, presenter_);  // no destructor runs
        throw;
    }
}

NativePresentation::~NativePresentation() {
    {
        const std::lock_guard lock(mutex_);
        stopping_ = true;
    }
    due_ready_.notify_all();
    if (thread_.joinable()) {
        thread_.join();
    }
    destroy_presenter(*device_, presenter_);
}

void NativePresentation::follow_window() { presenter_api().follow(presenter_, window_); }

void NativePresentation::present_paced() {
    // Draws the waiting frames in order, one each time the swapchain takes a
    // frame (once per refresh): frames can be chosen as little as 4 ms apart,
    // and two within one refresh would otherwise lose one. A frame that
    // cannot be drawn ends the thread, its error kept for error().
    const PresenterApi& api = presenter_api();
    while (true) {
        {
            std::unique_lock lock(mutex_);
            due_ready_.wait(lock, [this] { return stopping_ || !due_.empty(); });
            if (stopping_) {
                return;
            }
        }
        const int waited = api.wait(presenter_, 100);
        if (waited < 0) {
            const std::lock_guard lock(mutex_);
            error_ = QStringLiteral("Native presentation failed: the swapchain failed");
            return;
        }
        if (waited != 0) {
            continue;  // the swapchain took no frame yet (a hidden window, say): wait again
        }
        Due due;
        {
            const std::lock_guard lock(mutex_);
            if (stopping_ || due_.empty()) {
                return;
            }
            due = std::move(due_.front());
            due_.pop_front();
        }
        draw(due);
        const std::lock_guard lock(mutex_);
        if (error_) {
            return;
        }
    }
}

void NativePresentation::draw(const Due& due) {
    const NativeFrame& frame = *due.frame;
    const std::array<float, 12>& rows = rows_for(frame);
    int space = frame.hdr10 ? hdr10_space : sdr_space;
    if (due.shading) {
        // The swapchain is told whether the shader maps the frame to SDR or
        // keeps it HDR, as PQ in BT.2020.
        space = (*due.shading)[0] == 2.0f ? hdr10_space : sdr_space;
    }
    int result = 0;
    {
        const std::lock_guard lock(device_->lock());
        // The picture's size: its decoder's texture may be larger.
        const std::array<int, 2> picture{frame.width, frame.height};
        result = presenter_api().frame(presenter_, frame.texture, frame.subresource, picture.data(),
                                       due.placement.source.data(), due.placement.target.data(), rows.data(),
                                       due.shading ? due.shading->data() : nullptr, space, background.data());
    }
    if (result < 0) {
        const std::lock_guard lock(mutex_);
        error_ = QStringLiteral("Native presentation failed: 0x%1").arg(static_cast<unsigned>(result), 8, 16, QChar('0'));
    }
}

}  // namespace vml::app
