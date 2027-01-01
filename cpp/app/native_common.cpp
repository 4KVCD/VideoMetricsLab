#include "native_common.h"

#include <memory>
#include <mutex>
#include <optional>
#include <utility>

#include "native_device.h"
#include "native_presentation.h"

namespace vml::app {

const std::array<float, 12>& rows_for(const NativeFrame& frame) {
    return yuv_to_rgb(frame.matrix, frame.full_range, frame.ten_bit);
}

namespace {

struct SharedDevice {
    std::mutex mutex;
    std::shared_ptr<NativeDevice> device;
};

SharedDevice& shared_device() {
    static SharedDevice shared;
    return shared;
}

}  // namespace

std::shared_ptr<NativeDevice> NativeDevice::shared() {
    SharedDevice& shared = shared_device();
    const std::lock_guard lock(shared.mutex);
    if (!shared.device || shared.device->lost()) {
        shared.device = create();
    }
    return shared.device;
}

#ifndef __linux__
NativePresentation::NativePresentation(std::shared_ptr<NativeDevice> device, QWidget& host, bool hdr_display)
    : device_(std::move(device)) {
    attach(host, hdr_display);
    thread_ = std::thread([this] { present_paced(); });
}

void NativePresentation::present(NativeFramePtr frame, const Placement& placement,
                                 const std::optional<std::array<float, 16>>& shading) {
    follow_window();
    {
        const std::lock_guard lock(mutex_);
        const std::int64_t step_ns = frame->time_ns - handed_ns_.value_or(frame->time_ns);
        handed_ns_ = frame->time_ns;
        due_.push_back({std::move(frame), placement, shading, step_ns, std::chrono::steady_clock::now()});
        // Cap pending queue at presenter_waiting_frames, dropping the oldest frame.
        while (due_.size() > presenter_waiting_frames) {
            due_.pop_front();
        }
    }
    due_ready_.notify_all();
}

void NativePresentation::discard_pending() {
    const std::lock_guard lock(mutex_);
    due_.clear();
    handed_ns_.reset();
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
}

bool NativePresentation::wait_for_frame() {
    std::unique_lock lock(mutex_);
    due_ready_.wait(lock, [this] { return stopping_ || error_ || !due_.empty(); });
    return !stopping_ && !error_;
}

std::optional<QString> NativePresentation::error() const {
    const std::lock_guard lock(mutex_);
    return error_;
}

#endif

void NativeDevice::release_shared() {
    std::shared_ptr<NativeDevice> going;
    {
        SharedDevice& shared = shared_device();
        const std::lock_guard lock(shared.mutex);
        going = std::move(shared.device);
    }
}

}  // namespace vml::app
