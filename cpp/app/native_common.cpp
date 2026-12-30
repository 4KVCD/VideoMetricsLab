#include "native_common.h"

#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <tuple>
#include <utility>

#include "ffmpeg_api.h"
#include "native_presentation.h"
#include "vml/native_playback.h"
#include "vml/resources.h"

namespace vml::app {

namespace {

std::optional<std::string> load_checked_ffmpeg() {
    if (std::optional<std::string> problem = load_bundled_ffmpeg(ffmpeg_library_folder())) {
        return problem;
    }
    if (avutil_version() >> 16 != LIBAVUTIL_VERSION_MAJOR || avcodec_version() >> 16 != LIBAVCODEC_VERSION_MAJOR ||
        avformat_version() >> 16 != LIBAVFORMAT_VERSION_MAJOR || swscale_version() >> 16 != LIBSWSCALE_VERSION_MAJOR ||
        swresample_version() >> 16 != LIBSWRESAMPLE_VERSION_MAJOR) {
        return "FFmpeg's libraries are not the version this app was built for";
    }
    // Silence FFmpeg console logs; decoder fallbacks are reported in the UI status line.
    av_log_set_level(AV_LOG_QUIET);
    return std::nullopt;
}

}  // namespace

std::optional<std::string> load_ffmpeg_libraries() {
    static const std::optional<std::string> problem = load_checked_ffmpeg();  // tried once, whichever thread is first
    return problem;
}

const std::array<float, 12>& rows_for(const NativeFrame& frame) {
    static std::mutex mutex;
    static std::map<std::tuple<std::string, bool, bool>, std::array<float, 12>> made;
    const std::lock_guard lock(mutex);
    const auto key = std::make_tuple(frame.matrix, frame.full_range, frame.ten_bit);
    auto found = made.find(key);
    if (found == made.end()) {
        found = made.emplace(key, yuv_to_rgb(frame.matrix, frame.full_range, frame.ten_bit)).first;
    }
    return found->second;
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

void NativeDevice::release_shared() {
    std::shared_ptr<NativeDevice> going;
    {
        SharedDevice& shared = shared_device();
        const std::lock_guard lock(shared.mutex);
        going = std::move(shared.device);
    }
}

}  // namespace vml::app
