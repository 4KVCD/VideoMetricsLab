#include "hdr_linux.h"
#include "vulkan_playback_linux.h"
#include "cuda_upload_linux.h"

#include <algorithm>
#include <optional>
#include <vector>

#include <QGuiApplication>
#include <QPlatformSurfaceEvent>
#include <QPointer>
#include <QVulkanInstance>
#include <QWidget>
#include <QWindow>
#include <libplacebo/vulkan.h>

#include "hdr_renderer_linux.h"
#include "native_linux.h"
#include "vml/gpu_choice.h"
#include "yuv_upload.h"

namespace vml::app {
namespace {

class VulkanWindow final : public QObject, public VulkanOutput {
public:
    ~VulkanWindow() override {
        release();
        delete container_.data();  // Qt destroys the VkSurface before the instance.
    }

    bool create(QWidget& host, AVHWDeviceContext* device, bool hdr) {
        hdr_ = hdr;
        const QByteArray extension("VK_EXT_swapchain_colorspace");
        if (device) {
            const auto instance = playback_instance(*device, hdr);
            if (!instance) return false;
            instance_.setVkInstance(instance);
        } else {
            if (!instance_.supportedExtensions().contains(extension)) return false;
            instance_.setApiVersion(QVersionNumber(1, 2));
            instance_.setExtensions({extension});
        }
        if (!instance_.create() || (!device && !instance_.extensions().contains(extension))) return false;

        window_ = new QWindow;
        window_->setSurfaceType(QSurface::VulkanSurface);
        window_->setVulkanInstance(&instance_);
        window_->setFlag(Qt::WindowTransparentForInput);
        container_ = QWidget::createWindowContainer(window_, &host);
        container_->setAttribute(Qt::WA_TransparentForMouseEvents);
        container_->setFocusPolicy(Qt::NoFocus);
        container_->setGeometry(host.rect());
        window_->installEventFilter(this);
        // Qt reparents an embedded window on the first show. Request
        // its Vulkan surface only after it has a native parent.
        container_->show();
        window_->create();
        const auto surface = QVulkanInstance::surfaceForWindow(window_);
        if (!surface) return false;
        const auto selected = chosen_gpu();
        auto params = pl_vulkan_default_params;
        params.instance = instance_.vkInstance();
        params.surface = surface;
        params.device_name = selected && !selected->empty() ? selected->c_str() : nullptr;
        params.get_proc_addr = reinterpret_cast<PFN_vkGetInstanceProcAddr>(
            instance_.getInstanceProcAddr("vkGetInstanceProcAddr"));
        vk_ = device ? share_vulkan(*device, surface) : pl_vulkan_create(nullptr, &params);
        if (!vk_) return false;
        // FIFO on Wayland may wait for a frame callback that cannot arrive
        // while this child is hidden behind the other video; accept MAILBOX or IMMEDIATE.
        VkPresentModeKHR present_mode = VK_PRESENT_MODE_MAILBOX_KHR;
        if (QGuiApplication::platformName() == "wayland") {
            const auto mode = wayland_present_mode(surface);
            if (!mode) return false;
            present_mode = *mode;
        }
        pl_vulkan_swapchain_params options{};
        options.surface = surface;
        options.present_mode = present_mode;
        options.color_bits = hdr ? 10 : 8;
        options.swapchain_depth = 3;
        chain_ = pl_vulkan_create_swapchain(vk_, &options);
        if (!chain_) return false;
        pl_swapchain_colorspace_hint(chain_, hdr ? &pl_color_space_hdr10 : &pl_color_space_srgb);
        return true;
    }

    Input input() const override { return input_; }

    bool device_lost() const override { return vk_ && vk_->gpu && pl_gpu_is_failed(vk_->gpu); }

    void hide() override {
        if (container_) container_->hide();
    }

    bool show(const NativeFramePtr& frame, const NativeOutput::Placement& placement, bool source_hdr, bool hlg) override {
        if (!container_ || !chain_) return false;
        container_->setGeometry(container_->parentWidget()->rect());
        if (!container_->isVisible()) {
            container_->show();
            container_->raise();
        }
        if (!chain_) return false;
        const QSize size = container_->size() * container_->devicePixelRatioF();
        int width = size.width(), height = size.height();
        if (size.isEmpty() || !pl_swapchain_resize(chain_, &width, &height) ||
            width != size.width() || height != size.height()) return false;

        pl_swapchain_frame buffer{};
        if (!pl_swapchain_start_frame(chain_, &buffer)) return false;
        pl_frame target{};
        pl_frame_from_swapchain(&target, &buffer);
        const float black[3]{};
        pl_frame_clear(vk_->gpu, &target, black);
        const bool matched = hdr_ ? hdr_target(buffer) : !pl_color_space_is_hdr(&buffer.color_space);
        const bool drawn = matched && draw(*frame, placement, source_hdr, hlg, target);
        // Complete every acquisition, even when the compositor gave us SDR.
        if (!pl_swapchain_submit_frame(chain_)) return false;
        if (!drawn) return false;
        pl_swapchain_swap_buffers(chain_);
        return true;
    }

private:
    std::optional<VkPresentModeKHR> wayland_present_mode(VkSurfaceKHR surface) {
        const auto modes = reinterpret_cast<PFN_vkGetPhysicalDeviceSurfacePresentModesKHR>(
            instance_.getInstanceProcAddr("vkGetPhysicalDeviceSurfacePresentModesKHR"));
        uint32_t count = 0;
        if (!modes || modes(vk_->phys_device, surface, &count, nullptr) != VK_SUCCESS || !count) return std::nullopt;
        std::vector<VkPresentModeKHR> supported(count);
        if (modes(vk_->phys_device, surface, &count, supported.data()) != VK_SUCCESS) return std::nullopt;
        if (std::find(supported.begin(), supported.end(), VK_PRESENT_MODE_MAILBOX_KHR) != supported.end()) {
            return VK_PRESENT_MODE_MAILBOX_KHR;
        }
        if (std::find(supported.begin(), supported.end(), VK_PRESENT_MODE_IMMEDIATE_KHR) != supported.end()) {
            return VK_PRESENT_MODE_IMMEDIATE_KHR;
        }
        return std::nullopt;
    }

    bool eventFilter(QObject* obj, QEvent* event) override {
        if (obj == window_ && event->type() == QEvent::PlatformSurface &&
            static_cast<QPlatformSurfaceEvent*>(event)->surfaceEventType() ==
                QPlatformSurfaceEvent::SurfaceAboutToBeDestroyed) release();
        return false;
    }

    void release() {
        upload_.reset();
        renderer_.reset();
        if (chain_) pl_swapchain_destroy(&chain_);
        if (vk_) pl_vulkan_destroy(&vk_);
    }

    bool draw(const NativeFrame& frame, const NativeOutput::Placement& placement,
              bool source_hdr, bool hlg, pl_frame& target) {
        if (!renderer_) renderer_ = std::make_unique<HdrRenderer>(vk_->gpu);
        const auto* src = frame.surface->planes.get();
        OwnedFrame downloaded;
        input_ = Input::upload;
        if (src->format == AV_PIX_FMT_VULKAN) {
            VulkanPlanes guard;
            if (!guard.acquire(vk_, *src)) return false;
            input_ = Input::vulkan;
            const bool drawn = renderer_->draw(frame, placement, hlg, nullptr, nullptr, 0, 0, target,
                                                guard.planes, nullptr, true, !source_hdr);
            return guard.finish() && drawn;
        }
        if (src->format == AV_PIX_FMT_VAAPI && renderer_->draw_import(frame, placement, hlg, *src, target)) {
            input_ = Input::dma;
            return true;
        }
        if (src->format == AV_PIX_FMT_CUDA && !((frame.width | frame.height) & 1) && !cuda_failed_) {
            if (!upload_) upload_ = CudaUpload::open(vk_->gpu, *src);
            const auto pitch = size_t(frame.width) * (frame.ten_bit ? 2U : 1U);
            if (auto buffer = upload_ ? upload_->copy(*src, pitch) : nullptr) {
                if (renderer_->draw(frame, placement, hlg, nullptr, nullptr, pitch, pitch, target, nullptr, buffer))
                    input_ = Input::cuda;
                if (!upload_->submit()) upload_.reset();
            }
            if (input_ == Input::upload || !upload_) {
                upload_.reset();
                cuda_failed_ = true;
            }
        }
        if (input_ == Input::cuda) return true;
        if (src->format == AV_PIX_FMT_CUDA || src->format == AV_PIX_FMT_VAAPI) {
            downloaded.reset(av_frame_alloc());
            if (!downloaded || av_hwframe_transfer_data(downloaded.get(), src, 0) < 0 ||
                downloaded->hw_frames_ctx) return false;
            src = downloaded.get();
        }
        if (src->format == (frame.ten_bit ? AV_PIX_FMT_P010LE : AV_PIX_FMT_NV12) &&
            !((frame.width | frame.height) & 1) && src->linesize[0] > 0 && src->linesize[1] > 0) {
            return renderer_->draw(frame, placement, hlg, src->data[0], src->data[1],
                                   size_t(src->linesize[0]), size_t(src->linesize[1]), target);
        }
        const size_t pitch = size_t((frame.width + 1) & ~1) * (frame.ten_bit ? 2U : 1U);
        const size_t offset = pitch * size_t((frame.height + 1) & ~1);
        packed_.resize(offset + offset / 2);
        auto* y = packed_.data();
        auto* uv = y + offset;
        return write_planes(src, y, uv, pitch, pitch) &&
               renderer_->draw(frame, placement, hlg, y, uv, pitch, pitch, target);
    }

    std::unique_ptr<CudaUpload> upload_;
    bool hdr_ = true;
    bool cuda_failed_ = false;
    Input input_ = Input::upload;
    QVulkanInstance instance_;
    QPointer<QWidget> container_;
    QPointer<QWindow> window_;
    pl_vulkan vk_ = nullptr;
    pl_swapchain chain_ = nullptr;
    std::unique_ptr<HdrRenderer> renderer_;
    std::vector<uint8_t> packed_;
};

}  // namespace

std::unique_ptr<VulkanOutput> VulkanOutput::open(QWidget& host, AVHWDeviceContext* device, bool hdr) {
    if (qEnvironmentVariableIsSet("WSL_DISTRO_NAME") || qEnvironmentVariableIsSet("LIBGL_ALWAYS_SOFTWARE") ||
        (QGuiApplication::platformName() != "wayland" && QGuiApplication::platformName() != "xcb")) return {};
    auto output = std::make_unique<VulkanWindow>();
    if (!output->create(host, device, hdr)) return {};
    return output;
}

}  // namespace vml::app
