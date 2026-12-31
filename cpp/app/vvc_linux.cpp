#include "vvc_linux.h"
#include "vvc_planes_linux.h"

#include <cstdlib>
#include <limits>
#include <utility>

extern "C" {
#include <libavcodec/bsf.h>
}

#include "decoder_abi.h"
#include "ffmpeg_handles.h"
#include "vml/decoder_choice.h"
#include "vml/gpu_choice.h"
#include "vml/platform/library.h"
#include "vml/resources.h"
#include "vml/vulkan_loader.h"

namespace vml::app {
namespace {

struct ReleaseFilter {
    void operator()(AVBSFContext* filter) const { av_bsf_free(&filter); }
};

// The playback thread is both producer and consumer. Each receive takes at
// most one slot, including during EOF drain. A blocking nvf_finish here
// would deadlock when the reorder queue contains more frames than the pool.
class VulkanVideo final : public SoftwareVideo {
    platform::DynamicLibrary library_{resource_folder() / "native" / "vvdecvk_frames.so"};
    decltype(&nvf_open) open_ = library_.function<decltype(open_)>("nvf_open");
    decltype(&nvf_push) push_ = library_.function<decltype(push_)>("nvf_push");
    decltype(&nvf_pop) pop_ = library_.function<decltype(pop_)>("nvf_pop");
    decltype(&nvf_slot_planes) planes_ = library_.function<decltype(planes_)>("nvf_slot_planes");
    decltype(&nvf_release) release_ = library_.function<decltype(release_)>("nvf_release");
    decltype(&nvf_close) close_ = library_.function<decltype(close_)>("nvf_close");
    using Drain = int (*)(void*);
    Drain drain_ = library_.function<Drain>("nvf_drain_picture");
    std::unique_ptr<AVBSFContext, ReleaseFilter> filter_;
    OwnedPacket packet_{av_packet_alloc()};
    Params params_{};
    void* decoder_ = nullptr;
    int held_ = -1;
    bool draining_ = false;
    AVBufferRef* device_ = nullptr; // NativeDevice outlives the decoder.
    std::unique_ptr<VvcPlanes> pool_;

public:
    bool initialize(const DecodePlan& plan, const AVStream& stream, AVBufferRef* device) {
        device_ = device;
        if (!packet_ || library_.function<decltype(&nvf_params_version)>("nvf_params_version")() != NVF_PARAMS_VERSION)
            return false;
        const auto* filter = av_bsf_get_by_name("vvc_mp4toannexb");
        AVBSFContext* context = nullptr;
        if (!filter || av_bsf_alloc(filter, &context) < 0) return false;
        filter_.reset(context);
        context->time_base_in = stream.time_base;
        if (avcodec_parameters_copy(context->par_in, stream.codecpar) < 0 || av_bsf_init(context) < 0) return false;
        params_.device = -1;
        if (const auto chosen = chosen_gpu()) {
            // Keep software Vulkan devices in the index space used by VVdeC.
            std::vector<std::string> names;
            for (const auto& gpu : vulkan_gpus()) names.push_back(gpu.name);
            const auto index = chosen_among(names, *chosen);
            if (!index) return false;
            params_.device = static_cast<int>(*index);
        }
        params_.codec = CODEC_VVC;
        params_.width = params_.crop_w = plan.width;
        params_.height = params_.crop_h = plan.height;
        params_.bit_depth = plan.bit_depth;
        params_.shift = plan.bit_depth == 10 ? 6 : 0;
        params_.film_grain = plan.film_grain;
        params_.film_grain_kinds = plan.film_grain_kinds;
        params_.pool = 2;
        params_.handover = device_ != nullptr;
        flush();
        return decoder_ != nullptr;
    }

    ~VulkanVideo() override {
        release();
        pool_.reset();
        if (decoder_) close_(decoder_);
    }

    void release() override {
        if (held_ >= 0) release_(decoder_, std::exchange(held_, -1));
    }

    void flush() override {
        release();
        pool_.reset();
        if (decoder_) close_(decoder_);
        av_bsf_flush(filter_.get());
        av_packet_unref(packet_.get());
        draining_ = false;
        char error[512]{};
        decoder_ = open_(&params_, error, sizeof error);
        if (params_.handover) {
            if (decoder_) {
                pool_ = VvcPlanes::open(device_, params_, decoder_,
                    library_.function<decltype(&nvf_import_vulkan)>("nvf_import_planes"),
                    library_.function<decltype(&nvf_unimport)>("nvf_unimport"),
                    library_.function<decltype(&nvf_copy_planes)>("nvf_copy_planes"));
                if (pool_) return;
                close_(decoder_);
            }
            params_.handover = 0;
            decoder_ = open_(&params_, error, sizeof error);
        }
    }

    int send(const AVPacket* packet) override {
        if (!decoder_) return AVERROR_EXTERNAL;
        if (!packet) return av_bsf_send_packet(filter_.get(), nullptr);
        const int copied = av_packet_ref(packet_.get(), packet);
        if (copied < 0) return copied;
        const int result = av_bsf_send_packet(filter_.get(), packet_.get());
        av_packet_unref(packet_.get());
        return result;
    }

    int receive(AVFrame* frame) override {
        if (!decoder_) return AVERROR_EXTERNAL;
        release();
        long long stamp = AV_NOPTS_VALUE;
        for (;;) {
            if (!draining_) {
                const int result = av_bsf_receive_packet(filter_.get(), packet_.get());
                if (result == AVERROR_EOF) {
                    draining_ = true;
                } else if (result < 0) {
                    return result;
                } else {
                    const auto& p = *packet_;
                    const int sent = push_(decoder_, p.data, p.size, p.pts);
                    av_packet_unref(packet_.get());
                    if (sent < 0) return AVERROR_EXTERNAL;
                }
            }
            if (draining_) {
                const int result = drain_(decoder_);
                if (result == NVF_END) return AVERROR_EOF;
                if (result != NVF_FRAME) return AVERROR_EXTERNAL;
            }
            const int result = pop_(decoder_, 0, &held_, &stamp);
            if (result == NVF_FRAME) break;
            if (result != NVF_TIMEOUT || draining_) return AVERROR_EXTERNAL;
        }
        const void* planes[3]{};
        long long pitches[3]{};
        av_frame_unref(frame);
        if (pool_) {
            if (!pool_->pack(held_, *frame)) return AVERROR_EXTERNAL;
            release();
        } else {
            if (planes_(decoder_, held_, planes, pitches)) return AVERROR_EXTERNAL;
            frame->width = params_.width;
            frame->height = params_.height;
            frame->format = params_.bit_depth == 10 ? AV_PIX_FMT_YUV420P10LE : AV_PIX_FMT_YUV420P;
        }
        frame->pts = frame->best_effort_timestamp = stamp;
        const auto& info = *filter_->par_out;
        frame->colorspace = info.color_space;
        frame->color_range = info.color_range;
        frame->color_primaries = info.color_primaries;
        frame->color_trc = info.color_trc;
        if (pool_) return 0;
        for (int i = 0; i < 3; ++i) {
            if (pitches[i] > std::numeric_limits<int>::max()) return AVERROR_EXTERNAL;
            frame->data[i] = const_cast<uint8_t*>(static_cast<const uint8_t*>(planes[i]));
            frame->linesize[i] = static_cast<int>(pitches[i]);
        }
        return 0;
    }
};

}  // namespace

std::unique_ptr<SoftwareVideo> vulkan_video(const VideoInfo& info, const AVStream& stream, AVBufferRef* device) {
    if (info.codec_name != "vvc" || std::getenv("WSL_DISTRO_NAME")) return {};
    try {
        const auto plan = plan_decode(info, {}, 6);
        if (!vvdec_takes(plan) || plan.chroma != ChromaLayout::yuv420) return {};
        auto video = std::make_unique<VulkanVideo>();
        if (video->initialize(plan, stream, device)) return video;
    } catch (const std::exception&) {
        // A missing module or unsupported stream keeps the CPU decoder.
    }
    return {};
}

}  // namespace vml::app
