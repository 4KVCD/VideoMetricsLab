// macOS Metal presenter for Video Compare (native_presentation.h): renders into
// a click-through CAMetalLayer on a dedicated pacing thread (one frame per
// display refresh) using shaders from native_metal.h.
#include "native_presentation.h"

#import <AppKit/AppKit.h>
#import <CoreVideo/CoreVideo.h>
#import <Metal/Metal.h>
#import <QuartzCore/QuartzCore.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <utility>
#include <vector>

#include "native_common.h"
#include "native_device.h"
#include "native_metal.h"
#include "native_pacing_mac.h"
#include "video_surround.h"
#include "vml/native_playback.h"

// Click-through NSView backed by a CAMetalLayer (mouse events fall through for zoom/pan).
@interface VMLNativeVideoView : NSView
@end

@implementation VMLNativeVideoView
- (BOOL)wantsUpdateLayer {
    return YES;
}
- (CALayer*)makeBackingLayer {
    return [CAMetalLayer layer];
}
- (NSView*)hitTest:(NSPoint)point {
    (void)point;
    return nil;
}
@end

namespace vml::app {

namespace {

constexpr std::array<float, 4> background = video_surround_rgba;

// Layer colour space: SDR (sRGB BT.709) or HDR10 (PQ BT.2020 with EDR).
enum class Space { sdr, hdr10 };

// Synchronizes main-thread NSWindow notifications with off-thread presenter teardown.
struct PresenterGuard {
    std::mutex mutex;
    bool alive = true;
};

struct Presenter {
    VMLNativeVideoView* view = nil;
    CAMetalLayer* layer = nil;
    id<MTLDevice> device = nil;
    id<MTLCommandQueue> queue = nil;
    id<MTLRenderPipelineState> pipeline = nil;
    id<MTLSamplerState> sampler = nil;
    CVMetalTextureCacheRef cache = nullptr;
    std::optional<Space> asked;
    // True while the host window is visible and not occluded.
    std::atomic<bool> shown{true};
    // Display refresh interval in seconds.
    std::atomic<double> refresh{1 / 120.0};
    // Shared with Metal presented handlers that may fire after teardown.
    std::shared_ptr<NativePacing> pacing = std::make_shared<NativePacing>();
    std::vector<id> observers;
    std::shared_ptr<PresenterGuard> guard = std::make_shared<PresenterGuard>();
};

// Pack Draw shader constants (matching native/d3d11_tonemap.cpp minus `picture`).
void make_constants(float* k, float width, float height, const float* source, const float* to_rgb,
                    const float* shading) {
    std::fill(k, k + native_metal_constants, 0.f);
    k[0] = source[0] / width;
    k[1] = source[1] / height;
    k[2] = source[2] / width;
    k[3] = source[3] / height;
    for (int i = 0; i < 12; i++) {
        k[4 + i] = to_rgb[i];
    }
    k[16] = 1.f;
    if (!shading) {
        return;
    }
    k[17] = shading[0];
    k[18] = shading[1];
    k[19] = shading[14];
    k[20] = shading[2];
    k[21] = shading[3];
    k[22] = shading[4];
    k[23] = shading[15];
    for (int row = 0; row < 3; row++) {
        for (int i = 0; i < 3; i++) {
            k[24 + 4 * row + i] = shading[5 + 3 * row + i];
        }
    }
}

// Returns true if the presenter view is visible and unoccluded (or not yet in a window).
bool on_screen(const Presenter& presenter) {
    NSWindow* window = presenter.view.window;
    return window == nil || (window.visible && (window.occlusionState & NSWindowOcclusionStateVisible) != 0 &&
                             !presenter.view.hiddenOrHasHiddenAncestor);
}

// Sync layer size, backing scale, and display refresh rate to the parent NSView (main thread).
void follow(Presenter& presenter) {
    NSView* parent = presenter.view.superview;
    if (parent == nil) {
        return;
    }
    presenter.shown = on_screen(presenter);
    if (const NSInteger rate = parent.window.screen.maximumFramesPerSecond; rate > 0) {
        presenter.refresh = 1.0 / static_cast<double>(rate);
    }
    if (!NSEqualRects(presenter.view.frame, parent.bounds)) {
        presenter.view.frame = parent.bounds;
    }
    const CGFloat scale = parent.window != nil ? parent.window.backingScaleFactor : 1.0;
    const CGSize size = CGSizeMake(std::max<CGFloat>(1, std::round(parent.bounds.size.width * scale)),
                                   std::max<CGFloat>(1, std::round(parent.bounds.size.height * scale)));
    if (presenter.layer.contentsScale != scale) {
        presenter.layer.contentsScale = scale;
    }
    if (!CGSizeEqualToSize(presenter.layer.drawableSize, size)) {
        presenter.layer.drawableSize = size;
    }
}

// Restore first responder to Qt's content view so shortcuts keep working after
// the native video subview is added or removed.
void keep_keys(NSWindow* window) {
    if (window != nil && window.firstResponder == window && window.contentView != nil) {
        [window makeFirstResponder:window.contentView];
    }
}

// Choose layer colour space (HDR10 vs SDR) for a frame and its shading mode.
Space space_of(const NativeFrame& frame, const std::optional<std::array<float, 16>>& shading) {
    if (shading) {
        return (*shading)[0] == 2.0f ? Space::hdr10 : Space::sdr;
    }
    return frame.hdr10 ? Space::hdr10 : Space::sdr;
}

// Update CAMetalLayer colour space and EDR metadata when `space` changes.
void set_space(Presenter& presenter, Space space) {
    if (presenter.asked == space) {
        return;
    }
    presenter.asked = space;
    [CATransaction begin];
    [CATransaction setDisableActions:YES];
    if (space == Space::hdr10) {
        CGColorSpaceRef pq = CGColorSpaceCreateWithName(kCGColorSpaceITUR_2100_PQ);
        presenter.layer.colorspace = pq;
        CGColorSpaceRelease(pq);
        presenter.layer.wantsExtendedDynamicRangeContent = YES;
        // Supply 1000-nit mastering metadata so macOS tone-maps into current EDR headroom.
        presenter.layer.EDRMetadata = [CAEDRMetadata HDR10MetadataWithMinLuminance:0.005f
                                                                      maxLuminance:1000.0f
                                                                opticalOutputScale:100.0f];
    } else {
        CGColorSpaceRef srgb = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
        presenter.layer.colorspace = srgb;
        CGColorSpaceRelease(srgb);
        presenter.layer.wantsExtendedDynamicRangeContent = NO;
        presenter.layer.EDRMetadata = nil;
    }
    [CATransaction commit];
}

// Detach observers and dispatch NSView removal/deletion to the main queue.
void retire(Presenter* presenter) {
    {
        const std::lock_guard unused(presenter->guard->mutex);
        presenter->guard->alive = false;
    }
    for (id observer : presenter->observers) {
        [[NSNotificationCenter defaultCenter] removeObserver:observer];
    }
    // Remove NSView and delete `presenter` on the main queue (AppKit requirement).
    dispatch_async(dispatch_get_main_queue(), ^{
      NSWindow* window = presenter->view.window;
      [presenter->view removeFromSuperview];
      keep_keys(window);
      delete presenter;
    });
}

}  // namespace

std::optional<QString> NativePresentation::unavailable() {
    static const std::optional<QString> problem = []() -> std::optional<QString> {
        if (MTLCreateSystemDefaultDevice() == nil) {
            return QStringLiteral("this Mac has no Metal device");
        }
        return std::nullopt;
    }();
    return problem;
}

void NativePresentation::prepare() {
    // Pre-compile Metal shaders off the UI thread (NativePool::load).
    try {
        NSError* error = nil;
        native_metal_library((__bridge id<MTLDevice>)NativeDevice::shared()->metal(), &error);
    } catch (const std::exception&) {
        // Device errors are reported when playback starts.
    }
}

NativePresentation::NativePresentation(std::shared_ptr<NativeDevice> device, NativeWindowHandle window,
                                       bool hdr_display)
    : device_(std::move(device)), window_(window) {
    NSView* parent = (__bridge NSView*)window_;
    if (parent == nil) {
        throw std::runtime_error("Could not set up the native video presentation");
    }
    auto presenter = std::make_unique<Presenter>();
    presenter->device = (__bridge id<MTLDevice>)device_->metal();
    presenter->cache = static_cast<CVMetalTextureCacheRef>(device_->texture_cache());
    NSError* error = nil;
    id<MTLLibrary> library = native_metal_library(presenter->device, &error);
    if (library == nil) {
        throw std::runtime_error("Could not set up the native video presentation: the Metal shaders did not compile");
    }
    // Use 10-bit drawables on HDR displays so both PQ/BT.2020 and SDR frames present cleanly.
    const MTLPixelFormat format = hdr_display ? MTLPixelFormatBGR10A2Unorm : MTLPixelFormatBGRA8Unorm;
    MTLRenderPipelineDescriptor* description = [MTLRenderPipelineDescriptor new];
    description.vertexFunction = [library newFunctionWithName:@"present_vertex"];
    description.fragmentFunction = [library newFunctionWithName:@"present_fragment"];
    description.colorAttachments[0].pixelFormat = format;
    presenter->pipeline = [presenter->device newRenderPipelineStateWithDescriptor:description error:&error];
    MTLSamplerDescriptor* sampling = [MTLSamplerDescriptor new];
    sampling.minFilter = sampling.magFilter = MTLSamplerMinMagFilterLinear;
    sampling.sAddressMode = sampling.tAddressMode = MTLSamplerAddressModeClampToEdge;
    presenter->sampler = [presenter->device newSamplerStateWithDescriptor:sampling];
    presenter->queue = [presenter->device newCommandQueue];
    if (presenter->pipeline == nil || presenter->sampler == nil || presenter->queue == nil) {
        throw std::runtime_error("Could not set up the native video presentation");
    }
    presenter->view = [[VMLNativeVideoView alloc] initWithFrame:parent.bounds];
    presenter->view.wantsLayer = YES;
    presenter->view.autoresizingMask = NSViewWidthSizable | NSViewHeightSizable;
    presenter->layer = (CAMetalLayer*)presenter->view.layer;
    presenter->layer.device = presenter->device;
    presenter->layer.pixelFormat = format;
    presenter->layer.framebufferOnly = YES;
    presenter->layer.opaque = YES;
    presenter->layer.maximumDrawableCount = 2;
    presenter->layer.displaySyncEnabled = YES;
    set_space(*presenter, Space::sdr);
    [parent addSubview:presenter->view];
    keep_keys(parent.window);
    follow(*presenter);
    // Wake the presenter thread when the window becomes visible again (e.g. unminimized while paused).
    Presenter* raw = presenter.get();
    const std::shared_ptr<PresenterGuard> guard = raw->guard;
    for (NSNotificationName name : {NSWindowDidChangeOcclusionStateNotification, NSWindowDidDeminiaturizeNotification,
                                    NSWindowDidMiniaturizeNotification}) {
        raw->observers.push_back([[NSNotificationCenter defaultCenter]
            addObserverForName:name
                        object:nil
                         queue:[NSOperationQueue mainQueue]
                    usingBlock:^(NSNotification* note) {
                      const std::lock_guard used(guard->mutex);
                      if (guard->alive && note.object == raw->view.window) {
                          raw->shown = on_screen(*raw);
                          {
                              const std::lock_guard lock(mutex_);
                          }
                          due_ready_.notify_all();
                      }
                    }]);
    }
    presenter_ = presenter.release();
    try {
        thread_ = std::thread([this] { present_paced(); });
    } catch (...) {
        // Destructor won't run on throw; detach observers immediately.
        retire(static_cast<Presenter*>(presenter_));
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
    retire(static_cast<Presenter*>(presenter_));
}

void NativePresentation::follow_window() { follow(*static_cast<Presenter*>(presenter_)); }

void NativePresentation::present_paced() {
    // Drain queued frames one per Metal drawable (once per refresh); exit on stop or error.
    auto* presenter = static_cast<Presenter*>(presenter_);
    while (true) {
        {
            std::unique_lock lock(mutex_);
            due_ready_.wait(lock, [this] { return stopping_ || !due_.empty(); });
            if (stopping_) {
                return;
            }
        }
        if (!presenter->shown) {
            // Skip nextDrawable() while occluded (it blocks 1 s and would stall
            // shutdown); keep only the latest frame to redraw when uncovered.
            std::unique_lock lock(mutex_);
            while (due_.size() > 1) {
                due_.pop_front();
            }
            due_ready_.wait_for(lock, std::chrono::milliseconds(100),
                                [this, presenter] { return stopping_ || presenter->shown.load(); });
            continue;
        }
        @autoreleasepool {
            // Set layer colour space before acquiring a drawable (drawables lock
            // in the layer's colour space at acquisition time).
            const bool spaces = presenter->layer.pixelFormat == MTLPixelFormatBGR10A2Unorm;
            if (spaces) {
                std::optional<Space> next;
                {
                    const std::lock_guard lock(mutex_);
                    if (!due_.empty()) {
                        next = space_of(*due_.front().frame, due_.front().shading);
                    }
                }
                if (next) {
                    set_space(*presenter, *next);
                }
            }
            // Blocks up to 1 s if no drawable is available; retry on nil.
            id<CAMetalDrawable> drawable = [presenter->layer nextDrawable];
            if (drawable == nil) {
                continue;
            }
            Due due;
            {
                const std::lock_guard lock(mutex_);
                if (stopping_ || due_.empty()) {
                    return;
                }
                // Re-acquire drawable if a frame with a different colour space arrived while waiting.
                if (spaces && space_of(*due_.front().frame, due_.front().shading) != presenter->asked) {
                    continue;
                }
                due = std::move(due_.front());
                due_.pop_front();
            }
            current_drawable_ = (__bridge void*)drawable;
            draw(due);
            current_drawable_ = nullptr;
        }
        const std::lock_guard lock(mutex_);
        if (error_) {
            return;
        }
    }
}

void NativePresentation::draw(const Due& due) {
    auto* presenter = static_cast<Presenter*>(presenter_);
    id<CAMetalDrawable> drawable = (__bridge id<CAMetalDrawable>)current_drawable_;
    const NativeFrame& frame = *due.frame;
    const auto fail = [this](const QString& why) {
        const std::lock_guard lock(mutex_);
        error_ = QStringLiteral("Native presentation failed: %1").arg(why);
    };
    CVPixelBufferRef picture = frame.picture;
    const std::optional<std::pair<MTLPixelFormat, MTLPixelFormat>> formats = plane_formats(picture);
    if (!formats) {
        fail(QStringLiteral("a picture in a layout the presenter does not draw"));
        return;
    }
    // Layer colour space was already configured before acquiring `drawable`.
    std::vector<CVMetalTextureRef> held;
    id<MTLTexture> planes[2] = {nil, nil};
    {
        const std::lock_guard lock(device_->lock());
        for (size_t plane = 0; plane < 2; ++plane) {
            const auto [texture, texture_held] =
                plane_texture(presenter->cache, picture, plane, plane == 0 ? formats->first : formats->second);
            planes[plane] = texture;
            if (texture_held != nullptr) {
                held.push_back(texture_held);
            }
        }
    }
    const auto release_held = [held] {
        for (CVMetalTextureRef texture : held) {
            CFRelease(texture);
        }
    };
    if (planes[0] == nil || planes[1] == nil) {
        release_held();
        fail(QStringLiteral("the picture could not be read"));
        return;
    }
    const float picture_width = static_cast<float>(CVPixelBufferGetWidth(picture));
    const float picture_height = static_cast<float>(CVPixelBufferGetHeight(picture));
    const id<MTLTexture> target = drawable.texture;
    const float width = static_cast<float>(target.width);
    const float height = static_cast<float>(target.height);
    float s[4] = {0, 0, picture_width, picture_height};
    if (due.placement.source[2] > 0 && due.placement.source[3] > 0) {
        for (int i = 0; i < 4; i++) {
            s[i] = static_cast<float>(due.placement.source[static_cast<std::size_t>(i)]);
        }
    }
    float t[4];
    if (due.placement.target[2] > 0 && due.placement.target[3] > 0) {
        for (int i = 0; i < 4; i++) {
            t[i] = static_cast<float>(due.placement.target[static_cast<std::size_t>(i)]);
        }
    } else {  // Aspect-fit to whole pixels.
        const float scale = std::min(width / s[2], height / s[3]);
        t[2] = std::round(s[2] * scale);
        t[3] = std::round(s[3] * scale);
        t[0] = std::floor((width - t[2]) / 2);
        t[1] = std::floor((height - t[3]) / 2);
    }
    float constants[native_metal_constants];
    make_constants(constants, picture_width, picture_height, s, rows_for(frame).data(),
                   due.shading ? due.shading->data() : nullptr);

    MTLRenderPassDescriptor* pass = [MTLRenderPassDescriptor renderPassDescriptor];
    pass.colorAttachments[0].texture = target;
    pass.colorAttachments[0].loadAction = MTLLoadActionClear;
    pass.colorAttachments[0].clearColor = MTLClearColorMake(background[0], background[1], background[2], background[3]);
    pass.colorAttachments[0].storeAction = MTLStoreActionStore;
    id<MTLCommandBuffer> commands = [presenter->queue commandBuffer];
    id<MTLRenderCommandEncoder> encoder = [commands renderCommandEncoderWithDescriptor:pass];
    [encoder setRenderPipelineState:presenter->pipeline];
    [encoder setViewport:MTLViewport{t[0], t[1], t[2], t[3], 0, 1}];
    [encoder setVertexBytes:constants length:sizeof constants atIndex:0];
    [encoder setFragmentBytes:constants length:sizeof constants atIndex:0];
    [encoder setFragmentTexture:planes[0] atIndex:0];
    [encoder setFragmentTexture:planes[1] atIndex:1];
    [encoder setFragmentSamplerState:presenter->sampler atIndex:0];
    [encoder drawPrimitives:MTLPrimitiveTypeTriangleStrip vertexStart:0 vertexCount:4];
    [encoder endEncoding];
    // Report presentation latency to NativePacing and enforce minimum hold duration.
    const std::shared_ptr<NativePacing> pacing = presenter->pacing;
    const double handed =
        CACurrentMediaTime() - std::chrono::duration<double>(std::chrono::steady_clock::now() - due.handed).count();
    [drawable addPresentedHandler:^(id<MTLDrawable> shown) {
      if (shown.presentedTime > 0) {  // 0 indicates the drawable was dropped.
          pacing->shown(shown.presentedTime - handed);
      }
    }];
    if (const double least = pacing->least_time(static_cast<double>(due.step_ns) / 1e9, presenter->refresh);
        least > 0) {
        [commands presentDrawable:drawable afterMinimumDuration:least];
    } else {
        [commands presentDrawable:drawable];
    }
    // Retain frame and CVMetalTextures until GPU execution completes.
    NativeFramePtr kept = due.frame;
    [commands addCompletedHandler:^(id<MTLCommandBuffer>) {
      release_held();
      (void)kept;
    }];
    [commands commit];
}

}  // namespace vml::app
