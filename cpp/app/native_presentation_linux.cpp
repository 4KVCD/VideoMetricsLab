#include "native_presentation.h"

#include <QOpenGLFunctions_3_3_Core>
#include <QOpenGLShaderProgram>
#include <QOpenGLWidget>
#include <QVBoxLayout>
#include <algorithm>
#include <utility>
#include <vector>

#include <QScreen>
#include <QPointer>
#include "dma_textures_linux.h"
#include "hdr_linux.h"
#include "vulkan_playback_linux.h"
#include "cuda_textures_linux.h"
#include "native_device.h"
#include "native_common.h"
#include "native_linux.h"
#include "yuv_upload.h"

namespace vml::app {
namespace {

constexpr auto vertex = R"(
#version 330 core
uniform vec4 crop;
out vec2 uv;
void main() {
    vec2 corner = vec2(gl_VertexID & 1, gl_VertexID >> 1);
    uv = crop.xy + corner * crop.zw;
    gl_Position = vec4(corner.x * 2 - 1, 1 - corner.y * 2, 0, 1);
}
)";

constexpr auto fragment = R"(
#version 330 core
in vec2 uv;
out vec4 colour;
uniform sampler2D luma;
uniform sampler2D chroma;
uniform vec4 rows[3];
uniform float shade[16];
uniform ivec2 taps;
uniform vec2 footprint;

vec3 light(vec3 rgb, vec3 weights) {
    if (shade[1] < 1.5) {
        vec3 p = pow(rgb, vec3(1.0 / 78.84375));
        return 10000 * pow(max(p - 0.8359375, 0.0) / max(18.8515625 - 18.6875 * p, 1e-6),
                           vec3(1.0 / 0.1593017578125));
    }
    vec3 scene = mix(rgb * rgb / 3, (exp((rgb - 0.55991073) / 0.17883277) + 0.28466892) / 12,
                     greaterThan(rgb, vec3(0.5)));
    return scene * pow(max(dot(scene, weights), 1e-8), 0.2) * shade[14];
}

vec3 tone(vec3 rgb) {
    vec3 weights = vec3(shade[2], shade[3], shade[4]);
    vec3 nits = light(rgb, weights);
    float white = shade[15];
    float y = max(dot(nits, weights) / white, 0.0);
    float w = shade[14] / white;
    vec3 linear = nits / white * (1 + y / (w * w)) / (1 + y);
    vec3 mapped = clamp(linear * mat3(shade[5], shade[6], shade[7], shade[8], shade[9], shade[10],
                                      shade[11], shade[12], shade[13]), 0, 1);
    return mix(12.92 * mapped, 1.055 * pow(mapped, vec3(1.0 / 2.4)) - 0.055,
               greaterThan(mapped, vec3(0.0031308)));
}

void main() {
    vec3 sum = vec3(0);
    for (int j = 0; j < taps.y; ++j) {
        for (int i = 0; i < taps.x; ++i) {
            vec2 at = uv + ((vec2(i,j) + 0.5) / vec2(taps) - 0.5) * footprint;
            sum += vec3(texture(luma, at).r, texture(chroma, at).rg);
        }
    }
    vec4 pixel = vec4(sum / float(taps.x * taps.y), 1);
    vec3 rgb = clamp(vec3(dot(rows[0], pixel), dot(rows[1], pixel), dot(rows[2], pixel)), 0, 1);
    colour = vec4(shade[0] > 0.5 ? tone(rgb) : rgb, 1);
}
)";

}  // namespace

// Qt owns the display cadence and the GL context. Only the GUI thread
// touches these resources. Coalesce queued updates while keeping the last
// displayed frame available for expose, resize and GL context recreation.
struct PresentationState final : QOpenGLWidget, protected QOpenGLFunctions_3_3_Core {
    struct Picture {
        NativeFramePtr frame;
        NativeOutput::Placement placement;
        std::array<float, 16> shading;
    };
    Picture pending{}, visible{};
    std::optional<QString> problem;
    std::unique_ptr<QOpenGLShaderProgram> program;
    GLuint textures[2]{};
    GLuint array = 0;
    std::weak_ptr<const NativeFrame> uploaded;
    std::vector<uint8_t> packed;
    QSize allocation;
    bool deep = false;
    QMetaObject::Connection cleanup;

    struct DeviceRef {
        AVBufferRef* ref = nullptr;
        ~DeviceRef() { av_buffer_unref(&ref); }
        void reset(AVBufferRef* next = nullptr) {
            av_buffer_unref(&ref);
            if (next) ref = av_buffer_ref(next);
        }
        void* data() const { return ref ? ref->data : nullptr; }
    };

    std::shared_ptr<NativeDevice> device;
    std::unique_ptr<CudaTextures> cuda;
    // Declared before `output` so `VulkanOutput` always tears down before the borrowed AVHWDeviceContext.
    DeviceRef attempted_device;
    std::unique_ptr<VulkanOutput> output;
    std::unique_ptr<DmaTextures> dma;
    bool external = false;
    bool accepts_cuda = false;
    bool accepts_va = false;

    void advertise(bool cuda_input, bool va_input) {
        if (cuda_input != accepts_cuda) device->cuda_presenters.fetch_add(cuda_input ? 1 : -1);
        if (va_input != accepts_va) device->va_presenters.fetch_add(va_input ? 1 : -1);
        accepts_cuda = cuda_input;
        accepts_va = va_input;
    }
    bool display_aware = false;
    QPointer<QScreen> attempted;
    bool vulkan_visible = false;
    bool hdr_signal = false;
    bool requested_hdr = false;
    QString software;

    bool present_vulkan(const Picture& picture) {
        AVBufferRef* device_ref = picture.frame && picture.frame->surface && picture.frame->surface->planes ?
            picture_device_ref(*picture.frame->surface->planes) : nullptr;
        auto* context = device_ref ? reinterpret_cast<AVHWDeviceContext*>(device_ref->data) : nullptr;
        const bool source_hdr = picture.shading[0] || (display_aware && picture.frame && picture.frame->hdr10);
        const bool want_hdr = display_aware && source_hdr;
        if (!picture.frame || (!want_hdr && !context) ||
            picture.placement.target[2] <= 0 || picture.placement.target[3] <= 0) {
            if (vulkan_visible && output) output->hide();
            return false;
        }
        if (attempted != screen() || attempted_device.data() != (device_ref ? device_ref->data : nullptr) ||
            want_hdr != requested_hdr) {
            requested_hdr = want_hdr;
            hdr_signal = want_hdr;
            output.reset();
            attempted_device.reset(device_ref);
            attempted = screen();
            output = VulkanOutput::open(*parentWidget(), context, want_hdr);
        }
        const auto draw = [&] {
            return output && output->show(picture.frame, picture.placement, source_hdr, picture.shading[1] == 2.f);
        };
        if (draw()) return true;
        if (output && output->device_lost()) {
            device->mark_lost();
            output.reset();
            return false;
        }
        // A Vulkan decoder can stay on-device on an SDR monitor. Remember
        // a declined HDR swapchain until the screen or requested mode changes.
        if (context && hdr_signal) {
            output.reset();
            hdr_signal = false;
            output = VulkanOutput::open(*parentWidget(), context, false);
            if (draw()) return true;
            if (output && output->device_lost()) {
                device->mark_lost();
            }
        }
        output.reset();
        return false;
    }

    PresentationState(QWidget& host, std::shared_ptr<NativeDevice> gpu)
        : QOpenGLWidget(&host), device(std::move(gpu)) {
        setAttribute(Qt::WA_TransparentForMouseEvents);
        auto wanted = format();
        wanted.setVersion(3, 3);
        wanted.setProfile(QSurfaceFormat::CoreProfile);
        setFormat(wanted);
        auto* layout = new QVBoxLayout(&host);
        layout->setContentsMargins(0, 0, 0, 0);
        layout->addWidget(this);
        show();
    }

    ~PresentationState() override {
        release();
        output.reset();
        attempted_device.reset();
    }

    void release() {
        advertise(false, false);
        disconnect(cleanup);
        if (!array) return;
        makeCurrent();
        dma.reset();
        cuda.reset();
        program.reset();
        glDeleteTextures(2, textures);
        glDeleteVertexArrays(1, &array);
        array = 0;
        allocation = {};
        uploaded.reset();
        doneCurrent();
    }

    void initializeGL() override {
        if (!initializeOpenGLFunctions()) {
            problem = QStringLiteral("OpenGL 3.3 is unavailable");
            return;
        }
        const QByteArray renderer(reinterpret_cast<const char*>(glGetString(GL_RENDERER)));
        software.clear();
        for (const auto* driver : {"llvmpipe", "softpipe", "swrast", "SwiftShader"}) {
            if (renderer.contains(driver)) software = QString::fromLatin1(driver);
        }
        cleanup = connect(context(), &QOpenGLContext::aboutToBeDestroyed, this, &PresentationState::release);
        dma = DmaTextures::open(*this);
        cuda = CudaTextures::open(device->hardware());
        advertise(cuda != nullptr, dma != nullptr);
        glGenVertexArrays(1, &array);
        glGenTextures(2, textures);
        program = std::make_unique<QOpenGLShaderProgram>();
        if (!program->addShaderFromSourceCode(QOpenGLShader::Vertex, vertex) ||
            !program->addShaderFromSourceCode(QOpenGLShader::Fragment, fragment) || !program->link()) {
            problem = program->log();
        }
    }

    void allocate(int i, int w, int h, bool ten_bit) {
        const GLenum format = i ? GL_RG : GL_RED;
        const GLenum type = ten_bit ? GL_UNSIGNED_SHORT : GL_UNSIGNED_BYTE;
        const GLint storage = ten_bit ? (i ? GL_RG16 : GL_R16) : (i ? GL_RG8 : GL_R8);
        glTexImage2D(GL_TEXTURE_2D, 0, storage, w >> i, h >> i, 0, format, type, nullptr);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    }

    bool bind_planes(const NativeFramePtr& frame, int w, int h) {
        const auto* source = frame->surface->planes.get();
        external = false;
        if (source->format == AV_PIX_FMT_VAAPI && dma && dma->bind(*source, frame->ten_bit)) {
            external = true;
            return true;
        }
        const bool changed = uploaded.lock() != frame;
        const bool resize = allocation != QSize(w, h) || deep != frame->ten_bit;
        const auto pitch = static_cast<size_t>(w) * (frame->ten_bit ? 2U : 1U);
        const auto offset = pitch * static_cast<size_t>(h);
        if (resize && cuda) cuda->detach();
        for (int i = 0; i < 2; ++i) {
            glActiveTexture(i ? GL_TEXTURE1 : GL_TEXTURE0);
            glBindTexture(GL_TEXTURE_2D, textures[i]);
            if (resize) allocate(i, w, h, frame->ten_bit);
        }
        glActiveTexture(GL_TEXTURE0);
        if (!changed) return glGetError() == GL_NO_ERROR;
        OwnedFrame fallback;
        if (source->format == AV_PIX_FMT_VULKAN) {
            fallback = download_picture(*source, frame->ten_bit);
            if (!fallback) return false;
            source = fallback.get();
        }
        if (source->format == AV_PIX_FMT_CUDA || source->format == AV_PIX_FMT_VAAPI) {
            if (source->format == AV_PIX_FMT_CUDA && cuda && cuda->copy(*source, textures, frame->ten_bit)) {
                uploaded = frame;
                allocation = QSize(w, h);
                deep = frame->ten_bit;
                return glGetError() == GL_NO_ERROR;
            }
            // Continue with this picture and any already queued GPU pictures.
            // New frames will be transferred on the decoder thread.
            if (source->format == AV_PIX_FMT_CUDA) {
                cuda.reset();
                advertise(vulkan_visible, accepts_va);
            }
            fallback.reset(av_frame_alloc());
            if (!fallback || av_hwframe_transfer_data(fallback.get(), source, 0) < 0 ||
                fallback->hw_frames_ctx) return false;
            source = fallback.get();
        }
        const bool direct = (source->format == AV_PIX_FMT_NV12 || source->format == AV_PIX_FMT_P010LE) &&
                            w == frame->width && h == frame->height && source->linesize[0] > 0 && source->linesize[1] > 0;
        if (!direct) {
            packed.resize(offset + offset / 2);
            if (!write_planes(source, packed.data(), packed.data() + offset, pitch, pitch)) return false;
        }
        glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
        for (int i = 0; i < 2; ++i) {
            glActiveTexture(i ? GL_TEXTURE1 : GL_TEXTURE0);
            glBindTexture(GL_TEXTURE_2D, textures[i]);
            const GLenum format = i ? GL_RG : GL_RED;
            const GLenum type = frame->ten_bit ? GL_UNSIGNED_SHORT : GL_UNSIGNED_BYTE;
            const auto* pixels = direct ? source->data[i] : packed.data() + (i ? offset : 0);
            const int stride = direct ? source->linesize[i] / ((frame->ten_bit ? 2 : 1) << i) : 0;
            glPixelStorei(GL_UNPACK_ROW_LENGTH, stride);
            glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, w >> i, h >> i, format, type, pixels);
        }
        glPixelStorei(GL_UNPACK_ROW_LENGTH, 0);
        glPixelStorei(GL_UNPACK_ALIGNMENT, 4);
        glActiveTexture(GL_TEXTURE0);
        uploaded = frame;
        allocation = QSize(w, h);
        deep = frame->ten_bit;
        return glGetError() == GL_NO_ERROR;
    }

    void paintGL() override {
        if (problem) return;
        if (pending.frame) visible = std::exchange(pending, {});
        glClearColor(0, 0, 0, 1);
        glClear(GL_COLOR_BUFFER_BIT);
        if (!visible.frame) return;
        const auto& frame = *visible.frame;
        const int w = (frame.width + 1) & ~1;
        const int h = (frame.height + 1) & ~1;
        const auto& s = visible.placement.source;
        const auto& t = visible.placement.target;
        if (t[2] <= 0 || t[3] <= 0) return;
        if (!program->bind() || !bind_planes(visible.frame, w, h)) {
            problem = QStringLiteral("OpenGL video upload failed");
            return;
        }
        glViewport(t[0], qRound(height() * devicePixelRatioF()) - t[1] - t[3], t[2], t[3]);
        const float dx = 1.f / static_cast<float>(w);
        const float dy = 1.f / static_cast<float>(h);
        const float sx = static_cast<float>(s[2]) / static_cast<float>(t[2]);
        const float sy = static_cast<float>(s[3]) / static_cast<float>(t[3]);
        program->setUniformValue("luma", 0);
        program->setUniformValue("chroma", 1);
        glUniform4f(program->uniformLocation("crop"), static_cast<float>(s[0]) * dx, static_cast<float>(s[1]) * dy,
                    static_cast<float>(s[2]) * dx, static_cast<float>(s[3]) * dy);
        glUniform4fv(program->uniformLocation("rows"), 3, rows_for(frame).data());
        glUniform1fv(program->uniformLocation("shade"), 16, visible.shading.data());
        glUniform2f(program->uniformLocation("footprint"), sx * dx, sy * dy);
        glUniform2i(program->uniformLocation("taps"), std::clamp(qCeil(sx), 1, 8), std::clamp(qCeil(sy), 1, 8));
        glBindVertexArray(array);
        glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);
        if (external) dma->submitted();
        glBindVertexArray(0);
        program->release();
        if (glGetError() != GL_NO_ERROR) problem = QStringLiteral("OpenGL video presentation failed");
    }
};

NativePresentation::NativePresentation(std::shared_ptr<NativeDevice> device, QWidget& host, bool hdr_display)
    : state_(new PresentationState(host, std::move(device))) {
    state_->display_aware = hdr_display;
}

NativePresentation::~NativePresentation() = default;
const char* NativePresentation::backend() { return "OpenGL"; }
const char* NativePresentation::module() { return "Qt OpenGL"; }
QString NativePresentation::name() const {
    if (!state_->vulkan_visible) return QString::fromLatin1(backend());
    return state_->hdr_signal ? QStringLiteral("Vulkan HDR10") : QStringLiteral("Vulkan");
}
void NativePresentation::describe(playback::Native& status, bool source) const {
    status.presenter = name();
    status.software_output = !state_->vulkan_visible && !state_->software.isEmpty();
    if (status.software_output) status.presenter += QStringLiteral(" / ") + state_->software;
    auto& active = source ? status.source : status.test;
    if (!state_->vulkan_visible && active && active->memory == QStringLiteral("VA-API"))
        active->memory = state_->external ? QStringLiteral("DMA-BUF / EGL") : QStringLiteral("VA-API");
    if (!state_->vulkan_visible && active && active->memory == QStringLiteral("Vulkan"))
        active->memory = QStringLiteral("Vulkan / OpenGL upload");
    // During a seek the previous surface can still cover the new
    // selection. Do not describe the new decoder as already presenting.
    if (state_->vulkan_visible && !status.locked) {
        if (status.source) status.source->shading = NativeShading::none;
        if (status.test) status.test->shading = NativeShading::none;
    } else if (state_->vulkan_visible) {
        auto& current = source ? status.source : status.test;
        if (current) {
            switch (state_->output->input()) {
            case VulkanOutput::Input::vulkan: current->memory = QStringLiteral("Vulkan images"); break;
            case VulkanOutput::Input::upload: current->memory = QStringLiteral("Vulkan upload"); break;
            case VulkanOutput::Input::cuda: current->memory = QStringLiteral("CUDA / Vulkan"); break;
            case VulkanOutput::Input::dma: current->memory = QStringLiteral("DMA-BUF / Vulkan"); break;
            }
            if (state_->hdr_signal) current->shading = NativeShading::hdr;
            else if (current->shading == NativeShading::hdr) current->shading = NativeShading::sdr;
        }
        auto& hidden = source ? status.test : status.source;
        if (hidden) hidden->shading = NativeShading::none;
    }
}

void NativePresentation::prepare() {}
std::optional<QString> NativePresentation::unavailable() { return std::nullopt; }

void NativePresentation::present(NativeFramePtr frame, const Placement& placement,
                                 const std::optional<std::array<float, 16>>& shading) {
    // Embedding a native window can synchronously repaint the GL widget,
    // which consumes pending. Keep this picture local until negotiation ends.
    PresentationState::Picture picture{std::move(frame), placement, shading.value_or(std::array<float, 16>{})};
    state_->pending = {};
    state_->vulkan_visible = state_->present_vulkan(picture);
    state_->advertise(state_->cuda || state_->vulkan_visible, state_->dma || state_->vulkan_visible);
    if (state_->vulkan_visible) {
        state_->visible = {};
    } else {
        state_->pending = std::move(picture);
        state_->update();
    }
}

void NativePresentation::discard_pending() { state_->pending = {}; }

std::optional<QString> NativePresentation::error() const {
    if (state_->isVisible() && !state_->isValid()) return QStringLiteral("OpenGL context unavailable");
    return state_->problem;
}

}  // namespace vml::app
