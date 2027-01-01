#include "dma_textures_linux.h"

#include <EGL/egl.h>
#include <EGL/eglext.h>
#include <libdrm/drm_fourcc.h>
#include <QByteArray>
#include <QOpenGLContext>

namespace vml::app {

DmaTextures::~DmaTextures() { retire(true); }

void DmaTextures::retire(bool all) {
    while (!queue_.empty()) {
        auto& oldest = queue_.front();
        if (oldest.fence) {
            const auto status = gl_.glClientWaitSync(oldest.fence, 0, 0);
            if (status == GL_TIMEOUT_EXPIRED && !all && queue_.size() < 2) break;
            if (status == GL_TIMEOUT_EXPIRED || status == GL_WAIT_FAILED) gl_.glFinish();
            gl_.glDeleteSync(oldest.fence);
        }
        gl_.glDeleteTextures(2, oldest.textures);
        queue_.pop_front();
    }
}

std::unique_ptr<DmaTextures> DmaTextures::open(QOpenGLFunctions_3_3_Core& gl) {
    const auto display = eglGetCurrentDisplay();
    auto* context = QOpenGLContext::currentContext();
    if (!context || display == EGL_NO_DISPLAY || !context->hasExtension("GL_OES_EGL_image")) return {};
    const auto extensions = QByteArray(eglQueryString(display, EGL_EXTENSIONS)).split(' ');
    if (!extensions.contains("EGL_EXT_image_dma_buf_import")) return {};
    return std::unique_ptr<DmaTextures>(new DmaTextures(gl, extensions.contains("EGL_EXT_image_dma_buf_import_modifiers")));
}

bool DmaTextures::bind(const AVFrame& frame, bool deep) {
    retire(false);
    const auto display = eglGetCurrentDisplay();
    if (display == EGL_NO_DISPLAY) return false;
    const auto create = reinterpret_cast<PFNEGLCREATEIMAGEKHRPROC>(eglGetProcAddress("eglCreateImageKHR"));
    const auto destroy = reinterpret_cast<PFNEGLDESTROYIMAGEKHRPROC>(eglGetProcAddress("eglDestroyImageKHR"));
    using Target = void (*)(GLenum, EGLImageKHR);
    const auto target = reinterpret_cast<Target>(eglGetProcAddress("glEGLImageTargetTexture2DOES"));
    if (!create || !destroy || !target) return false;
    auto mapped = map_va_picture(frame, deep);
    if (!mapped) return false;
    auto& pair = queue_.emplace_back();
    pair.picture = std::move(*mapped);
    gl_.glGenTextures(2, pair.textures);
    for (int i = 0; i < 2; ++i) {
        const auto& p = pair.picture.planes[i];
        EGLint attrs[] = {EGL_WIDTH, p.width, EGL_HEIGHT, p.height, EGL_LINUX_DRM_FOURCC_EXT, EGLint(p.format),
                          EGL_DMA_BUF_PLANE0_FD_EXT, p.fd, EGL_DMA_BUF_PLANE0_OFFSET_EXT, p.offset,
                          EGL_DMA_BUF_PLANE0_PITCH_EXT, p.pitch, EGL_DMA_BUF_PLANE0_MODIFIER_LO_EXT, EGLint(p.modifier),
                          EGL_DMA_BUF_PLANE0_MODIFIER_HI_EXT, EGLint(p.modifier >> 32), EGL_NONE};
        if (p.modifier == DRM_FORMAT_MOD_INVALID || (!modifiers_ && p.modifier == DRM_FORMAT_MOD_LINEAR))
            attrs[12] = EGL_NONE;
        else if (!modifiers_) break;
        auto image = create(display, EGL_NO_CONTEXT, EGL_LINUX_DMA_BUF_EXT, nullptr, attrs);
        if (image == EGL_NO_IMAGE_KHR) break;
        gl_.glActiveTexture(i ? GL_TEXTURE1 : GL_TEXTURE0);
        gl_.glBindTexture(GL_TEXTURE_2D, pair.textures[i]);
        target(GL_TEXTURE_2D, image);
        destroy(display, image);
        gl_.glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
        gl_.glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
        gl_.glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
        gl_.glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
        gl_.glActiveTexture(GL_TEXTURE0);
        if (gl_.glGetError() != GL_NO_ERROR) break;
        if (i == 1) return true;
    }
    gl_.glDeleteTextures(2, pair.textures);
    queue_.pop_back();
    return false;
}

void DmaTextures::submitted() {
    auto& pair = queue_.back();
    pair.fence = gl_.glFenceSync(GL_SYNC_GPU_COMMANDS_COMPLETE, 0);
    if (!pair.fence) gl_.glFinish();
}

}  // namespace vml::app
