#pragma once

#include <QOpenGLFunctions_3_3_Core>
#include <deque>
#include <memory>

#include "dma_linux.h"

namespace vml::app {

// Owned by the GL widget. Destroyed with its context current.
class DmaTextures {
public:
    static std::unique_ptr<DmaTextures> open(QOpenGLFunctions_3_3_Core& gl);
    ~DmaTextures();
    DmaTextures(const DmaTextures&) = delete;
    DmaTextures& operator=(const DmaTextures&) = delete;
    bool bind(const AVFrame& frame, bool deep);
    void submitted();

private:
    DmaTextures(QOpenGLFunctions_3_3_Core& gl, bool modifiers) : gl_(gl), modifiers_(modifiers) {}
    QOpenGLFunctions_3_3_Core& gl_;
    const bool modifiers_;
    struct Pair {
        DmaPicture picture;
        GLuint textures[2]{};
        GLsync fence{};
    };
    void retire(bool all);

    std::deque<Pair> queue_;
};

}  // namespace vml::app
