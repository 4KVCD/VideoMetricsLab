#include "native_d3d11_scaler.h"

#include <algorithm>
#include <stdexcept>
#include <utility>

namespace vml::app {

using Microsoft::WRL::ComPtr;

UploadTextures::UploadTextures(ComPtr<ID3D11Device> device, UINT bind) : device_(std::move(device)), bind_(bind) {}

std::shared_ptr<ID3D11Texture2D> UploadTextures::take(int width, int height, DXGI_FORMAT format) {
    ComPtr<ID3D11Texture2D> texture;
    {
        const std::lock_guard lock(mutex_);
        if (width != width_ || height != height_ || format != format_) {
            spare_.clear();
            width_ = width;
            height_ = height;
            format_ = format;
        }
        if (!spare_.empty()) {
            texture = std::move(spare_.back());
            spare_.pop_back();
        }
    }
    if (!texture) {
        D3D11_TEXTURE2D_DESC description{};
        description.Width = static_cast<UINT>(width);
        description.Height = static_cast<UINT>(height);
        description.MipLevels = 1;
        description.ArraySize = 1;
        description.Format = format;
        description.SampleDesc.Count = 1;
        description.Usage = D3D11_USAGE_DEFAULT;
        description.BindFlags = bind_;
        if (FAILED(device_->CreateTexture2D(&description, nullptr, &texture))) {
            return nullptr;
        }
    }
    ID3D11Texture2D* raw = texture.Detach();
    return {raw, [owner = shared_from_this(), width, height, format](ID3D11Texture2D* given) {
                owner->give_back(given, width, height, format);
            }};
}

void UploadTextures::give_back(ID3D11Texture2D* texture, int width, int height, DXGI_FORMAT format) {
    ComPtr<ID3D11Texture2D> owned;
    owned.Attach(texture);
    const std::lock_guard lock(mutex_);
    if (width == width_ && height == height_ && format == format_) {
        spare_.push_back(std::move(owned));
    }
}

Downscaler::Downscaler(ID3D11Device* device, ID3D11DeviceContext* context, Size picture, RECT crop, Size output,
                       DXGI_FORMAT format)
    : context_(context), picture_(picture), crop_(crop), output_(output), format_(format) {
    // Align copy box to even NV12/P010 coordinates within `picture`.
    box_ = D3D11_BOX{static_cast<UINT>(std::max(0L, crop.left) & ~1L),
                     static_cast<UINT>(std::max(0L, crop.top) & ~1L),
                     0,
                     static_cast<UINT>(std::min<long>(picture.first, (crop.right + 1) & ~1L)),
                     static_cast<UINT>(std::min<long>(picture.second, (crop.bottom + 1) & ~1L)),
                     1};
    if (box_.right <= box_.left || box_.bottom <= box_.top) {
        throw std::runtime_error("an empty crop");
    }
    // Crop rect relative to the copied intermediate texture.
    source_ = RECT{crop.left - static_cast<LONG>(box_.left), crop.top - static_cast<LONG>(box_.top),
                   crop.right - static_cast<LONG>(box_.left), crop.bottom - static_cast<LONG>(box_.top)};
    if (FAILED(device->QueryInterface(IID_PPV_ARGS(&video_device_))) ||
        FAILED(context->QueryInterface(IID_PPV_ARGS(&video_context_)))) {
        throw std::runtime_error("no Direct3D 11 video processing");
    }
    D3D11_VIDEO_PROCESSOR_CONTENT_DESC content{};
    content.InputFrameFormat = D3D11_VIDEO_FRAME_FORMAT_PROGRESSIVE;
    content.InputWidth = box_.right - box_.left;
    content.InputHeight = box_.bottom - box_.top;
    content.OutputWidth = static_cast<UINT>(output.first);
    content.OutputHeight = static_cast<UINT>(output.second);
    content.InputFrameRate = {1, 1};
    content.OutputFrameRate = {1, 1};
    content.Usage = D3D11_VIDEO_USAGE_PLAYBACK_NORMAL;
    if (FAILED(video_device_->CreateVideoProcessorEnumerator(&content, &enumerator_)) ||
        FAILED(video_device_->CreateVideoProcessor(enumerator_.Get(), 0, &processor_))) {
        throw std::runtime_error("no Direct3D 11 video processor for this scaling");
    }
    outputs_ = std::make_shared<UploadTextures>(ComPtr<ID3D11Device>(device),
                                                D3D11_BIND_RENDER_TARGET | D3D11_BIND_SHADER_RESOURCE);
    inputs_ = std::make_shared<UploadTextures>(ComPtr<ID3D11Device>(device),
                                               D3D11_BIND_RENDER_TARGET | D3D11_BIND_SHADER_RESOURCE);
}

bool Downscaler::fits(Size picture, RECT crop, DXGI_FORMAT format) const {
    return picture == picture_ && format == format_ && crop.left == crop_.left && crop.top == crop_.top &&
           crop.right == crop_.right && crop.bottom == crop_.bottom;
}

std::shared_ptr<ID3D11Texture2D> Downscaler::scale(ID3D11Texture2D* texture, unsigned subresource) {
    std::shared_ptr<ID3D11Texture2D> output = outputs_->take(output_.first, output_.second, format_);
    if (!output) {
        return nullptr;
    }
    D3D11_TEXTURE2D_DESC description{};
    texture->GetDesc(&description);
    std::shared_ptr<ID3D11Texture2D> copy;
    if (box_.left != 0 || box_.top != 0 || description.Width != box_.right || description.Height != box_.bottom ||
        (description.BindFlags & (D3D11_BIND_DECODER | D3D11_BIND_RENDER_TARGET)) == 0) {
        copy = inputs_->take(static_cast<int>(box_.right - box_.left), static_cast<int>(box_.bottom - box_.top),
                             format_);
        if (!copy) {
            return nullptr;
        }
        context_->CopySubresourceRegion(copy.get(), 0, 0, 0, 0, texture, subresource, &box_);
        texture = copy.get();
        subresource = 0;
    }
    D3D11_VIDEO_PROCESSOR_INPUT_VIEW_DESC input_view{};
    input_view.ViewDimension = D3D11_VPIV_DIMENSION_TEXTURE2D;
    input_view.Texture2D.ArraySlice = subresource;
    D3D11_VIDEO_PROCESSOR_OUTPUT_VIEW_DESC output_view{};
    output_view.ViewDimension = D3D11_VPOV_DIMENSION_TEXTURE2D;
    ComPtr<ID3D11VideoProcessorInputView> input;
    ComPtr<ID3D11VideoProcessorOutputView> target;
    if (FAILED(video_device_->CreateVideoProcessorInputView(texture, enumerator_.Get(), &input_view, &input)) ||
        FAILED(video_device_->CreateVideoProcessorOutputView(output.get(), enumerator_.Get(), &output_view,
                                                              &target))) {
        return nullptr;
    }
    const RECT whole{0, 0, output_.first, output_.second};
    video_context_->VideoProcessorSetStreamFrameFormat(processor_.Get(), 0, D3D11_VIDEO_FRAME_FORMAT_PROGRESSIVE);
    video_context_->VideoProcessorSetStreamAutoProcessingMode(processor_.Get(), 0, FALSE);
    video_context_->VideoProcessorSetStreamSourceRect(processor_.Get(), 0, TRUE, &source_);
    video_context_->VideoProcessorSetStreamDestRect(processor_.Get(), 0, TRUE, &whole);
    video_context_->VideoProcessorSetOutputTargetRect(processor_.Get(), TRUE, &whole);
    D3D11_VIDEO_PROCESSOR_STREAM stream{};
    stream.Enable = TRUE;
    stream.pInputSurface = input.Get();
    if (FAILED(video_context_->VideoProcessorBlt(processor_.Get(), target.Get(), 0, 1, &stream))) {
        return nullptr;
    }
    return output;
}

bool ensure_texture(ID3D11Device* device, ComPtr<ID3D11Texture2D>& texture, UINT width, UINT height, DXGI_FORMAT format,
                    D3D11_USAGE usage, UINT bind, UINT cpu_access) {
    if (texture) {
        D3D11_TEXTURE2D_DESC existing{};
        texture->GetDesc(&existing);
        if (existing.Width == width && existing.Height == height && existing.Format == format) {
            return true;
        }
    }
    D3D11_TEXTURE2D_DESC description{};
    description.Width = width;
    description.Height = height;
    description.MipLevels = 1;
    description.ArraySize = 1;
    description.Format = format;
    description.SampleDesc.Count = 1;
    description.Usage = usage;
    description.BindFlags = bind;
    description.CPUAccessFlags = cpu_access;
    texture.Reset();
    return SUCCEEDED(device->CreateTexture2D(&description, nullptr, &texture));
}

}  // namespace vml::app
