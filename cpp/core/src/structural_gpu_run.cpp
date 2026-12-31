// Per-frame uploads, Vulkan queue submissions, and CPU partial reductions for StructuralGpu.
#include "structural_gpu_state.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <exception>
#include <stdexcept>

namespace vml {

using structural_gpu_parts::check;

std::optional<StructuralScores> StructuralGpu::State::push(const void* source, const void* test) {
    auto* dest = uploads.mapped ? static_cast<U*>(uploads.mapped) + slot * 2ull * pitch
                                : static_cast<U*>(slot ? alternate.mapped : buffers[0].mapped);
    const size_t n = (options.gray16 ? 2ull : 6ull) * w * h;
    if (policy.concurrent) {
        const size_t part = policy.wide ? n / 2 : n;
        if (policy.wide) {
            lanes[1].copy(reinterpret_cast<char*>(dest) + part, static_cast<const char*>(source) + part, n - part);
            lanes[2].copy(reinterpret_cast<char*>(dest + pitch) + part, static_cast<const char*>(test) + part,
                          n - part);
        }
        lanes[0].copy(dest + pitch, test, part);
        std::memcpy(dest, source, part);
        for (U i = 0; i < (policy.wide ? 3u : 1u); ++i)
            lanes[i].copied.acquire();
    } else {
        std::memcpy(dest, source, n);
        std::memcpy(dest + pitch, test, n);
    }
    return submit_pair();
}

std::optional<StructuralScores> StructuralGpu::State::push_planes(int a, int b) {
    if (recording.valid())
        recording.get();
    if (flight.shared()) {
        slot = flight.shared_slot(a, b);
        return submit_pair();
    }
    // Both copies must finish before the caller returns decoder slots.
    auto& buffer = slot ? alternate : buffers[0];
    const std::size_t offset = 4ull * pitch;
    if (external) {
        const auto copy = [&](GpuFrameStream& stream, StructuralInput input, int picture, std::uint64_t base) {
            const std::int64_t stride = static_cast<std::int64_t>(w) * (input.depth == 10 ? 2 : 1);
            const auto plane = static_cast<std::uint64_t>(stride) * h;
            if (options.luma_only())
                stream.copy_luma(picture, base, stride);
            else
                stream.copy_planes(picture, {base, base + plane, base + plane + plane / 4},
                                   {stride, stride / 2, stride / 2});
        };
        copy(*flight.source, first, a, buffer.address);
        copy(*flight.test, second, b, buffer.address + offset);
    } else {
        auto* dst = static_cast<std::uint8_t*>(buffer.mapped);
        download_lane.run(flight.test, b, dst + offset, buffer.size - offset);
        std::exception_ptr firstErr;
        try {
            flight.source->download(a, {dst, offset});
        } catch (...) {
            firstErr = std::current_exception();
        }
        download_lane.done.acquire();
        if (firstErr)
            std::rethrow_exception(firstErr);
        if (download_lane.failure)
            std::rethrow_exception(download_lane.failure);
    }
    return submit_pair();
}

std::optional<StructuralScores> StructuralGpu::State::push_yuv(const StructuralYuv& a, const StructuralYuv& b) {
    if (recording.valid())
        recording.get();
    if (external)
        throw std::logic_error("External GPU workspace cannot accept host YUV planes");
    auto& buffer = slot ? alternate : buffers[0];
    const auto copy_side = [&](const StructuralYuv& src, std::uint8_t* dst, StructuralInput input) {
        const std::size_t elem = input.depth == 10 ? 2 : 1;
        const std::size_t y_row = static_cast<std::size_t>(w) * elem;
        for (U r = 0; r < h; ++r) {
            std::memcpy(dst + static_cast<std::size_t>(r) * y_row,
                        src.data[0] + static_cast<std::ptrdiff_t>(r) * src.pitch[0], y_row);
        }
        if (!options.luma_only()) {
            const U cw = w / 2, ch = h / 2;
            const std::size_t c_row = static_cast<std::size_t>(cw) * elem;
            std::uint8_t* u_dst = dst + y_row * h;
            std::uint8_t* v_dst = u_dst + c_row * ch;
            for (U r = 0; r < ch; ++r) {
                std::memcpy(u_dst + static_cast<std::size_t>(r) * c_row,
                            src.data[1] + static_cast<std::ptrdiff_t>(r) * src.pitch[1], c_row);
                std::memcpy(v_dst + static_cast<std::size_t>(r) * c_row,
                            src.data[2] + static_cast<std::ptrdiff_t>(r) * src.pitch[2], c_row);
            }
        }
    };
    auto* dst = static_cast<std::uint8_t*>(buffer.mapped);
    copy_side(a, dst, first);
    copy_side(b, dst + 4ull * pitch, second);
    return submit_pair();
}

std::optional<StructuralScores> StructuralGpu::State::submit_pair() {
    VkSubmitInfo submit{};
    submit.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    submit.commandBufferCount = 1;
    // The other input slot may transfer while the previous compute is
    // still in flight. Double-buffered partials let the next submission
    // start immediately while the CPU reduces the previous slot's totals.
    if (transfers[slot]) {
        submit.pCommandBuffers = &transfers[slot];
        check(QueueSubmit(queue, 1, &submit, VK_NULL_HANDLE));
    }
    const auto previous = complete_submission();
    submit.pCommandBuffers = &commands[slot];
    flight.submit(slot, [&] {
        check(ResetFences(device, 1, &fence));
        check(QueueSubmit(queue, 1, &submit, fence));
    });
    if (!policy.pipeline)
        return drain();
    slot ^= 1;
    return previous ? std::optional<StructuralScores>(reduce_partials(*previous)) : std::nullopt;
}

StructuralScores StructuralGpu::State::reduce_partials(U resultSlot) {
    const float* base = static_cast<const float*>(resultSlot && partial_alt.mapped ? partial_alt.mapped
                                                                                    : buffers[3].mapped);
    const auto total = [&](Slice s, U component) {
        const float* values = base + 4 * s.at + component;
        double sum = 0;
        for (U i = 0; i < s.n; ++i)
            sum += values[4 * i];
        if (!std::isfinite(sum))
            throw std::runtime_error("Invalid structural Vulkan result");
        return sum;
    };
    StructuralScores result;
    if (options.three) {
        double weight = 0;
        double counts[3]{};
        double sums[3]{};
        const float* data = base + 4 * regions.at;
        if (packed) {
            // One tile contains at most 256 windows. Two nine-bit
            // counters add exactly, including on partially filled tiles.
            for (U j = 0; j < regions.n; ++j) {
                const float* p = data + 4 * j;
                sums[0] += p[0];
                sums[1] += p[1];
                sums[2] += p[2];
                const float n = p[3];
                if (!(n >= 0 && n <= 131072))
                    throw std::runtime_error("Invalid structural region counts");
                counts[0] += static_cast<U>(n) & 511u;
                counts[1] += static_cast<U>(n) >> 9;
            }
            counts[2] = double(w - 10) * (h - 10) - counts[0] - counts[1];
        } else {
            const float* cdata = data + 4 * regions.n;
            for (U j = 0; j < regions.n; ++j) {
                const float* p = data + 4 * j;
                const float* cp = cdata + 4 * j;
                sums[0] += p[0];
                sums[1] += p[1];
                sums[2] += p[2];
                counts[0] += cp[0];
                counts[1] += cp[1];
                counts[2] += cp[2];
            }
        }
        for (U c = 0; c < 3; ++c) {
            if (!std::isfinite(sums[c]) || !std::isfinite(counts[c]))
                throw std::runtime_error("Invalid structural Vulkan result");
            if (counts[c] > 0) {
                const double factor = c == 0 ? 2. : 1.;
                result.three += factor * sums[c] / counts[c];
                weight += factor;
            }
        }
        if (!weight)
            throw std::runtime_error("Empty structural Vulkan result");
        result.three /= weight;
    }
    if (options.psnr) {
        const double sum = total(error, 0);
        result.psnr = sum == 0 ? 120 : std::min(120., 10 * std::log10(65536. * w * h / sum));
    }
    double level0Cs = 0;
    if (options.ssim && options.multi) {
        const float* data = base + 4 * levels[0].at;
        double ssimSum = 0;
        for (U j = 0; j < levels[0].n; ++j) {
            ssimSum += data[4 * j];
            level0Cs += data[4 * j + 1];
        }
        if (!std::isfinite(ssimSum) || !std::isfinite(level0Cs))
            throw std::runtime_error("Invalid structural Vulkan result");
        result.ssim = ssimSum / ((w - 10) * (h - 10));
    } else if (options.ssim) {
        result.ssim = total(levels[0], 0) / ((w - 10) * (h - 10));
    }
    if (options.multi) {
        constexpr double exponents[] = {.0448, .2856, .3001, .2363, .1333};
        result.multi = 1;
        for (U i = 0; i < 5; ++i) {
            const double sum = (i == 0 && options.ssim) ? level0Cs : total(levels[i], i == 4 ? 0 : 1);
            const double mean = sum / (((w >> i) - 10) * ((h >> i) - 10));
            result.multi *= std::pow(std::max(0., mean), exponents[i]);
        }
    }
    return result;
}

std::optional<unsigned> StructuralGpu::State::complete_submission() {
    return flight.complete([&] { check(WaitForFences(device, 1, &fence, VK_TRUE, UINT64_MAX)); });
}

std::optional<StructuralScores> StructuralGpu::State::drain() {
    const auto done = complete_submission();
    return done ? std::optional<StructuralScores>(reduce_partials(*done)) : std::nullopt;
}

std::optional<StructuralScores> StructuralGpu::push(const void* source, const void* test) {
    if (state_->first.depth)
        throw std::logic_error("Expected decoder slots");
    return state_->push(source, test);
}

std::optional<StructuralScores> StructuralGpu::push_planes(int a, int b) {
    if (!state_->flight.test)
        throw std::logic_error("No decoder input");
    return state_->push_planes(a, b);
}

std::optional<StructuralScores> StructuralGpu::push_yuv(const StructuralYuv& a, const StructuralYuv& b) {
    if (!state_->first.depth)
        throw std::logic_error("Expected YUV structural workspace");
    return state_->push_yuv(a, b);
}

std::optional<StructuralScores> StructuralGpu::drain() { return state_->drain(); }

StructuralScores StructuralGpu::score(const void* source, const void* test) {
    if (state_->flight)
        throw std::logic_error("Drain structural scoring before synchronous use");
    auto immediate = push(source, test);
    return immediate ? *immediate : drain().value();
}

}  // namespace vml
