#include "structural_beside.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <map>
#include <stdexcept>
#include <utility>

#include "vml/app_log.h"
#include "vml/build_info.h"
#include "vml/colour.h"
#include "vml/geometry.h"
#include "vml/gpu_vmaf.h"
#include "vml/metrics.h"
#include "vml/platform/system.h"
#include "vml/score_identity.h"

namespace vml {

namespace {

const app_log::Logger logger("vml.structural_beside");

bool eligible_video(const VideoInfo& info, const VideoColour& colour, const std::optional<CropBox>& crop, int width,
                    int height) {
    return content_size(info, crop) == std::pair{width, height} && !info.marked_interlaced() && !info.resample_via &&
           (info.pix_fmt == "yuv420p" || info.pix_fmt == "yuv420p10le") &&
           (info.chroma_location == "left" || info.chroma_location == "center" || info.chroma_location.empty() ||
            info.chroma_location == "unspecified") &&
           (colour.matrix == 9 || colour.matrix == 1 || colour.matrix == 5 || colour.matrix == 6);
}

}  // namespace

StructuralBeside::StructuralBeside(StructuralWork& work, const PairRequest& pair, GpuFrameStream& source,
                                   GpuFrameStream& test, bool in_memory)
    : work_(work),
      source_(&source),
      test_(&test),
      width_(pair.size.first),
      height_(pair.size.second),
      bit_depth_(pair.bit_depth),
      step_(std::max(1, pair.n_subsample)),
      fps_(pair.source.fps),
      range_(pair.range),
      in_memory_(in_memory) {
    try {
        open(pair, source, test, in_memory);
    } catch (const std::exception& error) {
        fail(error.what());
    }
}

StructuralBeside::~StructuralBeside() {
    stop_workers();
    for (CpuSlot& slot : slots_) {
        if (slot.pinned_a && source_ != nullptr) {
            source_->unpin(slot.a.data());
            slot.pinned_a = false;
        }
        if (slot.pinned_b && test_ != nullptr) {
            test_->unpin(slot.b.data());
            slot.pinned_b = false;
        }
    }
}

void StructuralBeside::open(const PairRequest& pair, GpuFrameStream& source, GpuFrameStream& test, bool in_memory) {
    if (work_.keys.empty()) {
        return;
    }
    if (bit_depth_ > 10) {
        throw std::runtime_error("structural metrics share native decoding up to 10 bits");
    }
    if (pair.source.pix_fmt != pair.distorted.pix_fmt) {
        throw std::runtime_error("mixed bit-depth structural metrics use their own native pass");
    }
    if (pair.range.start > 0 && step_ > 1) {
        throw std::runtime_error("ranged subsampled structural metrics use their own pass");
    }
    if (width_ % 8 != 0 || height_ % 2 != 0 || height_ < 16) {
        throw std::runtime_error("picture dimensions require FFmpeg structural path");
    }
    const auto [source_read, distorted_read] = with_shared_colours(pair.source, pair.distorted);
    const std::optional<VideoColour> source_colour = colour_of(source_read);
    const std::optional<VideoColour> distorted_colour = colour_of(distorted_read);
    if (!source_colour || !distorted_colour) {
        throw std::runtime_error("unsupported color tags for structural metrics");
    }
    if (!eligible_video(pair.source, *source_colour, pair.source_crop, width_, height_) ||
        !eligible_video(pair.distorted, *distorted_colour, pair.distorted_crop, width_, height_)) {
        throw std::runtime_error("video format requires standalone structural pass");
    }
    const auto has = [&](std::string_view key) {
        return std::ranges::find(work_.keys, key) != work_.keys.end();
    };
    const bool any_hdr = has("hdr_psnr") || has("hdr_ssim") || has("hdr_ms_ssim");
    if (any_hdr && (source_colour->transfer != 16 || distorted_colour->transfer != 16 ||
                    source_colour->primaries != distorted_colour->primaries ||
                    (source_colour->primaries != 9 && source_colour->primaries != 12 &&
                     source_colour->primaries != 1))) {
        throw std::runtime_error("PU21 requires two PQ videos with matching BT.2020, P3-D65 or BT.709 primaries.");
    }

    config_ = StructuralOptions{has("3ssim"),           has("hdr_psnr"),         has("hdr_ssim"),
                                has("hdr_ms_ssim"),     source_colour->primaries, source_colour->matrix,
                                distorted_colour->matrix};
    const bool wide = bit_depth_ > 8;
    const std::size_t y_bytes = static_cast<std::size_t>(width_) * static_cast<std::size_t>(height_) * (wide ? 2u : 1u);
    // When downloading directly from a shared stream, size for full 4:2:0 because a sibling
    // scorer (e.g. Vship or chroma PSNR) may have requested chroma planes on the same stream.
    frame_bytes_ = (in_memory && config_.luma_only()) ? y_bytes : y_bytes + y_bytes / 2u;

    layout_[0].wide = wide;
    layout_[0].full = source_colour->full_range;
    layout_[0].matrix = source_colour->matrix;
    layout_[1].wide = wide;
    layout_[1].full = distorted_colour->full_range;
    layout_[1].matrix = distorted_colour->matrix;
    const auto stride = static_cast<std::ptrdiff_t>(static_cast<std::size_t>(width_) * (wide ? 2u : 1u));
    layout_[0].pitch = {stride, stride / 2, stride / 2};
    layout_[1].pitch = {stride, stride / 2, stride / 2};

    if (work_.on_gpu) {
        const unsigned depth = wide ? 10u : 8u;
        const bool resident = !in_memory && source.copies_planes() && test.copies_planes() &&
                              source.shares_gpu_memory_with(test);
        gpu_ = std::make_unique<StructuralGpu>(-1, static_cast<unsigned>(width_), static_cast<unsigned>(height_),
                                               config_, StructuralUpload::direct, false, StructuralKernel::automatic,
                                               StructuralInput{resident, depth, source_colour->full_range},
                                               StructuralInput{resident, depth, distorted_colour->full_range});
        if (!in_memory) {
            gpu_->bind(source, test, false);
        }
        logger.info(metric_labels(work_.keys, ", ") + " beside pass on the GPU: " + gpu_->name());
    } else {
        const std::size_t cores = platform::logical_cores();
        std::size_t workers = std::clamp<std::size_t>(cores > 2u ? cores - 2u : 2u, 2u, 16u);
        // Cap ring RAM at ~1 GB (full worker overlap at 4K, bounded at 8K).
        constexpr std::size_t ring_budget_bytes = 1024u * 1024u * 1024u;
        const std::size_t pair_bytes = std::max<std::size_t>(1u, frame_bytes_ * 2u);
        const std::size_t max_ring = std::max<std::size_t>(4u, ring_budget_bytes / pair_bytes);
        const std::size_t ring = std::min(workers + 2u, max_ring);
        workers = std::min(workers, ring > 2u ? ring - 2u : ring);
        slots_.resize(ring);
        for (std::size_t i = 0; i < ring; ++i) {
            slots_[i].a.resize(frame_bytes_);
            slots_[i].b.resize(frame_bytes_);
            if (!in_memory && !source.gives_planes()) {
                slots_[i].pinned_a = source.pin(slots_[i].a.data(), frame_bytes_);
            }
            if (!in_memory && !test.gives_planes()) {
                slots_[i].pinned_b = test.pin(slots_[i].b.data(), frame_bytes_);
            }
            free_slots_.put(static_cast<int>(i));
        }
        for (std::size_t i = 0; i < workers; ++i) {
            workers_.emplace_back([this] { worker_loop(); });
        }
        logger.info(metric_labels(work_.keys, ", ") + " beside pass on the CPU (" + structural_target() + ", " +
                    std::to_string(workers) + " workers)");
    }
    active_ = true;
}

void StructuralBeside::fail(const std::string& why) {
    active_ = false;
    stop_workers();
    gpu_.reset();
    if (work_.output.failures.empty()) {
        for (const std::string& key : work_.keys) {
            work_.output.failures.emplace_back(key, why);
        }
    }
}

void StructuralBeside::stop_workers() {
    for (std::size_t i = 0; i < workers_.size(); ++i) {
        jobs_.put(CpuJob{-1, -1});
    }
    workers_.clear();
}

void StructuralBeside::record_score(long long index, const StructuralScores& scores) {
    std::vector<double> values;
    values.reserve(work_.keys.size());
    for (const std::string& key : work_.keys) {
        values.push_back(key == "3ssim"      ? scores.three
                         : key == "hdr_psnr" ? scores.psnr
                         : key == "hdr_ssim" ? scores.ssim
                                             : scores.multi);
    }
    const std::lock_guard lock(results_mutex_);
    const auto at = static_cast<std::size_t>(index);
    if (by_pair_.size() <= at) {
        by_pair_.resize(at + 1);
    }
    by_pair_[at] = std::move(values);
}

void StructuralBeside::pack_planes(const FramePlanes& planes, std::uint8_t* dst) const {
    const std::size_t elem = bit_depth_ > 8 ? 2u : 1u;
    const std::size_t y_row = static_cast<std::size_t>(width_) * elem;
    for (int r = 0; r < height_; ++r) {
        std::memcpy(dst + static_cast<std::size_t>(r) * y_row,
                    planes[0].data + static_cast<std::ptrdiff_t>(r) * planes[0].stride, y_row);
    }
    if (!config_.luma_only()) {
        const int cw = width_ / 2, ch = height_ / 2;
        const std::size_t c_row = static_cast<std::size_t>(cw) * elem;
        std::uint8_t* u_dst = dst + y_row * static_cast<std::size_t>(height_);
        std::uint8_t* v_dst = u_dst + c_row * static_cast<std::size_t>(ch);
        for (int r = 0; r < ch; ++r) {
            std::memcpy(u_dst + static_cast<std::size_t>(r) * c_row,
                        planes[1].data + static_cast<std::ptrdiff_t>(r) * planes[1].stride, c_row);
            std::memcpy(v_dst + static_cast<std::size_t>(r) * c_row,
                        planes[2].data + static_cast<std::ptrdiff_t>(r) * planes[2].stride, c_row);
        }
    }
}

StructuralYuv StructuralBeside::yuv_of(const std::uint8_t* buf, std::size_t side) const {
    StructuralYuv frame = layout_[side];
    const std::size_t y_bytes = static_cast<std::size_t>(width_) * static_cast<std::size_t>(height_) *
                                (frame.wide ? 2u : 1u);
    frame.data[0] = buf;
    if (!config_.luma_only()) {
        frame.data[1] = buf + y_bytes;
        frame.data[2] = buf + y_bytes + y_bytes / 4u;
    }
    return frame;
}

StructuralYuv StructuralBeside::yuv_of(const FramePlanes& planes, std::size_t side) const {
    StructuralYuv frame = layout_[side];
    const std::size_t count = config_.luma_only() ? 1u : 3u;
    for (std::size_t p = 0; p < count; ++p) {
        frame.data[p] = planes[p].data;
        frame.pitch[p] = planes[p].stride;
    }
    return frame;
}

void StructuralBeside::worker_loop() {
    StructuralScratch scratch;
    while (true) {
        const CpuJob job = jobs_.get();
        if (job.slot < 0) {
            return;
        }
        try {
            const CpuSlot& slot = slots_[static_cast<std::size_t>(job.slot)];
            const std::array<StructuralYuv, 2> frames{yuv_of(slot.a.data(), 0), yuv_of(slot.b.data(), 1)};
            const StructuralScores result =
                structural_yuv420(config_, frames, static_cast<std::size_t>(width_), static_cast<std::size_t>(height_),
                                  scratch);
            record_score(job.index, result);
        } catch (...) {
            const std::lock_guard lock(results_mutex_);
            if (!worker_error_) {
                worker_error_ = std::current_exception();
            }
        }
        free_slots_.put(job.slot);
    }
}

void StructuralBeside::add_decoded(int source_slot, int test_slot) {
    if (!active_) {
        return;
    }
    const long long frame = range_.decode_start + seen_++;
    if (frame < range_.start || (range_.end && frame >= *range_.end) || (frame - range_.start) % step_ != 0) {
        return;
    }
    try {
        if (work_.on_gpu) {
            const std::optional<StructuralScores> result = gpu_->push_planes(source_slot, test_slot);
            ++scored_;
            if (result) {
                record_score(gpu_completed_++, *result);
            }
            return;
        }
        const int slot_id = free_slots_.get();
        CpuSlot& slot = slots_[static_cast<std::size_t>(slot_id)];
        const auto fetch_source = [&] {
            if (source_->gives_planes()) {
                pack_planes(source_->slot_planes(source_slot), slot.a.data());
            } else {
                source_->download(source_slot, {slot.a.data(), frame_bytes_});
            }
        };
        const auto fetch_test = [&] {
            if (test_->gives_planes()) {
                pack_planes(test_->slot_planes(test_slot), slot.b.data());
            } else {
                test_->download(test_slot, {slot.b.data(), frame_bytes_});
            }
        };
        if (!source_->gives_planes() && !test_->gives_planes() && copies_at_once(*source_, *test_)) {
            download_side_.both(fetch_test, fetch_source);
        } else {
            fetch_source();
            fetch_test();
        }
        jobs_.put(CpuJob{scored_++, slot_id});
    } catch (const std::exception& error) {
        fail(error.what());
    }
}

void StructuralBeside::add_planes(const FramePlanes& source, const FramePlanes& test) {
    if (!active_) {
        return;
    }
    const long long frame = range_.decode_start + seen_++;
    if (frame < range_.start || (range_.end && frame >= *range_.end) || (frame - range_.start) % step_ != 0) {
        return;
    }
    try {
        if (work_.on_gpu) {
            const std::optional<StructuralScores> result = gpu_->push_yuv(yuv_of(source, 0), yuv_of(test, 1));
            ++scored_;
            if (result) {
                record_score(gpu_completed_++, *result);
            }
            return;
        }
        const int slot_id = free_slots_.get();
        CpuSlot& slot = slots_[static_cast<std::size_t>(slot_id)];
        pack_planes(source, slot.a.data());
        pack_planes(test, slot.b.data());
        jobs_.put(CpuJob{scored_++, slot_id});
    } catch (const std::exception& error) {
        fail(error.what());
    }
}

void StructuralBeside::finish() {
    if (finished_) {
        return;
    }
    finished_ = true;
    if (!active_) {
        return;
    }
    try {
        if (work_.on_gpu) {
            if (const std::optional<StructuralScores> result = gpu_->drain()) {
                record_score(gpu_completed_++, *result);
            }
            gpu_.reset();
            if (gpu_completed_ != scored_) {
                throw std::runtime_error("Incomplete structural GPU scores");
            }
        } else {
            stop_workers();
            if (worker_error_) {
                std::rethrow_exception(worker_error_);
            }
        }
        const auto total = static_cast<long long>(by_pair_.size());
        std::vector<int> frames;
        std::vector<double> times;
        std::vector<std::size_t> kept;
        for (long long index = 0; index < total; ++index) {
            const long long frame = range_.start + index * step_;
            if (range_.end && frame >= *range_.end) {
                break;
            }
            frames.push_back(static_cast<int>(frame));
            times.push_back(static_cast<double>(frame) / std::max(fps_, 1.0));
            kept.push_back(static_cast<std::size_t>(index));
        }
        for (std::size_t position = 0; position < work_.keys.size(); ++position) {
            const std::string& key = work_.keys[position];
            std::vector<float> values;
            values.reserve(kept.size());
            for (const std::size_t pair : kept) {
                values.push_back(static_cast<float>(by_pair_[pair][position]));
            }
            std::map<std::string, std::string> parameters{
                {"intermediate", nlohmann::json(key == "3ssim" ? "Y" : "YUV420").dump()},
                {"coverage_step", std::to_string(step_)},
                {"color_tags", nlohmann::json(score_identity::cpu_colour_tags).dump()},
            };
            const auto version = key == "3ssim" ? "structural-v2" : "structural-v1";
            MetricProvenance provenance{key,
                                        version,
                                        work_.on_gpu ? "gpu" : "cpu",
                                        work_.on_gpu ? score_identity::structural_gpu(key)
                                                     : score_identity::structural_cpu(key),
                                        std::move(parameters),
                                        build_stamp()};
            mark_range(provenance, range_);
            work_.output.metrics.add(FrameMetricResult{key, frames, times, std::move(values), std::move(provenance)});
        }
        work_.output.compared_frame_count = static_cast<long long>(frames.size()) * step_;
    } catch (const std::exception& error) {
        fail(error.what());
    }
    active_ = false;
}

}  // namespace vml
