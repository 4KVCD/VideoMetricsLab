#include "structural_beside.h"

#include <algorithm>
#include <stdexcept>
#include <utility>

#include "structural_native.h"
#include "vml/app_log.h"
#include "vml/colour.h"
#include "vml/direct_builtin.h"
#include "vml/gpu_vmaf.h"
#include "vml/metrics.h"
#include "vml/platform/system.h"

namespace vml {

namespace {

const app_log::Logger logger("vml.structural_beside");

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
    const Size size{width_, height_};
    if (!native_structural_size(size)) {
        throw std::runtime_error("picture dimensions require FFmpeg structural path");
    }
    const auto [source_read, distorted_read] = with_shared_colours(pair.source, pair.distorted);
    const std::optional<VideoColour> source_colour = colour_of(source_read);
    const std::optional<VideoColour> distorted_colour = colour_of(distorted_read);
    if (!source_colour || !distorted_colour) {
        throw std::runtime_error("unsupported color tags for structural metrics");
    }
    if (!native_structural_video(pair.source, *source_colour, pair.source_crop, size) ||
        !native_structural_video(pair.distorted, *distorted_colour, pair.distorted_crop, size)) {
        throw std::runtime_error("video format requires standalone structural pass");
    }
    if (!pu21_takes(work_.keys, *source_colour, *distorted_colour)) {
        throw std::runtime_error(pu21_refusal);
    }

    config_ = structural_options(work_.keys, *source_colour, *distorted_colour);
    const bool wide = bit_depth_ > 8;
    packed_ = PackedFrame(width_, height_, bit_depth_);
    // When downloading directly from a shared stream, size for full 4:2:0 because a sibling
    // scorer (e.g. Vship or chroma PSNR) may have requested chroma planes on the same stream.
    frame_bytes_ = in_memory && config_.luma_only() ? packed_.luma_bytes() : packed_.bytes();

    pictures_ = {structural_picture(*source_colour, wide), structural_picture(*distorted_colour, wide)};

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
    std::vector<double> values = structural_values(work_.keys, scores);
    const std::lock_guard lock(results_mutex_);
    const auto at = static_cast<std::size_t>(index);
    if (by_pair_.size() <= at) {
        by_pair_.resize(at + 1);
    }
    by_pair_[at] = std::move(values);
}

StructuralYuv StructuralBeside::picture_of(std::size_t side, const FramePlanes& planes) const {
    StructuralYuv picture = pictures_[side];
    point_at(picture, planes, config_.luma_only());
    return picture;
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
            const std::array frames{picture_of(0, packed_.planes(slot.a.data())),
                                    picture_of(1, packed_.planes(slot.b.data()))};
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

template <typename Push, typename Fill>
void StructuralBeside::add_pair(const Push& push, const Fill& fill) {
    if (!active_) {
        return;
    }
    const long long frame = range_.decode_start + seen_++;
    if (frame < range_.start || (range_.end && frame >= *range_.end) || (frame - range_.start) % step_ != 0) {
        return;
    }
    try {
        if (work_.on_gpu) {
            const std::optional<StructuralScores> result = push();
            ++scored_;
            if (result) {
                record_score(gpu_completed_++, *result);
            }
            return;
        }
        const int slot = free_slots_.get();
        fill(slots_[static_cast<std::size_t>(slot)]);
        jobs_.put(CpuJob{scored_++, slot});
    } catch (const std::exception& error) {
        fail(error.what());
    }
}

void StructuralBeside::add_decoded(int source_slot, int test_slot) {
    const auto fetch = [this](GpuFrameStream& decoder, int decoder_slot, std::vector<std::uint8_t>& into) {
        if (decoder.gives_planes()) {
            packed_.pack(decoder.slot_planes(decoder_slot), into.data(), config_.luma_only());
        } else {
            decoder.download(decoder_slot, {into.data(), frame_bytes_});
        }
    };
    add_pair([&] { return gpu_->push_planes(source_slot, test_slot); },
             [&](CpuSlot& slot) {
                 const auto fetch_source = [&] { fetch(*source_, source_slot, slot.a); };
                 const auto fetch_test = [&] { fetch(*test_, test_slot, slot.b); };
                 if (!source_->gives_planes() && !test_->gives_planes() && copies_at_once(*source_, *test_)) {
                     download_side_.both(fetch_test, fetch_source);
                 } else {
                     fetch_source();
                     fetch_test();
                 }
             });
}

void StructuralBeside::add_planes(const FramePlanes& source, const FramePlanes& test) {
    add_pair([&] { return gpu_->push_yuv(picture_of(0, source), picture_of(1, test)); },
             [&](CpuSlot& slot) {
                 packed_.pack(source, slot.a.data(), config_.luma_only());
                 packed_.pack(test, slot.b.data(), config_.luma_only());
             });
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
        FrameRange scored = range_;
        scored.decode_start = scored.start;  // add_pair kept no frame before the range, nor one after it
        work_.output.metrics =
            cpu_results(work_.keys, by_pair_, step_, fps_, false, scored, std::nullopt, work_.on_gpu, true);
        work_.output.compared_frame_count = static_cast<long long>(by_pair_.size()) * step_;
    } catch (const std::exception& error) {
        fail(error.what());
    }
    active_ = false;
}

}  // namespace vml
