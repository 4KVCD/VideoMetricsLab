#include "vship_beside.h"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <exception>

#include "vml/app_log.h"
#include "vml/ffmpeg_tools.h"
#include "vml/geometry.h"
#include "vml/gpu_decoders.h"
#include "vml/gpu_vmaf.h"
#include "vml/metrics.h"
#include "vml/vship_run.h"

namespace vml {

using namespace vship_parts;

VshipWork::VshipWork(const RunEnvironment& environment, const VmafOptions& options, const VshipPart& part,
                     const PairRequest& pair)
    : request{.environment = environment,
              .source = pair.source,
              .distorted = pair.distorted,
              .options = options,
              .backends = {},
              .cvvdp = part.cvvdp},
      plan{part.keys, part.device, pair.source_crop, pair.distorted_crop, {}, VshipBuild::fast} {}

VshipBeside::VshipBeside(VshipWork& work, const PairRequest& pair, GpuFrameStream& source, GpuFrameStream& test,
                         bool in_memory)
    : work_(work),
      cancel_(pair.cancel),
      decoders_{&source, &test},
      library_(vship_library(work.plan.build)),
      layout_(pair.size.first, pair.size.second, pair.bit_depth),
      next_frame_(pair.range.decode_start),
      at_once_(copies_at_once(source, test)) {
    try {
        open(pair, in_memory);
    } catch (const std::exception& error) {
        fail(error.what());
    }
}

VshipBeside::~VshipBeside() { unpin_slots(); }

void VshipBeside::open(const PairRequest& pair, bool in_memory) {
    for (const GpuFrameStream* decoder : decoders_) {  // Verify the opened decoder supports dual-library handover.
        if (!gpu_decoder(decoder->backend()).feeds_two_libraries) {
            throw VshipUnavailableError("the decoder " + decoder->backend() + " does not feed both libraries yet");
        }
    }
    videos_ = plan_videos(work_.request, work_.plan);
    for (std::size_t side = 0; side < 2; ++side) {
        VideoPlan& video = videos_[side];
        const bool scaled = video.info.resample_via || content_size(video.info, video.crop) != pair.size;
        if (const std::optional<std::string> why = vmaf_form_refusal(video.info, scaled, pair.bit_depth)) {
            throw VshipUnavailableError(*why);
        }
        video = in_vmaf_form(std::move(video), pair.bit_depth);
        own_chroma_[side] = !is_420(video.image);
        if (own_chroma_[side] && !decoders_[side]->gives_own_chroma()) {
            throw VshipUnavailableError("the " + video.label + "'s decoder does not keep its " + video.info.pix_fmt +
                                        " chroma beside VMAF's");
        }
        if (!own_chroma_[side] && video.layout.frame_bytes != layout_.bytes()) {
            throw VshipUnavailableError("the " + video.label + "'s frames are not laid out as VMAF's");
        }
    }
    frames_ = plan_frames(work_.request, work_.plan.keys);
    if (frames_.range.decode_start < next_frame_) {
        throw VshipUnavailableError("VMAF's pass begins after the first frame");
    }
    const std::optional<long long> end = frames_.range.decode_end;
    if (pair.range.decode_end && (!end || *end > *pair.range.decode_end)) {
        throw VshipUnavailableError("VMAF's pass ends before the last frame");
    }
    make_slots(in_memory);
    std::array<VshipScorers::Slots, 2> slots;
    for (std::size_t side = 0; side < 2; ++side) {
        slots[side].on_device = device_[side] != nullptr;
        if (device_[side]) {
            slots[side].planes = device_[side]->planes();
        }
        for (const std::unique_ptr<PinnedBuffer>& buffer : pinned_[side]) {
            slots[side].planes.push_back(buffer->planes(videos_[side].image, videos_[side].layout.plane_bytes));
        }
    }
    scorers_.emplace(library_, work_.request, work_.plan, videos_, std::move(slots), frames_.range.decode_start,
                     [this](int slot, int) { free_.put(slot); });
    logger.info(metric_labels(work_.plan.keys, ", ") + " beside VMAF from the same frames: Vship-fast " +
                work_.plan.device.version + " on " + work_.plan.device.name);
}

void VshipBeside::make_slots(bool in_memory) {
    for (std::size_t side = 0; side < 2 && !in_memory; ++side) {
        device_[side] = DeviceSlots::open(library_, *decoders_[side], videos_[side].image, videos_[side].layout,
                                          videos_[side].label, work_.plan.device.gpu_id, own_chroma_[side]);
    }
    const int slots = device_[0] || device_[1] ? device_ring_slots : ring_slots;
    for (int slot = 0; slot < slots; ++slot) {
        for (std::size_t side = 0; side < 2; ++side) {
            if (!device_[side]) {
                pinned_[side].push_back(std::make_unique<PinnedBuffer>(
                    library_, videos_[side].layout.frame_bytes, work_.plan.device.gpu_id));
            }
        }
        free_.put(slot);
    }
    for (std::size_t side = 0; side < 2; ++side) {
        if (!in_memory || own_chroma_[side]) {  // Skip pinning when CPU copies host frames directly.
            pin_slots(side);
        }
    }
}

void VshipBeside::pin_slots(std::size_t side) {
    if (!copies_into_known_memory(decoders_[side]->backend())) {
        return;
    }
    for (const std::unique_ptr<PinnedBuffer>& buffer : pinned_[side]) {
        if (decoders_[side]->pin(buffer->data(), buffer->capacity())) {
            known_[side].push_back(buffer->data());
        }
    }
}

void VshipBeside::unpin_slots() {
    for (std::size_t side = 0; side < 2; ++side) {
        for (void* buffer : known_[side]) {
            decoders_[side]->unpin(buffer);
        }
        known_[side].clear();
    }
}

void VshipBeside::fail(const std::string& why) {
    scorers_.reset();
    unpin_slots();
    for (std::size_t side = 0; side < 2; ++side) {  // Release Vship buffers; VMAF continues uninterrupted.
        device_[side].reset();
        pinned_[side].clear();
    }
    work_.output = {};
    for (const std::string& key : work_.plan.keys) {
        set_failure(work_.output.failures, key, why);
    }
}

int VshipBeside::free_slot() {
    while (true) {
        cancel_.throw_if_cancelled();
        if (const std::optional<int> slot = free_.get_for(std::chrono::milliseconds(100))) {
            return *slot;
        }
    }
}

bool VshipBeside::takes_next() const { return scorers_ && takes_frame(frames_, next_frame_); }

std::optional<int> VshipBeside::slot_for_next() {
    const bool takes = takes_next();
    ++next_frame_;
    if (!takes) {
        return std::nullopt;
    }
    if (const std::exception_ptr failure = scorers_->failure()) {
        fail(message_of(failure));
        return std::nullopt;
    }
    return free_slot();
}

std::uint8_t* VshipBeside::pinned(std::size_t side, int slot) const {
    return pinned_[side][static_cast<std::size_t>(slot)]->data();
}

void VshipBeside::add_alongside(int source_slot, int test_slot, const std::function<void()>& alongside) {
    const auto add_pair = [&] { add(source_slot, test_slot); };
    if (at_once_) {
        beside_pass_.both(add_pair, alongside);
    } else {
        alongside();
        add_pair();
    }
}

void VshipBeside::copy(std::size_t side, int picture, int slot) {
    if (device_[side]) {
        device_[side]->copy(picture, slot);
        return;
    }
    // Downloads luma (and 4:2:0 chroma); for 4:2:2/4:4:4, download_own_chroma() overwrites U/V with native chroma.
    decoders_[side]->download(picture, {pinned(side, slot), videos_[side].layout.frame_bytes});
    if (own_chroma_[side]) {
        download_own_chroma(side, picture, slot);
    }
}

void VshipBeside::download_own_chroma(std::size_t side, int picture, int slot) {
    const std::array<std::size_t, 3>& bytes = videos_[side].layout.plane_bytes;
    std::uint8_t* const u = pinned(side, slot) + bytes[0];
    decoders_[side]->download_own_chroma(picture, u, u + bytes[1]);
}

void VshipBeside::pack(std::size_t side, int picture, const FramePlanes& planes, int slot) {
    if (!own_chroma_[side]) {
        layout_.pack(planes, pinned(side, slot));
        return;
    }
    const auto row = static_cast<std::size_t>(videos_[side].layout.strides[0]);
    copy_rows(planes[0], row, static_cast<std::size_t>(videos_[side].size.second), pinned(side, slot),
              static_cast<std::ptrdiff_t>(row));
    download_own_chroma(side, picture, slot);
}

void VshipBeside::add(int source_slot, int test_slot) {
    const std::optional<int> slot = slot_for_next();
    if (!slot) {
        return;
    }
    const auto copy_source = [&] { copy(0, source_slot, *slot); };
    const auto copy_test = [&] { copy(1, test_slot, *slot); };
    if (at_once_) {
        beside_source_.both(copy_test, copy_source);
    } else {
        copy_source();
        copy_test();
    }
    scorers_->give(pairs_++, *slot, *slot);
}

void VshipBeside::add_planes(const FramePlanes& source, const FramePlanes& test) {
    if (const std::optional<int> slot = slot_for_next()) {
        pack(0, next_slots_[0], source, *slot);
        pack(1, next_slots_[1], test, *slot);
        scorers_->give(pairs_++, *slot, *slot);
    }
}

void VshipBeside::finish() {
    if (!scorers_) {
        return;  // Already failed; failure reasons are recorded in work_.output.
    }
    try {
        take_scores();
    } catch (const std::exception& error) {
        fail(error.what());
    }
}

void VshipBeside::take_scores() {
    scorers_->stop();
    DirectTaskOutput& output = work_.output;
    for (const auto& [key, error] : scorers_->errors()) {
        set_failure(output.failures, key, message_of(error));
    }
    output.metrics = pass_results(work_.request, work_.plan, frames_, scorers_->build_name(),
                                  scorers_->scores(pairs_, output.failures));
    output.source_crop = work_.plan.source_crop;
    output.distorted_crop = work_.plan.distorted_crop;
    const auto [first, last] = pairs_in_range(frames_, pairs_);
    output.compared_frame_count =
        last > first ? frames_.range.covered_until(frames_.range.decode_start + last * frames_.step) : 0;
}

}  // namespace vml
