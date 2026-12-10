#include "vml/vmaf_v1_pass.h"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "vmaf_v1_parts.h"
#include "vml/app_log.h"
#include "vml/beside_scorer.h"
#include "vml/decode_errors.h"
#include "vml/decode_plan.h"
#include "vml/decoder_choice.h"
#include "vml/gpu_frames.h"
#include "vml/gpu_plan.h"
#include "vml/host_frames.h"
#include "vml/libvmaf.h"
#include "vml/model_select.h"
#include "vml/number_format.h"
#include "vml/pair_pass.h"
#include "vml/pair_scorer.h"
#include "vml/pair_transport.h"
#include "vml/platform/paths.h"
#include "vml/threads.h"
#include "vml/vmaf_cuda.h"
#include "vml/vmaf_v1_gpu.h"
#include "vml/vmaf_v1_model_options.h"
#include "vml/vmaf_vulkan.h"

namespace vml {

using namespace v1_parts;

namespace {

const app_log::Logger logger("vml.vmaf_v1_gpu");

}  // namespace

MultiScorer::MultiScorer(int width, int height, int bit_depth, const GpuModels& models, int n_subsample,
                         PlanRoute backend, std::optional<int> device, GpuFrameStream* shared, bool pictures,
                         GpuFrameStream* shared_reference) {
    GpuModels vmaf_models;
    std::optional<std::string> v1_model;
    for (const auto& [key, model] : models) {
        if (key == "vmaf_v1") {
            v1_model = model;
        } else {
            vmaf_models.emplace_back(key, model);
        }
    }
    luma_row_bytes_ = static_cast<std::size_t>(width) * bytes_per_sample(bit_depth);
    luma_rows_ = static_cast<std::size_t>(height);
    const bool vulkan = backend == PlanRoute::vulkan;
    if (shared_reference != nullptr && !vulkan) {
        throw std::invalid_argument("libvmaf's CUDA code shares memory with one decoder only");
    }
    if (!vmaf_models.empty()) {
        if (vulkan) {
            vulkan_ = std::make_unique<VulkanScorer>(width, height, bit_depth, vmaf_models, n_subsample, device, shared,
                                                     shared_reference);
        } else {
            cuda_ = std::make_unique<CudaScorer>(width, height, bit_depth, vmaf_models, n_subsample, shared != nullptr);
        }
    }
    if (v1_model) {
        const std::string_view file = model_file_of(*v1_model).value_or(*v1_model);
        v1_ = std::make_unique<V1Scorer>(width, height, bit_depth, platform::path_from_text(file), n_subsample,
                                         vulkan ? device : std::nullopt, std::nullopt, "vmaf_v1", shared, true, true,
                                         pictures, shared_reference);
    }
    if (!vulkan_ && !cuda_ && !v1_) {
        throw std::invalid_argument("no model to score");
    }
    if (vulkan_ && v1_ && shared_reference != nullptr) {
        // Two decoders, each copying into both engines' memory: VMAF's copies
        // run beside VMAF v1's, so that the waits for the GPU of the decoders
        // that are waited for on the CPU (NVIDIA's) overlap.
        side_ = std::make_unique<SideThread>();
    }
}

MultiScorer::~MultiScorer() = default;

std::size_t MultiScorer::frame_bytes() const {
    return vulkan_ ? vulkan_->frame_bytes() : cuda_ ? cuda_->frame_bytes() : v1_->frame_bytes();
}

void MultiScorer::add(std::span<const std::uint8_t> reference, std::span<const std::uint8_t> distorted) {
    for (PairScorer* scorer : {static_cast<PairScorer*>(vulkan_.get()), static_cast<PairScorer*>(cuda_.get()),
                               static_cast<PairScorer*>(v1_.get())}) {
        if (scorer != nullptr) {
            scorer->add(reference, distorted);
        }
    }
}

void MultiScorer::add_planes(const FramePlanes& reference, const FramePlanes& distorted) {
    for (PairScorer* scorer : {static_cast<PairScorer*>(vulkan_.get()), static_cast<PairScorer*>(cuda_.get()),
                               static_cast<PairScorer*>(v1_.get())}) {
        if (scorer != nullptr) {
            scorer->add_planes(reference, distorted);
        }
    }
}

bool MultiScorer::reads_next_distorted() const {
    if (cuda_) {
        return true;
    }
    return vulkan_ ? vulkan_->scores_next() : v1_->scores_next();
}

void MultiScorer::add_decoded(GpuFrameStream& reference, int reference_slot, GpuFrameStream& test, int test_slot) {
    // VMAF v0.6.1 and NEG read only the luma planes, copied on the GPU.
    const auto copy_reference = [&](std::uint64_t address, std::int64_t pitch) {
        reference.copy_luma(reference_slot, address, pitch);
    };
    const auto copy_test = [&](std::uint64_t address, std::int64_t pitch) { test.copy_luma(test_slot, address, pitch); };
    const auto add_v0 = [&] {
        vulkan_->add_shared(luma_copy(*vulkan_, reference, reference_slot), luma_copy(*vulkan_, test, test_slot));
    };
    const auto add_v1 = [&] { v1_->add_decoded(reference, reference_slot, test, test_slot); };
    if (side_) {
        side_->both(add_v0, add_v1);
        return;
    }
    if (vulkan_) {
        add_v0();
    }
    if (cuda_) {
        cuda_->add_decoded({.copy = copy_reference, .write = {}}, {.copy = copy_test, .write = {}});
    }
    if (v1_) {
        add_v1();
    }
}

bool MultiScorer::start_mixed(std::string& why) {
    if (cuda_) {
        why = "libvmaf's CUDA code takes no planes the CPU writes";
        return false;
    }
    if (vulkan_ && !vulkan_->takes_host_planes()) {
        why = "this libvmaf-fast takes no host planes beside a decoder's";
        return false;
    }
    return !v1_ || v1_->start_mixed(why);
}

void MultiScorer::add_decoded_mixed(VulkanScorer::HostSide host, const FramePlanes& cpu, GpuFrameStream& gpu,
                                    int gpu_slot) {
    if (vulkan_) {
        // The luma written packed (VulkanScorer copies it row by row where the engine pads its rows)
        const auto write = [&](std::uint8_t* plane) {
            copy_rows(cpu[0], luma_row_bytes_, luma_rows_, plane, static_cast<std::ptrdiff_t>(luma_row_bytes_));
        };
        vulkan_->add_shared_mixed(host, write, luma_copy(*vulkan_, gpu, gpu_slot));
    }
    if (v1_) {
        v1_->add_decoded_mixed(host, cpu, gpu, gpu_slot);
    }
}

bool MultiScorer::pictures() const { return v1_ && v1_->pictures(); }

void MultiScorer::release_later(GpuFrameStream& stream, int slot, bool reference) {
    v1_->release_later(stream, slot, reference);
}

PairScores MultiScorer::finish() {
    PairScores result;
    bool first = true;
    for (PairScorer* scorer : {static_cast<PairScorer*>(vulkan_.get()), static_cast<PairScorer*>(cuda_.get()),
                               static_cast<PairScorer*>(v1_.get())}) {
        if (scorer == nullptr) {
            continue;
        }
        PairScores scored = scorer->finish();
        if (!first && scored.frames != result.frames) {
            throw VmafV1Error("the GPU's scorers scored different frames");
        }
        result.frames = std::move(scored.frames);
        for (auto& metric : scored.by_metric) {
            result.by_metric.push_back(std::move(metric));
        }
        first = false;
    }
    return result;
}

PairScores score_decoded_v1(const PairRequest& request, const GpuPlan& plan) {
    const auto& [source_backend, test_backend] = request.decoders;
    const int n_subsample = request.n_subsample;
    for (const std::string& library : {source_backend, test_backend}) {
        if (library.empty() || !decoder_available(library)) {
            throw GpuDecodeUnavailableError("the " + library + " decoder library is not bundled");
        }
    }
    std::vector<DecodePlan> plans = pair_plans(request, false);
    const std::optional<int> device = plan.device >= 0 ? std::optional(plan.device) : std::nullopt;
    // How the pictures reach the scorers (choose_streams, choose_transport: pair_transport.h)
    const StreamFacts asked{.engine = plan.backend == PlanRoute::vulkan ? PairEngine::v1_vulkan : PairEngine::v1_cuda,
                            .beside = !plan.beside.empty(),
                            .hdr_beside = false,
                            .may_hand_over_beside = pass_may_hand_over_beside(plan),
                            .test_vvdec = vvdec_chosen(plans[0], request.want_vvdec),
                            .reference_vvdec = vvdec_chosen(plans[1], request.want_vvdec),
                            .v1_model = std::any_of(plan.models.begin(), plan.models.end(),
                                                    [](const auto& model) { return model.first == "vmaf_v1"; }),
                            .device = plan.device,
                            .decoder_gives_textures = hands_over_textures};
    const StreamChoice stream_choice = choose_streams(asked, plans, request.decoders);
    PairStreams streams(request, std::move(plans), stream_choice);
    GpuFrameStream& test = streams.test();
    GpuFrameStream& reference = streams.reference();
    TransportFacts opened = opened_pair(asked, stream_choice, test, reference, test_backend);
    // The CPU's metrics and HDR VMAF, which read the same frames. Where the
    // decoders and Vulkan share memory (below), HDR VMAF's GPU takes the
    // pictures from the decoders too, if it converts them (HdrScorer's
    // `shared`); the GPU's scorers then do as well. After the streams, so
    // that it goes before them: it holds on to the decoders' memory.
    std::optional<BesideScorer> beside;
    start_beside(beside, plan, n_subsample, opened.may_share ? &test : nullptr);
    opened.beside_takes_decoded = beside && beside->takes_decoded();
    // The scorers' making (their GPU pipelines compiled where the driver has
    // not kept them) is logged with its time, for a slow start to show it.
    const auto making = std::chrono::steady_clock::now();
    // Declared after the streams so that it goes first: it holds on to the
    // decoders' memory.
    std::optional<MultiScorer> scorer;
    const TransportChoice choice = choose_transport(asked, stream_choice, opened);
    const auto make = [&](Transport transport) {
        switch (transport) {
        case Transport::both_copy:  // each imports the scorers' memory
            scorer.emplace(plan.width, plan.height, plan.bit_depth, plan.models, n_subsample, plan.backend, device,
                           &test, false, &reference);
            return;
        case Transport::mixed_reference_on_cpu:
        case Transport::mixed_test_on_cpu: {
            // Fails (VmafV1Error and VmafVulkanError too) where the decoder did not hand over after all
            GpuFrameStream& handing_over = transport == Transport::mixed_reference_on_cpu ? test : reference;
            scorer.emplace(plan.width, plan.height, plan.bit_depth, plan.models, n_subsample, plan.backend, device,
                           &handing_over);
            if (std::string why; !scorer->start_mixed(why)) {
                scorer.reset();
                throw VmafV1Error(why);
            }
            return;
        }
        case Transport::shared:  // the scorers' memory imported by the test video's decoder
            scorer.emplace(plan.width, plan.height, plan.bit_depth, plan.models, n_subsample, plan.backend, device,
                           &test, choice.pictures);
            return;
        case Transport::host_pairs:
        case Transport::beside_writes:
        case Transport::download:
            scorer.emplace(plan.width, plan.height, plan.bit_depth, plan.models, n_subsample, plan.backend, device);
            return;
        }
    };
    const Transport transport =
        make_scorers<LibvmafError>(choice, make, [](const std::string& line) { logger.info(line); });
    const bool on_gpu = stays_on_gpu(transport);
    const std::optional<VulkanScorer::HostSide> mixed = cpu_written_side(transport);
    if (std::any_of(streams.plans().begin(), streams.plans().end(),
                    [&](const DecodePlan& decoded) { return decoded.frame_bytes() != scorer->frame_bytes(); })) {
        throw VmafV1Error("the decoders' frames are not the size the scorers take");
    }
    if (!on_gpu && beside && beside->reads_whole_frames() && beside->takes_decoded()) {
        // HDR VMAF took the decoders' pictures, the GPU's scorers could not: both read them in system memory.
        beside.reset();
        start_beside(beside, plan, n_subsample);
    }
    if (beside && beside->frame_bytes() != scorer->frame_bytes()) {
        throw VmafV1Error("the metrics beside the GPU's take frames of another size than its own");
    }
    // The pictures through system memory, the software decoder's read where
    // it holds them (a 4K 10-bit copy less per picture: 3.4 ms). Last, so
    // that it goes first: it unlocks memory with the streams, and its side
    // thread's jobs use the scorers.
    std::optional<HostPairs> pairs;
    if (!on_gpu) {
        pairs.emplace(reference, streams.reference_plan(), test, streams.test_plan());
    }
    logger.info("The GPU's scorers were made in " +
                format_fixed(std::chrono::duration<double>(std::chrono::steady_clock::now() - making).count(), 1) +
                " s");
    // Mixed: the software decoder's pictures are read where it holds them (can_lend_planes), else downloaded into
    // one frame.
    GpuFrameStream& on_cpu = mixed == VulkanScorer::HostSide::reference ? reference : test;
    const PackedFrame cpu_layout(plan.width, plan.height, plan.bit_depth);
    std::vector<std::uint8_t> cpu_frame;
    if (mixed && !on_cpu.gives_planes()) {
        cpu_frame.resize(cpu_layout.bytes());
    }
    SlotReleases releases;
    if (on_gpu && scorer->pictures()) {  // given back once the GPU has read them
        releases.test = [&](int slot) { scorer->release_later(test, slot, false); };
        releases.reference = [&](int slot) { scorer->release_later(reference, slot, true); };
    }
    streams.run(
        [&](int test_slot, int reference_slot) {
            if (mixed) {
                const bool reference_on_cpu = *mixed == VulkanScorer::HostSide::reference;
                const int cpu_slot = reference_on_cpu ? reference_slot : test_slot;
                FramePlanes cpu_planes{};  // none for a test picture the pair does not read
                if (reference_on_cpu || scorer->reads_next_distorted()) {
                    if (cpu_frame.empty()) {
                        cpu_planes = on_cpu.slot_planes(cpu_slot);
                    } else {
                        on_cpu.download(cpu_slot, cpu_frame.data());
                        cpu_planes = cpu_layout.planes(cpu_frame.data());
                    }
                }
                scorer->add_decoded_mixed(*mixed, cpu_planes, reference_on_cpu ? test : reference,
                                          reference_on_cpu ? test_slot : reference_slot);
                return;
            }
            if (on_gpu) {
                // The CPU's metrics read a download of the luma the GPU's
                // scorers copy where it is; HDR VMAF's GPU copies the
                // pictures too.
                const auto add_to_scorer = [&] { scorer->add_decoded(reference, reference_slot, test, test_slot); };
                if (beside) {
                    beside->add_decoded_alongside(reference, reference_slot, test, test_slot, add_to_scorer);
                } else {
                    add_to_scorer();
                }
                return;
            }
            // The CPU's metrics copy out their luma while the GPU's scorers
            // take the frames: one after the other on this one thread, with
            // the downloads, they took 15.5 ms per 4K 10-bit pair. The test
            // video's picture is taken only where something reads it.
            pairs->score(reference_slot, test_slot, *scorer, beside ? &*beside : nullptr,
                         beside || scorer->reads_next_distorted());
        },
        releases);
    PairScores scores = scorer->finish();
    add_beside(scores, beside);
    return scores;
}

}  // namespace vml
