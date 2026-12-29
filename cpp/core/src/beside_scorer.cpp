#include "vml/pass_sampling.h"
#include "vml/beside_scorer.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "vml/app_log.h"
#include "vml/gpu_decoders.h"
#include "vml/gpu_frames.h"
#include "vml/gpu_plan.h"
#include "vml/gpu_vmaf.h"
#include "vml/libvmaf.h"
#include "vml/libvmaf_cpu.h"
#include "vml/metrics.h"
#include "vml/pair_scorer.h"
#include "vml/threads.h"
#include "vml/vmaf_hdr.h"
#include "structural_beside.h"
#include "vship_beside.h"

namespace vml {

namespace {

const app_log::Logger logger("vml.vmaf_gpu");

// Appends `more`'s metric columns onto `scores`, verifying matching frame indices.
void append_scores(PairScores& scores, PairScores&& more, const std::string& what) {
    if (more.by_metric.empty()) {
        return;
    }
    if (more.frames != scores.frames) {
        throw LibvmafError(what + " were scored for other frames than the pass's own metrics (" +
                           std::to_string(more.frames.size()) + " against " + std::to_string(scores.frames.size()) +
                           ")");
    }
    for (auto& metric : more.by_metric) {
        scores.by_metric.push_back(std::move(metric));
    }
    scores.exact.merge(more.exact);
    scores.features_on_gpu.insert(scores.features_on_gpu.end(), more.features_on_gpu.begin(),
                                  more.features_on_gpu.end());
}

}  // namespace

BesideScorer::BesideScorer(const GpuPlan& plan, int n_subsample, GpuFrameStream* shared) {
    std::vector<std::string> cpu_metrics;
    bool hdr = false;
    for (const std::string& key : plan.beside) {
        if (key == "vmaf_hdr") {
            hdr = true;
        } else {
            cpu_metrics.push_back(key);
        }
    }
    if (!cpu_metrics.empty()) {
        // No VMAF models here (VMAF is the primary pass). Disable shared GPU memory
        // when HDR VMAF is also beside, since HDR may fall back to host frames.
        const PassSampling sampling(cpu_metrics, n_subsample);
        if (sampling.changes_lane_step()) {
            primary_step_ = static_cast<unsigned>(n_subsample);
        }
        const int step = sampling.lane_step(false);
        cpu_.emplace(plan.width, plan.height, plan.bit_depth, cpu_metrics, step, plan.cpu,
                     std::vector<std::pair<std::string, std::string>>{}, hdr ? nullptr : shared);
    }
    if (hdr) {
        hdr_ = std::make_unique<HdrScorer>(plan.width, plan.height, plan.bit_depth, plan.hdr, n_subsample, shared);
        hdr_->report_place(plan.on_gpu_metrics);
    }
}

BesideScorer::BesideScorer() = default;

BesideScorer::~BesideScorer() = default;

void BesideScorer::join(std::unique_ptr<SideScorer> side) {
    if (side) {
        sides_.push_back(std::move(side));
    }
}

void BesideScorer::next_slots(int reference_slot, int test_slot) {
    for (const std::unique_ptr<SideScorer>& side : sides_) {
        side->next_slots(reference_slot, test_slot);
    }
}

bool BesideScorer::reads_next() const {
    return cpu_ || hdr_ || std::ranges::any_of(sides_, [](const std::unique_ptr<SideScorer>& side) {
               return side->takes_next();
           });
}

std::size_t BesideScorer::frame_bytes() const {
    if (!cpu_ && !hdr_) {
        throw std::logic_error("Side scorers beside a pass take no packed frames");
    }
    return cpu_ ? cpu_->frame_bytes() : hdr_->frame_bytes();
}

void BesideScorer::add(std::span<const std::uint8_t> reference, std::span<const std::uint8_t> distorted) {
    if (cpu_) {
        cpu_->add(reference, distorted);
    }
    if (hdr_) {
        hdr_->add(reference, distorted);
    }
}

void BesideScorer::add_planes(const FramePlanes& reference, const FramePlanes& distorted) {
    if ((cpu_ || hdr_) && distorted[0].data == nullptr) {
        throw std::logic_error("the metrics beside read every test picture");
    }
    if (cpu_) {
        cpu_->add_planes(reference, distorted);
    }
    if (hdr_) {
        hdr_->add_planes(reference, distorted);
    }
    for (const std::unique_ptr<SideScorer>& side : sides_) {
        side->add_planes(reference, distorted);
    }
}

void BesideScorer::run_sides(std::size_t count, int reference_slot, int test_slot,
                             const std::function<void()>& innermost) {
    if (count == 0) {
        innermost();
        return;
    }
    // Fold from last to first so earlier overlapping sides (e.g. VshipBeside) run innermost
    // around `innermost`, join, and sequential sides (e.g. StructuralBeside) run strictly after.
    SideScorer& outer = *sides_[count - 1];
    if (count == 1) {
        outer.add_alongside(reference_slot, test_slot, innermost);
        return;
    }
    outer.add_alongside(reference_slot, test_slot,
                        [&] { run_sides(count - 1, reference_slot, test_slot, innermost); });
}

void BesideScorer::add_decoded(GpuFrameStream& reference, int reference_slot, GpuFrameStream& test, int test_slot,
                               const std::function<void(Plane, Plane)>& also) {
    if (hdr_ || !cpu_) {
        throw std::logic_error("HDR VMAF beside a pass reads whole frames, not the CPU's metrics' downloads");
    }
    const auto add = [&] { cpu_->add_decoded(reference, reference_slot, test, test_slot, also); };
    run_sides(sides_.size(), reference_slot, test_slot, add);
}

void BesideScorer::add_decoded_alongside(GpuFrameStream& reference, int reference_slot, GpuFrameStream& test,
                                         int test_slot, const std::function<void()>& alongside) {
    const auto inner = [&] { add_beside_gpu(reference, reference_slot, test, test_slot, alongside); };
    run_sides(sides_.size(), reference_slot, test_slot, inner);
}

void BesideScorer::add_beside_gpu(GpuFrameStream& reference, int reference_slot, GpuFrameStream& test, int test_slot,
                                  const std::function<void()>& alongside) {
    const auto add = [&] {
        if (cpu_) {
            cpu_->add_decoded(reference, reference_slot, test, test_slot);
        }
        if (hdr_) {
            hdr_->add_decoded(reference, reference_slot, test, test_slot);
        }
    };
    // Overlap CPU downloads with GPU copies only on decoders with independent
    // transfer streams (NVIDIA's download_stream); other decoders serialize them.
    if (!(cpu_ || hdr_) || !copies_at_once(reference, test)) {
        add();
        alongside();
    } else {
        // Overlaps PCIe download latency with GPU scoring (~4.5 -> 3.8 ms on 4K 7-metric RTX 5090).
        if (!side_) {
            side_ = std::make_unique<SideThread>();
        }
        side_->both(add, alongside);
    }
}

PairScores BesideScorer::finish() {
    PairScores scores = cpu_ ? cpu_->finish() : PairScores{};
    if (hdr_ && cpu_) {
        append_scores(scores, hdr_->finish(), "HDR VMAF's scores");
    } else if (hdr_) {
        scores = hdr_->finish();
    }
    for (const std::unique_ptr<SideScorer>& side : sides_) {
        side->finish();
    }
    return scores;
}

void start_beside(std::optional<BesideScorer>& scorer, const GpuPlan& plan, int n_subsample,
                  GpuFrameStream* shared) {
    if (plan.beside.empty()) {
        return;
    }
    scorer.emplace(plan, n_subsample, shared);
    if (const CpuScorer* cpu = scorer->cpu(); cpu != nullptr && plan.on_gpu_metrics) {
        plan.on_gpu_metrics(cpu->metric_keys(), cpu->gpu_metrics());
    }
    // Log which primary pass shares its decoded frames with these beside metrics.
    const std::string pass = plan.backend == PlanRoute::hdr ? "HDR VMAF"
                             : plan.backend == PlanRoute::cpu
                                 ? "the CPU's metrics"
                                 : "VMAF on the GPU (" + std::string(plan_route_text(plan.backend)) + ")";
    logger.info(metric_labels(plan.beside, " and ") + " beside " + pass + ", from the same frames");
}

void start_side_scorers(std::optional<BesideScorer>& scorer, const PairRequest& pair, GpuFrameStream& reference,
                        GpuFrameStream& test, bool in_memory) {
    const auto attach = [&](std::unique_ptr<SideScorer> side) {
        if (!scorer) {
            scorer.emplace();
        }
        scorer->join(std::move(side));
    };
    if (pair.vship != nullptr) {
        attach(std::make_unique<VshipBeside>(*pair.vship, pair, reference, test, in_memory));
    }
    for (StructuralWork* work : pair.structural) {
        attach(std::make_unique<StructuralBeside>(*work, pair, reference, test, in_memory));
    }
}

void add_beside(PairScores& scores, std::optional<BesideScorer>& beside) {
    if (beside) {
        PairScores more = beside->finish();
        if (const unsigned step = beside->primary_step(); step > 1) {
            // Both scorers number decoded pairs from zero, before range trimming.
            std::size_t sample = 0;
            for (std::size_t i = 0; i < more.frames.size(); ++i) {
                if (more.frames[i] != i ||
                    (i % step == 0 && (sample >= scores.frames.size() || scores.frames[sample++] != i))) {
                    throw LibvmafError("The sampled frames do not line up with XPSNR");
                }
            }
            if (sample != scores.frames.size()) {
                throw LibvmafError("XPSNR ended before the sampled scores");
            }
            // The process boundary uses a rectangular table. Only XPSNR needs all frames.
            // Discard padding when the parent builds each metric timeline.
            const auto expand = [&](std::vector<double>& column) {
                if (column.size() != scores.frames.size()) {
                    throw LibvmafError("Incomplete sampled column beside XPSNR");
                }
                std::vector<double> values(more.frames.size(), std::numeric_limits<double>::quiet_NaN());
                for (std::size_t i = 0; i < scores.frames.size(); ++i) {
                    values.at(scores.frames[i]) = column[i];
                }
                column.swap(values);
            };
            for (auto& metric : scores.by_metric) {
                expand(metric.second);
            }
            for (auto& metric : scores.exact) {
                expand(metric.second);
            }
            scores.frames = more.frames;
        }
        append_scores(scores, std::move(more), "The metrics beside them");
    }
}

}  // namespace vml
