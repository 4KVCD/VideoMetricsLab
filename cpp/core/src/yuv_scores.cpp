#include "yuv_scores.h"

#include <cstddef>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "job_parts.h"
#include "vml/chroma_vmaf.h"
#include "vml/libvmaf.h"
#include "vml/libvmaf_cpu.h"
#include "vml/metrics.h"
#include "vml/results.h"
#include "vml/task_plan.h"

namespace vml {

namespace job_parts {

// VMAF YUV (MSU's YUV-VMAF 6:1:1), (6 VMAF + U + V) / 8 of each frame, and
// its Y, VMAF's score, where `asked` asks for them and `results` has what
// they are made from but not them (a saved one stands). Its Y is made with
// it, as its U and V are kept, to be saved with it (with_planes). Nothing
// where VMAF and its U and V were not scored on the same frames: finish()
// says why.
void make_vmaf_yuv(MetricResultSet& results, const std::vector<std::string>& asked) {
    const FrameMetricResult* vmaf = results.frame("vmaf");
    const FrameMetricResult* u = results.frame(vmaf_u_key);
    const FrameMetricResult* v = results.frame(vmaf_v_key);
    bool made = false;
    if (contains(asked, "vmaf_yuv") && !results.has("vmaf_yuv") && vmaf && u && v && u->frame == vmaf->frame &&
        v->frame == vmaf->frame) {
        // The planes' provenance: VMAF's model, scored by the app's libvmaf.
        FrameMetricResult yuv{"vmaf_yuv", vmaf->frame, vmaf->time, {}, u->provenance, u->av1_grain_dav1d};
        yuv.values.reserve(vmaf->values.size());
        for (std::size_t frame = 0; frame < vmaf->values.size(); ++frame) {
            const double sum = 6.0 * vmaf->values[frame] + u->values[frame] + v->values[frame];
            yuv.values.push_back(static_cast<float>(to_6_decimals(sum / 8.0)));
        }
        results.add(std::move(yuv));
        made = true;
    }
    if ((made || contains(asked, "vmaf_yuv_y")) && !results.has("vmaf_yuv_y") && vmaf) {
        FrameMetricResult y = *vmaf;
        y.key = "vmaf_yuv_y";
        results.add(std::move(y));
    }
}

namespace {

bool has_exact(const FrameMetricResult* result) {
    return result != nullptr && !result->exact.empty() && result->exact.size() == result->values.size();
}

}  // namespace

// The Y plane `y` with its scores as calculated (FrameMetricResult::exact),
// under its own key or as the plain metric it is (saved_as: PSNR's for
// PSNR YUV's Y), if `results` has it so.
const FrameMetricResult* exact_luma(const MetricResultSet& results, std::string_view y) {
    for (const std::string_view key : {y, saved_as(y)}) {
        if (const FrameMetricResult* plane = results.frame(std::string(key)); has_exact(plane)) {
            return plane;
        }
    }
    return nullptr;
}

// PSNR YUV, PSNR YUV (MSE) and SSIM YUV where `asked` asks for them and
// `results` has their Y, U and V with their scores as calculated but not
// them: a run that had the Y saved calculates the U and V alone
// (plan_tasks). Each frame's score is yuv_score's, the sum and rounding of
// the run of all three planes, so it is that run's score; the Y is added
// under its plane's key too, as that run gives it. Nothing where the three
// were not scored on the same frames: finish() says why.
void make_611(MetricResultSet& results, const std::vector<std::string>& asked) {
    for (const PlanesMetric& metric : planes_metrics) {
        const std::string key(metric.key);
        const FrameMetricResult* y = exact_luma(results, metric.y);
        const FrameMetricResult* u = results.frame(std::string(metric.u));
        const FrameMetricResult* v = results.frame(std::string(metric.v));
        if (!contains(asked, key) || results.has(key) || y == nullptr || !has_exact(u) || !has_exact(v) ||
            u->frame != y->frame || v->frame != y->frame) {
            continue;
        }
        // The planes' provenance: the app's libvmaf, as it scores all three.
        FrameMetricResult made{key, y->frame, y->time, {}, u->provenance, u->av1_grain_dav1d};
        made.values.reserve(y->exact.size());
        for (std::size_t frame = 0; frame < y->exact.size(); ++frame) {
            made.values.push_back(static_cast<float>(yuv_score(key, y->exact[frame], u->exact[frame], v->exact[frame])));
        }
        if (!results.has(std::string(metric.y))) {
            FrameMetricResult plane = *y;
            plane.key = std::string(metric.y);
            results.add(std::move(plane));
        }
        results.add(std::move(made));
    }
}

}  // namespace job_parts

using namespace job_parts;

void keep_exact_lumas(MetricResultSet& kept, const MetricResultSet& saved, const std::vector<std::string>& asked) {
    for (const PlanesMetric& metric : planes_metrics) {
        const std::string y(metric.y);
        if (!contains(asked, metric.key) || kept.has(y)) {
            continue;
        }
        if (const FrameMetricResult* luma = exact_luma(saved, y)) {
            FrameMetricResult plane = *luma;
            plane.key = y;
            kept.add(std::move(plane));
        }
    }
}

}  // namespace vml
