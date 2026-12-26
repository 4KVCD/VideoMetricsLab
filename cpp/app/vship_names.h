// UI display names of what calculates a metric ("GPU" for Vship-fast vs. stock
// "Vship Vulkan/HIP/CUDA"), and cell mismatch markers for Vship builds. Logs,
// self-tests, and CLI `devices` use vship_build_label() instead.
#pragma once

#include <QString>

#include "i18n.h"
#include "vml/device_choices.h"

namespace vml::app {

// Short UI name for `build` used inline in prose.
inline QString vship_short_name(VshipBuild build) {
    switch (build) {
    case VshipBuild::stock:
        return QStringLiteral("Vship Vulkan");
    case VshipBuild::hip:
        return QStringLiteral("Vship HIP");
    case VshipBuild::cuda:
        return QStringLiteral("Vship CUDA");
    default:
        return QStringLiteral("GPU");
    }
}

// UI name of what calculates a metric.
inline QString metric_device_name(MetricDevice device) {
    return device == MetricDevice::cpu ? QStringLiteral("CPU") : vship_short_name(build_of_device(device));
}

// Bracketed tag shown on cells scored by a different Vship build than the
// row's active build (distinguished from parenthesized "(GPU)"/"(CPU)" tags).
// All stock Vship builds produce identical scores and share "[Vship]".
inline QString vship_build_mark(VshipBuild made) {
    return made == VshipBuild::fast ? QStringLiteral(" [GPU]") : QStringLiteral(" [Vship]");
}

// Tooltip suffix explaining that a cached score from `made` differs slightly
// from the row's active build `in_use` and will be recalculated on the next run.
inline QString other_vship_build_note(VshipBuild made, VshipBuild in_use) {
    return app::tr("\n\nCalculated with {build}, not with this video's {chosen}; their scores differ slightly, so the "
                   "next run calculates it again with {chosen}.",
                   {{"build", vship_short_name(made)}, {"chosen", vship_short_name(in_use)}});
}

}  // namespace vml::app
