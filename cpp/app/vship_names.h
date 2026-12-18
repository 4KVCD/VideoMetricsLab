// UI display names, combo-box helpers, and cell mismatch markers for Vship
// builds ("GPU" for Vship-fast vs. stock "Vship Vulkan/HIP/CUDA"). Logs,
// self-tests, and CLI `devices` use vship_build_label() instead.
#pragma once

#include <QAbstractItemView>
#include <QComboBox>
#include <QString>

#include <algorithm>
#include <vector>

#include "i18n.h"
#include "vml/options.h"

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

// Descriptive combo-box label for `build`.
inline QString vship_choice_label(VshipBuild build) {
    switch (build) {
    case VshipBuild::stock:
        return app::tr("Vship Vulkan (preferred)");
    case VshipBuild::hip:
        return app::tr("Vship HIP (use only if Vulkan has problems)");
    case VshipBuild::cuda:
        return app::tr("Vship CUDA (use only if Vulkan has problems)");
    default:
        return app::tr("GPU (fastest and most accurate)");
    }
}

// Populates `combo` with `builds`, sizing the dropdown popup wide enough for
// full labels while keeping the closed box compact.
inline void add_vship_choices(QComboBox& combo, const std::vector<VshipBuild>& builds) {
    for (const VshipBuild build : builds) {
        combo.addItem(vship_choice_label(build), QString::fromUtf8(vship_build_value(build)));
    }
    combo.setSizeAdjustPolicy(QComboBox::AdjustToMinimumContentsLengthWithIcon);
    combo.setMinimumContentsLength(12);
    combo.view()->setMinimumWidth(combo.view()->sizeHintForColumn(0) + 16);
}

// Selects `build` in `combo`, falling back to index 0 if absent.
inline void show_vship_choice(QComboBox& combo, VshipBuild build) {
    combo.setCurrentIndex(std::max(0, combo.findData(QString::fromUtf8(vship_build_value(build)))));
}

// Reads the currently selected VshipBuild from `combo`.
inline VshipBuild shown_vship_choice(const QComboBox& combo) {
    return vship_build_from(combo.currentData().toString().toStdString());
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
