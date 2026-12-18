// Typed analysis states for test-video rows (replacing raw English status strings).
// Each enumerator maps to a translatable label via row_state_text() / row_state_shown().
#pragma once

#include <QString>

namespace vml::app {

enum class RowState {
    // Active or terminal run states.
    reading,
    queued,
    calculating,
    failed,
    // Some metrics succeeded while others failed.
    partly_failed,
    cancelled,
    cached,
    // Completed, but hidden because the row's reference or settings changed afterward.
    for_previous_source,
    for_previous_settings,
    // Derived from the row's metric cells when no explicit status is set.
    no_metrics,
    complete,
    partial,
    not_calculated,
};

// Returns the untranslated (N_) English label for `state`.
const char* row_state_text(RowState state);

// Returns the localized label for `state`.
QString row_state_shown(RowState state);

// True if the row finished for a different reference or settings than currently active.
bool finished_not_shown(RowState state);

}  // namespace vml::app
