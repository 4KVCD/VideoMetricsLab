// Content-alignment helpers and state for MainWindow (main_window_alignment.cpp).
#pragma once

#include <optional>

#include "row_state.h"
#include "vml/task_pool.h"
#include "vml/video.h"

namespace vml::app {

// alignment_range_set checks whether the row's range (in either unit at `fps`)
// still matches what alignment applied; alignment_range_kept also checks leads.
bool alignment_range_set(const RowData& row_data, double fps);
bool alignment_range_kept(const RowData& row_data, double fps);

// Returns true when `row_data` should be checked by content alignment (duration
// mismatch with align_by_content enabled, or a time-entered lead).
bool alignment_due(const RowData& row_data, const std::optional<VideoInfo>& reference, bool align_by_content);

struct AlignmentSettings {
    bool by_content = true;
    bool whole_video = true;
};

// Action plan returned by settle_alignment() for one row.
struct AlignmentStep {
    bool cleared = false;  // Range or leads were cleared due to reference/setting change.
    // Range/leads discarded by a reference switch (omitted if alignment will rediscover them).
    struct Lost {
        std::optional<ComparedRange> range;
        Leads leads;
    };
    std::optional<Lost> lost;
    bool start = false;  // Start a new background alignment check.
    bool apply = false;  // Apply the already-found common length as the row's range.
};

// Reconciles a row's alignment state with the current reference, settings, and
// run state (clearing stale/former-reference state, deferring checks during a
// run, and reporting what start_alignment_checks() should do next).
AlignmentStep settle_alignment(RowData& row_data, const std::optional<VideoInfo>& reference,
                               AlignmentSettings settings, bool run_active);

// Shares an existing alignment check/result from `from` to a variant row `row_data`
// of the same file when reference, crops, lead center, and whole_video match.
bool share_alignment(const RowData& from, RowData& row_data, const VideoInfo& reference, bool whole_video);

// Owned by MainWindow (declared before BackgroundTasks so queued callbacks cancel
// before the single-threaded alignment pool joins).
struct AlignmentState {
    TaskPool pool{1};
    int next_id = 0;
    bool by_content = true;
    bool whole_video = true;
};

}  // namespace vml::app
