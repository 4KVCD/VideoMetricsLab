// Data model for the Videos table: test-video rows (in table order), their options,
// alignment state, and results, plus the active reference video. UI updates and
// orchestration stay in MainWindow (main_window_rows.cpp, main_window_source.cpp).
#pragma once

#include <QString>

#include <cstddef>
#include <filesystem>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <span>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "row_cells.h"
#include "row_state.h"
#include "vml/cancel.h"
#include "vml/compared_range.h"
#include "vml/cvvdp.h"
#include "vml/options.h"
#include "vml/pair_alignment.h"
#include "vml/picture_placement.h"
#include "vml/results.h"
#include "vml/run_record.h"
#include "vml/video.h"

namespace vml::app {

// Generates a unique identity string for a Metric Graphs line.
std::string new_graph_identity();

// Generates a unique identity string for an unscored row in Video Compare.
std::string new_frame_identity();

// Completed (or in-progress partial) analysis result attached to a row.
struct CompletedRun {
    ComparisonResult result;
    // True while a run is still in progress; updated in place as remaining metrics arrive.
    bool partial = false;
    // Stable Metric Graphs line identity preserved across re-runs so color and visibility persist.
    std::string graph_identity = new_graph_identity();
    // Display label used in graphs and saved runs.
    QString label;
    // Provenance metadata for results export (null for cached or loaded runs).
    std::shared_ptr<const RunFacts> facts;
    std::shared_ptr<const RunRecord> record;
    bool from_saved_scores = false;
    // Metric keys originally loaded from saved scores before merging with row results,
    // used when re-saving after frame counting (MainWindow::resave_target_of).
    std::vector<std::string> saved_keys;
    // Cached picture-shift check (compared_picture_shift) once the run is complete;
    // outer optional tracks whether it has been computed.
    mutable std::optional<std::optional<PictureShift>> picture_shift;
};

// Content-based alignment state for a row whose duration differs from the reference
// (see pair_alignment.h and MainWindow::start_alignment_checks).
struct RowAlignment {
    // put_off: paused for an active scoring run (resumes afterward), unlike user Cancel (stopped).
    // needs_whole_read: stream is not seekable and Settings::align_whole_video is off.
    enum class State { checking, put_off, done, failed, stopped, needs_whole_read };
    State state = State::checking;
    std::filesystem::path reference;  // Reference file this alignment was computed against
    int id = 0;                       // Request ID used to ignore stale callbacks
    int percent = 0;
    std::optional<PairAlignment> found;  // Result when state == State::done
    QString error;                       // Error text when state == State::failed
    CropChoice crops;                    // Black-bar crops used during alignment
    bool whole_reads = true;             // Settings::align_whole_video value used during alignment
    std::optional<long long> center;     // Search center frame when derived from a typed lead time
    // Common range applied by alignment (reverted only if the user has not edited it since).
    std::optional<ComparedRange> applied;
    // Frame leads applied alongside `applied` (reverted together).
    Leads applied_leads;
    // Cancels the background alignment job when the last row referencing it drops the handle.
    struct Stopper {
        CancelToken cancel;
        ~Stopper() { cancel.cancel(); }
    };
    std::shared_ptr<Stopper> stopper;
};

struct RowData {
    std::filesystem::path path;  // Fixed while listed, including a synthetic variant suffix.
    // Underlying file to decode and key saved scores by when `path` is a synthetic
    // companion path (e.g. "Test both", resolution test, film-grain twin, CVVDP display).
    std::optional<std::filesystem::path> media_path;
    std::optional<VideoInfo> video_info;
    // A saved result may supply metadata before a later probe fails.
    bool showing_probe_failure = false;
    // True once the user has been prompted for a raw stream's frame rate on add;
    // after Cancel, only starting a calculation prompts again.
    bool frame_rate_asked = false;
    VmafOptions options;
    // Reference file and fps against which frame-based range/leads were set; changing
    // the reference clears them via settle_alignment().
    struct PairedReference {
        std::filesystem::path path;
        double fps = 0.0;
    };
    std::optional<PairedReference> paired_with;
    // App-supplied range (from alignment, saved run, or comparison list); any different
    // value in options was user-entered and survives reference changes.
    std::optional<ComparedRange> given_range;
    // Range saved before toggling the Range unit so switching back without edits restores it losslessly.
    std::optional<ComparedRange> range_before_unit_switch;
    // Selected non-libvmaf metric keys (SSIMULACRA2, Butteraugli, CVVDP).
    std::set<std::string> extra_metric_keys;
    // Target display parameters for CVVDP (part of the saved-score cache identity).
    CvvdpSettings cvvdp;
    // Saved CVVDP scores for other displays, shown in the empty CVVDP cell tooltip.
    OtherCvvdpScores cvvdp_elsewhere;
    // Selected CVVDP preset name, used to distinguish presets with identical display parameters.
    std::string cvvdp_preset;
    // True when the CVVDP display tracks the reference's SDR/HDR state automatically.
    bool cvvdp_automatic = false;
    std::optional<RowState> analysis_status;
    // Row-level detail (e.g. FFmpeg error or loaded frame count) shown in the File name tooltip.
    QString status_detail;
    // Per-metric failure messages from the last run, keyed by metric key.
    std::map<std::string, QString> metric_failures;
    // Most recent completed (or partial) run for this row.
    std::shared_ptr<CompletedRun> completed_run;
    // Video Compare identity used before the row has a CompletedRun.
    std::string frame_identity = new_frame_identity();
    // True for "Test both" companion rows whose scale direction is fixed.
    bool scale_direction_pinned = false;
    // Parent row path for a film-grain twin row; locks both rows to opposite grain settings.
    std::optional<std::filesystem::path> film_grain_twin_of;
    // Film-grain setting loaded from a comparison file, overriding Settings' default once probed.
    std::optional<bool> film_grain_from_list;
    // Parent row path for an extra CVVDP-display companion row (grouped under parent on export).
    std::optional<std::filesystem::path> cvvdp_display_of;
    // Metrics explicitly recalculated for a given recipe (keyed by identity JSON), preventing
    // fallback saved-score lookups (e.g. whole-video or alternate-crop caches) from repopulating
    // them during the session. Cleared on reference change; not persisted across restarts.
    std::map<std::string, std::set<std::string>> forgotten_metrics;
    // Content-alignment state when the test video's duration differs from the reference.
    std::optional<RowAlignment> alignment;
    VideoRowDisplay display;

    // Returns the real media file path used for saved-score lookup (resolving synthetic paths).
    const std::filesystem::path& identity_path() const { return media_path ? *media_path : path; }
};

// Owns the ordered list of RowData pointers and the active reference VideoInfo.
// Async tasks identify rows by shared_ptr/weak_ptr or path rather than row index so
// reordering is safe. `const` protects list structure; individual RowData entries remain mutable.
class RowsModel {
public:
    using Rows = std::vector<std::shared_ptr<RowData>>;

    std::size_t size() const { return rows_.size(); }
    bool empty() const { return rows_.empty(); }
    const std::shared_ptr<RowData>& operator[](std::size_t row) const { return rows_[row]; }
    Rows::const_iterator begin() const { return rows_.begin(); }
    Rows::const_iterator end() const { return rows_.end(); }

    void append(std::shared_ptr<RowData> row);
    void remove(std::size_t row);
    void clear();
    // First listed match. A held row and a new row at the same path are different objects.
    std::optional<int> index_of(const RowData* row) const;
    std::optional<int> index_of(const std::filesystem::path& path) const;
    // A parent can have a twin and display variants of that twin. Valid until the list changes.
    std::span<const RowData* const> grain_twins(const std::filesystem::path& parent) const;
    // Reorders rows so new index `i` receives old row `order[i]`. Returns false if invalid or no-op.
    // After validation and before changing the order, let the view map its persistent indexes.
    using BeforeReorder = std::function<void(std::span<const int> new_positions)>;
    bool reorder(const std::vector<int>& order, const BeforeReorder& before = {});

    // Weak handles to track a set of rows across asynchronous operations despite reorders/removals.
    using Held = std::vector<std::weak_ptr<RowData>>;
    Held hold(const std::vector<int>& rows) const;
    // Resolves `held` back to current row indices in original order, omitting removed rows.
    std::vector<int> still_listed(const Held& held) const;

    // Active reference VideoInfo (nullopt when none is loaded).
    const std::optional<VideoInfo>& reference() const { return reference_; }
    void set_reference(VideoInfo info) { reference_ = std::move(info); }
    void clear_reference() { reference_.reset(); }
    // Updates the VVC film-grain synthesis flag on the reference.
    void set_reference_film_grain(bool with);
    // Sets a user-entered frame rate on a raw reference stream.
    void set_reference_frame_rate(double frames_per_second);

    // Applies a sampled bitrate estimate to every matching VideoInfo copy (reference, rows,
    // and completed runs) and reports which visible items changed.
    struct RateTaken {
        bool reference = false;
        std::vector<std::size_t> rows;
    };
    RateTaken take_rate(const VideoInfo& estimate);
    // Merges freshly probed details into every matching VideoInfo copy; returns true if any changed.
    bool take_read_details(const VideoInfo& read);
    bool take_read_details(std::span<const VideoInfo> reads);
    // Copies the latest known bitrate for `info.path` from the reference or first matching row.
    void take_current_rate(VideoInfo& info) const;
    void take_current_rates(ComparisonResult& result) const {
        take_current_rate(result.source_info);
        take_current_rate(result.distorted_info);
    }
    // Returns the VideoInfos (reference, plus test file if applicable and probed) for `row`,
    // used to feed BitratePanel::add_and_analyze(). Empty if no reference is loaded.
    std::vector<VideoInfo> scored_files(const RowData& row) const;

private:
    struct Positions {
        std::unordered_map<const RowData*, int> objects;
        std::unordered_map<std::filesystem::path::string_type, int> paths;
        std::unordered_map<std::filesystem::path::string_type, std::vector<const RowData*>> twins;
        void add(const RowData* row, int index);
    };
    const Positions& positions() const;
    mutable std::optional<Positions> positions_;
    Rows rows_;
    std::optional<VideoInfo> reference_;
};

}  // namespace vml::app
