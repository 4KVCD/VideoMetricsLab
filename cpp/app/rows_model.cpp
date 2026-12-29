#include "rows_model.h"

#include <atomic>
#include <string>

#include "vml/hardware_decoding.h"
#include "window_helpers.h"

namespace vml::app {

std::string new_graph_identity() {
    static std::atomic<long long> next{0};
    return "run:" + std::to_string(++next);
}

std::string new_frame_identity() {
    static std::atomic<long long> next{0};
    return "row:" + std::to_string(++next);
}

void RowsModel::Positions::add(const RowData* row, int index) {
    objects.try_emplace(row, index);
    paths.try_emplace(same_path_key(row->path), index);
    if (row->film_grain_twin_of) twins[same_path_key(*row->film_grain_twin_of)].push_back(row);
}

const RowsModel::Positions& RowsModel::positions() const {
    // Removing many rows in a row costs just one rebuild at the next lookup.
    if (!positions_) {
        Positions index;
        index.objects.reserve(rows_.size());
        index.paths.reserve(rows_.size());
        for (std::size_t i = 0; i < rows_.size(); ++i) index.add(rows_[i].get(), static_cast<int>(i));
        positions_ = std::move(index);
    }
    return *positions_;
}

std::optional<int> RowsModel::index_of(const RowData* row) const {
    const auto& objects = positions().objects;
    if (auto found = objects.find(row); found != objects.end()) return found->second;
    return std::nullopt;
}

std::optional<int> RowsModel::index_of(const std::filesystem::path& path) const {
    const auto& paths = positions().paths;
    if (auto found = paths.find(same_path_key(path)); found != paths.end()) return found->second;
    return std::nullopt;
}

std::span<const RowData* const> RowsModel::grain_twins(const std::filesystem::path& parent) const {
    const auto& twins = positions().twins;
    if (twins.empty()) return {};
    if (auto found = twins.find(same_path_key(parent)); found != twins.end()) return found->second;
    return {};
}

void RowsModel::append(std::shared_ptr<RowData> row) {
    rows_.push_back(std::move(row));
    if (positions_) positions_->add(rows_.back().get(), static_cast<int>(rows_.size() - 1));
}

void RowsModel::remove(std::size_t row) {
    positions_.reset();
    rows_.erase(rows_.begin() + static_cast<std::ptrdiff_t>(row));
}

void RowsModel::clear() {
    positions_.reset();
    rows_.clear();
}

bool RowsModel::reorder(const std::vector<int>& order, const BeforeReorder& before) {
    if (order.size() != rows_.size()) return false;
    std::vector<int> destinations(order.size(), -1);
    bool changed = false;
    for (std::size_t i = 0; i < order.size(); ++i) {
        const auto old = static_cast<std::size_t>(order[i]);
        if (old >= order.size() || destinations[old] >= 0) return false;
        destinations[old] = static_cast<int>(i);
        if (old != i) changed = true;
    }
    if (!changed) return false;
    Rows reordered;
    reordered.reserve(rows_.size());
    if (before) before(destinations);
    for (const int old : order) reordered.push_back(std::move(rows_[static_cast<std::size_t>(old)]));
    rows_ = std::move(reordered);
    positions_.reset();
    return true;
}

RowsModel::Held RowsModel::hold(const std::vector<int>& rows) const {
    Held held;
    held.reserve(rows.size());
    for (const int row : rows) {
        held.push_back(rows_[static_cast<std::size_t>(row)]);
    }
    return held;
}

std::vector<int> RowsModel::still_listed(const Held& held) const {
    std::vector<int> listed;
    listed.reserve(held.size());
    for (const auto& each : held) {
        if (const auto row = each.lock()) {
            if (const auto at = index_of(row.get())) listed.push_back(*at);
        }
    }
    return listed;
}

void RowsModel::set_reference_film_grain(bool with) {
    if (reference_) {
        reference_->with_film_grain = with;
    }
}

void RowsModel::set_reference_frame_rate(double frames_per_second) {
    if (reference_) {
        reference_->set_frame_rate(frames_per_second);
    }
}

// Imported results and live metadata can name different files from the fixed row paths.
// Update every copy, but only report live items for a table refresh.
static bool update_video_copies(std::optional<VideoInfo>& reference, const RowsModel::Rows& rows,
                                const auto& update, RowsModel::RateTaken* visible = nullptr) {
    bool changed = reference && update(*reference);
    if (visible) visible->reference = changed;
    for (std::size_t i = 0; i < rows.size(); ++i) {
        RowData& row = *rows[i];
        if (row.completed_run) {
            ComparisonResult& result = row.completed_run->result;
            if (update(result.source_info)) changed = true;
            if (update(result.distorted_info)) changed = true;
        }
        if (row.video_info && update(*row.video_info)) {
            changed = true;
            if (visible) visible->rows.push_back(i);
        }
    }
    return changed;
}

RowsModel::RateTaken RowsModel::take_rate(const VideoInfo& estimate) {
    const auto take = [&](VideoInfo& info) {
        if (!same_path(info.path, estimate.path)) return false;
        info.take_bit_rate(estimate);
        return true;
    };
    RateTaken taken;
    update_video_copies(reference_, rows_, take, &taken);
    return taken;
}

bool RowsModel::take_read_details(const VideoInfo& read) {
    return update_video_copies(reference_, rows_, [&](VideoInfo& info) { return vml::take_read_details(info, read); });
}

bool RowsModel::take_read_details(std::span<const VideoInfo> reads) {
    if (reads.empty()) return false;
    if (reads.size() == 1) return take_read_details(reads.front());

    // Index this batch, never the mutable paths inside rows and imported results.
    // Use the same lexical equality as take_read_details, including case on Windows.
    std::unordered_map<std::filesystem::path, std::vector<const VideoInfo*>> by_path;
    by_path.reserve(reads.size());
    for (const auto& read : reads) by_path[read.path].push_back(&read);
    return update_video_copies(reference_, rows_, [&](VideoInfo& info) {
        const auto found = by_path.find(info.path);
        if (found == by_path.end()) return false;
        bool changed = false;
        for (const auto* read : found->second) {
            if (vml::take_read_details(info, *read)) changed = true;
        }
        return changed;
    });
}

void RowsModel::take_current_rate(VideoInfo& info) const {
    if (reference_ && same_path(reference_->path, info.path)) {
        info.take_bit_rate(*reference_);
        return;
    }
    // Before the first indexed match only aliases or replaced metadata can match.
    // Do not build the entire index for a single rate lookup on a cold list.
    const auto first = positions_ ? index_of(info.path).value_or(static_cast<int>(rows_.size())) : 0;
    for (std::size_t i = 0; i < rows_.size(); ++i) {
        const auto& row = *rows_[i];
        if (!row.video_info) continue;
        const auto& live = *row.video_info;
        if (i < static_cast<std::size_t>(first) && live.path.native() == row.path.native()) continue;
        if (same_path(live.path, info.path)) {
            info.take_bit_rate(live);
            return;
        }
    }
}

std::vector<VideoInfo> RowsModel::scored_files(const RowData& row) const {
    std::vector<VideoInfo> files;
    if (!reference_) {
        return files;
    }
    files.reserve(row.options.resample_test || !row.video_info ? 1 : 2);
    files.push_back(*reference_);
    if (!row.options.resample_test && row.video_info) {
        VideoInfo test = *row.video_info;
        // Replace cached VideoInfo's original path with the row's current file path.
        test.path = row.identity_path();
        files.push_back(std::move(test));
    }
    return files;
}

}  // namespace vml::app
