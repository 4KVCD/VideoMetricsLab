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

bool RowsModel::reorder(const std::vector<int>& order) {
    if (order.size() != rows_.size()) return false;
    std::vector<bool> seen(order.size());
    bool changed = false;
    for (std::size_t i = 0; i < order.size(); ++i) {
        const auto old = static_cast<std::size_t>(order[i]);
        if (old >= order.size() || seen[old]) return false;
        seen[old] = true;
        if (old != i) changed = true;
    }
    if (!changed) return false;
    Rows reordered;
    reordered.reserve(rows_.size());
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

RowsModel::RateTaken RowsModel::take_rate(const VideoInfo& estimate) {
    RateTaken taken;
    const auto take = [&estimate](VideoInfo& info) {
        if (same_path(info.path, estimate.path)) {
            info.take_bit_rate(estimate);
            return true;
        }
        return false;
    };
    taken.reference = reference_ && take(*reference_);
    for (std::size_t index = 0; index < rows_.size(); ++index) {
        RowData& row_data = *rows_[index];
        if (row_data.completed_run) {
            take(row_data.completed_run->result.source_info);
            take(row_data.completed_run->result.distorted_info);
        }
        if (row_data.video_info && take(*row_data.video_info)) {
            taken.rows.push_back(index);
        }
    }
    return taken;
}

bool RowsModel::take_read_details(const VideoInfo& read) {
    bool taken = reference_ && vml::take_read_details(*reference_, read);
    for (const std::shared_ptr<RowData>& row_data : rows_) {
        if (row_data->video_info) {
            taken = vml::take_read_details(*row_data->video_info, read) || taken;
        }
        if (row_data->completed_run) {
            ComparisonResult& result = row_data->completed_run->result;
            taken = vml::take_read_details(result.source_info, read) || taken;
            taken = vml::take_read_details(result.distorted_info, read) || taken;
        }
    }
    return taken;
}

void RowsModel::take_current_rate(VideoInfo& info) const {
    if (reference_ && same_path(reference_->path, info.path)) {
        info.take_bit_rate(*reference_);
        return;
    }
    for (const std::shared_ptr<RowData>& row_data : rows_) {
        if (row_data->video_info && same_path(row_data->video_info->path, info.path)) {
            info.take_bit_rate(*row_data->video_info);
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
