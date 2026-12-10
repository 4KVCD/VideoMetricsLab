#include "rows_model.h"

#include <algorithm>
#include <atomic>
#include <numeric>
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

bool RowsModel::reorder(const std::vector<int>& order) {
    std::vector<int> sorted_order = order;
    std::sort(sorted_order.begin(), sorted_order.end());
    std::vector<int> identity(order.size());
    std::iota(identity.begin(), identity.end(), 0);
    if (order.size() != rows_.size() || sorted_order != identity || order == identity) {
        return false;
    }
    Rows reordered;
    reordered.reserve(rows_.size());
    for (const int old : order) {
        reordered.push_back(rows_[static_cast<std::size_t>(old)]);
    }
    rows_ = std::move(reordered);
    return true;
}

RowsModel::Held RowsModel::hold(const std::vector<int>& rows) const {
    Held held;
    for (const int row : rows) {
        held.push_back(rows_[static_cast<std::size_t>(row)]);
    }
    return held;
}

std::vector<int> RowsModel::still_listed(const Held& held) const {
    std::vector<int> listed;
    for (const std::weak_ptr<RowData>& each : held) {
        const std::shared_ptr<RowData> row = each.lock();
        if (const auto found = std::find(rows_.begin(), rows_.end(), row); row && found != rows_.end()) {
            listed.push_back(static_cast<int>(found - rows_.begin()));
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
    files.push_back(*reference_);
    if (!row.options.resample_test && row.video_info) {
        VideoInfo test = *row.video_info;
        // Saved scores found before the row was read give it their details,
        // with the name the file had when they were saved.
        test.path = row.identity_path();
        files.push_back(std::move(test));
    }
    return files;
}

}  // namespace vml::app
