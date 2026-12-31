#include "vml/media_probe.h"

#include "vml/ffprobe.h"

namespace vml::media_probe {

VideoInfo probe(const std::filesystem::path& path, const std::string& ffprobe, const CancelToken& cancel) {
    return probe_video(path, ffprobe, cancel);
}

VideoInfo raw_stream_as_found(VideoInfo info, const std::string& ffprobe, const CancelToken& cancel,
                              std::string* prefix) {
    return vml::raw_stream_as_found(std::move(info), ffprobe, cancel, prefix);
}

std::optional<double> frame_rate_in_stream(const VideoInfo& info, const std::string& ffprobe,
                                           const CancelToken& cancel) {
    return vml::frame_rate_in_stream(info, ffprobe, cancel);
}

}  // namespace vml::media_probe
