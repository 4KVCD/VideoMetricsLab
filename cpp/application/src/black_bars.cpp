#include "vml/black_bars.h"

#include "vml/crop_detect.h"

namespace vml::black_bars {

bool has_kept_answer(const VideoInfo& info) { return kept_crop_answer(info).has_value(); }

CropBox detect(const std::string& ffmpeg, const VideoInfo& info, const CancelToken& cancel,
               const std::optional<std::string>& hwaccel, const std::string& scale_algorithm) {
    return detect_crop(ffmpeg, info, cancel, hwaccel, scale_algorithm);
}

void forget_answers() { forget_crop_answers(); }

std::pair<std::optional<CropBox>, std::optional<CropBox>> crops_of_files(
    CropMode mode, const VideoInfo& source, const VideoInfo& test, const std::optional<CropBox>& source_box,
    const std::optional<CropBox>& test_box, const std::string* ffmpeg, const CancelToken* cancel) {
    return vml::crops_of_files(mode, source, test, source_box, test_box, ffmpeg, cancel);
}

bool crops_need_pictures(CropMode mode, const VideoInfo& source, const VideoInfo& test,
                         const std::optional<CropBox>& source_box, const std::optional<CropBox>& test_box) {
    return vml::crops_need_pictures(mode, source, test, source_box, test_box);
}

std::optional<PictureShift> compared_picture_shift(CropMode mode, const VideoInfo& source, const VideoInfo& test,
                                                   const std::optional<CropBox>& source_crop,
                                                   const std::optional<CropBox>& test_crop) {
    return vml::compared_picture_shift(mode, source, test, source_crop, test_crop);
}

}  // namespace vml::black_bars
