// What the files of crop_detect (crop_detect.h) share: crop_detect.cpp, which
// finds a video's black bars and places a test video's picture in its
// source, and crop_boxes.cpp, the boxes' arithmetic. Private to vml_core: in
// a namespace of its own, so that no name here meets another file's own
// helper of the same name.
#pragma once

#include <optional>
#include <utility>

#include "vml/crop_detect.h"

namespace vml::crop_parts {

// crop_boxes.cpp: the picture both videos show, as one box in each, where the
// test video's frame shows the part `shown` of the source's frame: the
// source's box (`source_crop`) and the test's (`test_crop`) met in that part.
// Nothing where they do not meet.
std::optional<std::pair<CropBox, CropBox>> shared_within(const CropBox& source_crop, const CropBox& test_crop,
                                                         int test_width, int test_height, const CropBox& shown);

}  // namespace vml::crop_parts
