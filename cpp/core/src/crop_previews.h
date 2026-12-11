// The previews black bars are found from (crop_detect.h): what a command gives,
// and the ways to one preview's pictures. Private to crop_detect's files.
#pragma once

#include <chrono>
#include <cstddef>
#include <functional>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "vml/black_bars_rule.h"
#include "vml/cancel.h"
#include "vml/crop_detect.h"
#include "vml/video.h"

namespace vml::crop_parts {

// HandBrake's previews (black_bars_rule.h): how many, and how many first
// pictures stand for them in a video of unknown duration.
constexpr int preview_count = 10;
constexpr int unknown_duration_pictures = 20;

// What comes before the luma is taken: hwdownload where the frames are
// decoded on the GPU, which gives the surface's own format (`download_format`);
// then the scale of a video whose size changes (size_changes.h), as the run
// scales its frames before it crops them; whether the frames are RGB; and
// whether their luma can be taken as it is (luma_in_its_own_depth).
struct BeforeSampling {
    std::string download_format;
    std::optional<std::string> scale;
    bool rgb = false;
    bool own_depth = false;

    // The filters for frames decoded with `hwaccel`, each followed by a
    // comma; nothing for a video decoded in software at one size.
    std::string filters(const std::optional<std::string>& hwaccel) const {
        return (hwaccel ? "hwdownload,format=" + download_format + "," : "") + (scale ? *scale + "," : "");
    }

    // Those filters and the luma alone (black_bars_rule.h's Y4mLumaReader
    // takes it at 8 bits, whatever its depth). Frames decoded in software at
    // one size give their luma plane as it is, with no conversion to 16 bits
    // (4K HEVC: about 8 ms and 18 MB less a preview); any other frames give
    // it at 16 bits. extractplanes leaves YUV's samples as they are, and has
    // no luma to take from RGB, which is first made YUV as FFmpeg makes it
    // (limited range: black is 16 at 8 bits, as in the YUV videos the rule's
    // thresholds are for).
    std::string luma(const std::optional<std::string>& hwaccel) const {
        if (own_depth && !hwaccel && !scale && !rgb) {
            return "extractplanes=y";
        }
        return filters(hwaccel) + (rgb ? "format=yuv444p16le," : "") + "extractplanes=y,format=gray16le";
    }
};

// FFmpeg's output of the pictures: Y4M on standard output (mono deeper than
// 8 bits is "unofficial" Y4M, so -strict -1), each picture once: Y4M's muxer is
// constant frame rate, and would fill the gaps between pictures picked out
// (raw_previews_command) with copies of them.
inline const std::vector<std::string> luma_output{"-fps_mode", "passthrough", "-f", "yuv4mpegpipe", "-strict", "-1", "-"};

// A picture's bars as judged (picture_edges), and the dark lines the rule
// passed over at its edges.
struct JudgedPicture {
    BarEdges bars;
    BarEdges passed_over;
};

// The pictures a detection command decoded, judged as they came
// (picture_edges: nothing for one too dark to say), and their size; their
// luma too where it is asked for (Keep::luma); and each one's digest
// (luma_digest).
struct Pictures {
    int width = 0;
    int height = 0;
    std::vector<std::optional<JudgedPicture>> edges;
    std::vector<LumaPicture> lumas;
    std::vector<std::size_t> digests;
};

// Whether a command's pictures are kept whole (for place_by_content), or
// only judged.
enum class Keep { edges, luma };

// A detection command that ran out of its time (run_ffmpeg's limit), which
// a busy PC can cause rather than the video.
class DetectionTimedOut : public CropDetectError {
public:
    using CropDetectError::CropDetectError;
};

// crop_previews.cpp: whether a pixel format's luma is taken as it is
// (luma_in_its_own_depth); FFmpeg's command for an input's first pictures
// (first_pictures_command), and for those from a time on (preview_command); a
// picture judged into the others (add_picture); a command run, on the GPU's
// decoder and else in software (run_detection); one preview by FFmpeg
// (run_preview), by whichever decodes the video's codec (exact_preview), or
// several by one feeding of the app's decoder (fed_previews_at).
bool luma_in_its_own_depth(const std::string& pix_fmt);
std::vector<std::string> first_pictures_command(const std::string& ffmpeg, const std::vector<std::string>& input,
                                                int frames, const std::optional<std::string>& hwaccel,
                                                const BeforeSampling& before);
std::vector<std::string> preview_command(const std::string& ffmpeg, const std::string& path,
                                         std::vector<std::string> input, double start, int frames,
                                         const std::optional<std::string>& hwaccel, const BeforeSampling& before);
void add_picture(Pictures& pictures, LumaPicture&& picture, Keep keep);
Pictures run_detection(const std::function<std::vector<std::string>(const std::optional<std::string>&)>& command,
                       const std::string& path, const CancelToken& cancel, std::optional<std::string>& hwaccel,
                       std::chrono::seconds limit, Keep keep = Keep::edges);
Pictures run_preview(const std::string& ffmpeg, const VideoInfo& info, double start, int frames,
                     const CancelToken& cancel, std::optional<std::string>& hwaccel, const BeforeSampling& before,
                     Keep keep = Keep::edges);
Pictures exact_preview(const std::string& ffmpeg, const VideoInfo& info, double start, int frames,
                       const CancelToken& cancel, std::optional<std::string>& hwaccel, const BeforeSampling& before,
                       Keep keep = Keep::edges);
std::optional<std::vector<Pictures>> fed_previews_at(const std::string& ffmpeg, const VideoInfo& info,
                                                     const std::vector<double>& times, int frames,
                                                     const CancelToken& cancel, Keep keep);

// crop_raw_previews.cpp: a raw stream's previews and why any failed
// (sample_raw_stream); any video's from one pass from its start, where too few
// decoded a picture (sample_from_the_start_if_too_few); how many did
// (decoded_previews).
std::pair<std::vector<Pictures>, std::vector<std::string>> sample_raw_stream(
    const std::string& ffmpeg, const VideoInfo& info, const std::vector<double>& times, const CancelToken& cancel,
    std::optional<std::string>& hwaccel, const BeforeSampling& before);
bool sample_from_the_start_if_too_few(const std::string& ffmpeg, const VideoInfo& info,
                                      const std::vector<double>& times, const CancelToken& cancel,
                                      std::optional<std::string>& hwaccel, const BeforeSampling& before,
                                      std::vector<Pictures>& previews, std::vector<std::string>& failures);
std::size_t decoded_previews(const std::vector<Pictures>& previews);

}  // namespace vml::crop_parts
