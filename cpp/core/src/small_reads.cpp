#include "small_reads.h"

#include <algorithm>
#include <numeric>
#include <stdexcept>
#include <utility>

#include "alignment_parts.h"
#include "crop_previews.h"
#include "vml/decode_errors.h"
#include "vml/decode_plan.h"
#include "vml/ffmpeg_log.h"
#include "vml/ffmpeg_tools.h"
#include "vml/frame_range.h"
#include "vml/gpu_decoders.h"
#include "vml/grain_feed.h"
#include "vml/hardware_decoding.h"
#include "vml/platform/paths.h"
#include "vml/platform/pipe.h"
#include "vml/platform/process.h"
#include "vml/python_text.h"

namespace vml::alignment_parts {

RunPrints::RunPrints(std::vector<FrameRun> runs, const ReadSize& size,
                     std::function<bool(const Fingerprints&)> enough, std::function<void(double)> progress)
    : runs_(std::move(runs)), size_(size), enough_(std::move(enough)), progress_(std::move(progress)),
      got_(runs_.size()) {
    for (std::size_t i = 0; i < runs_.size(); ++i) {
        got_[i].width = size.width / size.box;
        got_[i].height = size.height / size.box;
        got_[i].first = runs_[i].first;
    }
}

void RunPrints::decoding(bool from_the_start, long long frames) {
    from_the_start_ = from_the_start;
    decoded_ = std::max(1LL, frames);
}

bool RunPrints::wants() {
    while (at_ < runs_.size() && got_[at_].count() >= runs_[at_].length()) {
        ++at_;
    }
    return at_ < runs_.size() && !enough_said_;
}

void RunPrints::add(const std::vector<std::uint8_t>& picture, int depth, bool limited) {
    Fingerprints& prints = got_[at_];
    const double whole = static_cast<double>(size_.box) * size_.box * (1 << (depth - 8));
    for (int y = 0; y < prints.height; ++y) {
        for (int x = 0; x < prints.width; ++x) {
            prints.luma.push_back(full_range_level(box_sum(picture, depth > 8, x, y) / whole, limited));
        }
    }
    if (enough_ && runs_.size() == 1 && enough_(prints)) {
        enough_said_ = true;
    } else if (progress_ && ++since_told_ >= 24) {
        since_told_ = 0;
        const long long gone = from_the_start_ ? prints.end() : count();
        progress_(std::min(1.0, static_cast<double>(gone) / static_cast<double>(decoded_)));
    }
}

std::vector<Fingerprints> RunPrints::take(bool ended) {
    for (std::size_t i = 0; i < runs_.size(); ++i) {
        got_[i].reached_end = ended && got_[i].count() < runs_[i].length();
    }
    return std::move(got_);
}

long long RunPrints::count() const {
    long long all = 0;
    for (const Fingerprints& prints : got_) {
        all += prints.count();
    }
    return all;
}

double RunPrints::box_sum(const std::vector<std::uint8_t>& picture, bool deep, int x, int y) const {
    std::uint32_t sum = 0;
    for (int row = y * size_.box; row < (y + 1) * size_.box; ++row) {
        const std::size_t line = static_cast<std::size_t>(row) * static_cast<std::size_t>(size_.width);
        for (int column = x * size_.box; column < (x + 1) * size_.box; ++column) {
            const std::size_t i = line + static_cast<std::size_t>(column);
            sum += deep ? picture[2 * i] | (static_cast<std::uint32_t>(picture[2 * i + 1]) << 8) : picture[i];
        }
    }
    return sum;
}

void read_by_the_app(const VideoToRead& video, const std::string& decoder, const std::vector<FrameRun>& runs,
                     bool from_seeks, const ReadSize& size, RunPrints& prints, const CancelToken& cancel) {
    SmallLuma luma{video.crop, size.width, size.height, {}, from_seeks};
    for (const FrameRun& run : runs) {
        luma.runs.emplace_back(run.first, run.end);
    }
    const DecodePlan plan = small_luma_plan(video.info, luma);
    std::optional<PictureFeed> feed;
    try {
        feed.emplace(video.info, luma, decoder, video.ffmpeg, video.ffprobe, cancel);
    } catch (const GpuFeedFailed& error) {
        if (error.gpu_decoder()) {
            throw;  // The decoder child process crashed.
        }
        throw GpuDecodeUnavailableError(error.what(), decoder);
    } catch (const FilmGrainRefusal& error) {
        throw GpuDecodeUnavailableError(error.what(), decoder);
    }
    bool opened = false;
    try {
        platform::InboundPipe pipe(feed->pipe_path());
        opened = true;
        std::vector<std::uint8_t> picture(plan.frame_bytes());
        while (prints.wants() && pipe.read_full(picture.data(), picture.size()) == picture.size()) {
            prints.add(picture, plan.bit_depth, !video.info.full_range());
        }
    } catch (const platform::PipeError&) {
        // Decoder process already exited; finish() reports why.
    }  // Closing the pipe signals any writer still running to stop.
    feed->finish();
    cancel.throw_if_cancelled();
    const std::vector<long long> fed = feed->fed_per_window();
    if (!opened ||
        (!prints.stopped() && std::accumulate(fed.begin(), fed.end(), 0LL) != prints.count())) {
        throw std::runtime_error("its decoder's pictures did not all arrive");
    }
}

bool read_by_ffmpeg(const VideoToRead& video, const std::vector<FrameRun>& runs, const std::optional<RangeSeek>& seek,
                    const ReadSize& size, RunPrints& prints, const CancelToken& cancel) {
    std::string filters;
    long long wanted = 0;  // Total frames to output, or to_the_end if any run is unbounded.
    for (const FrameRun& run : runs) {
        wanted = run.end == to_the_end || wanted == to_the_end ? to_the_end : wanted + run.length();
    }
    if (seek) {
        FrameRange range;
        range.start = range.decode_start = runs.front().first;
        filters += *range_trim_filter(range, seek) + ",";
    } else if (runs.size() > 1 || runs.front().first > 0) {
        std::string select;
        for (const FrameRun& run : runs) {
            select += (select.empty() ? "" : "+") +
                      (run.end == to_the_end ? "gte(n\\," + std::to_string(run.first) + ")"
                                             : "between(n\\," + std::to_string(run.first) + "\\," +
                                                   std::to_string(run.end - 1) + ")");
        }
        filters += "select='" + select + "',";
    }
    if (video.crop && !video.crop->is_noop(video.info.width, video.info.height)) {
        filters += video.crop->as_filter() + ",";
    }
    // Match the in-process decoders' scaling and native-depth luma extraction so fingerprints
    // are comparable regardless of decoder (format=gray shifts 10-bit luma ~1.5 levels darker).
    // RGB inputs have no luma plane and must be converted to gray.
    const bool as_it_is = crop_parts::luma_in_its_own_depth(video.info.pix_fmt);
    const int depth = as_it_is ? bit_depth(video.info.pix_fmt) : 8;
    filters += "scale=" + std::to_string(size.width) + ":" + std::to_string(size.height) +
               ":flags=" + small_luma_scaler + ",format=" +
               (as_it_is ? video.info.pix_fmt + ",extractplanes=y" : "gray");
    std::vector<std::string> command = ffmpeg_command_start(video.ffmpeg, {"-loglevel", "error"});
    const auto options = video.info.input_options();
    command.insert(command.end(), options.begin(), options.end());
    const std::vector<std::string> input = with_seek({as_stored}, seek);
    command.insert(command.end(), input.begin(), input.end());
    command.insert(command.end(), {"-i", input_path(video.info.path), "-map", "0:" + std::string(video_stream), "-an",
                                   "-sn", "-dn", "-vf", filters});
    if (wanted != to_the_end) {
        command.insert(command.end(), {"-frames:v", std::to_string(wanted)});
    }
    // Output each decoded frame once without duplicating frames to fill timestamp gaps.
    command.insert(command.end(), {"-fps_mode", "passthrough", "-f", "rawvideo", "-"});
    logger.info("Alignment (" + std::string(seek ? "from a proved seek" : "from the start") +
                "): " + python_list2cmdline(command));
    platform::ChildProcess process = platform::ChildProcess::start(command);
    const CancelToken::Attached attached = cancel.attach(process);
    std::vector<std::uint8_t> picture(static_cast<std::size_t>(size.width) * static_cast<std::size_t>(size.height) *
                                      (depth > 8 ? 2 : 1));
    while (prints.wants() && process.read_full(picture.data(), picture.size()) == picture.size()) {
        prints.add(picture, depth, as_it_is && !video.info.full_range());
    }
    if (prints.stopped()) {
        process.terminate();
        process.wait_untold();
        cancel.throw_if_cancelled();
        return false;
    }
    const int code = process.wait();
    cancel.throw_if_cancelled();
    if (code == 0) {
        return true;
    }
    const std::string error(python_strip(process.standard_error()));
    const std::string name = platform::path_text(video.info.path.filename());
    if (prints.count() == 0) {
        throw std::runtime_error("FFmpeg could not decode " + name + ": " + repeatable_ffmpeg_text(error));
    }
    logger.warning("Alignment: FFmpeg ended with an error after " + std::to_string(prints.count()) + " frames of " +
                   name + ": " + error);
    return false;
}

}  // namespace vml::alignment_parts
