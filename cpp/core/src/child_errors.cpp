// A child's error on its way to its parent: as JSON, and thrown again.

#include "isolated_parts.h"

#include <nlohmann/json.hpp>

#include <exception>
#include <filesystem>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>

#include "vml/film_grain_scoring.h"
#include "vml/gpu_cpu_metrics.h"
#include "vml/memory_fit.h"
#include "vml/perceptual.h"
#include "vml/platform/paths.h"
#include "vml/run_errors.h"
#include "vml/size_changes.h"

namespace vml {

using namespace isolated_parts;

namespace isolated_parts {

// A child's error as its message says it (child_error_json, the child's side), and that message's error thrown in
// the parent (throw_child_error). These keep their type, which the parent's run answers: a video's size changing
// (VideoSizeChanged: the run is made again), with the video and the new size where they were known; a film grain
// refusal (FilmGrainRefusal, which the parent's fallbacks pass on rather than trying another route), with whether
// the app's decoder failed; a pass whose metrics did not fit (MemoryShort), in the GPU's memory or the PC's; one
// whose metrics beside VMAF failed on the GPU (GpuMetricsFailed); one whose GPU decoder was found wrong
// (GpuDecodingWrong); a video that ends early (ComparisonCutShortError);
// and a perceptual pass that failed (PerceptualRunError, as which Vship's errors, derived from it, arrive too), with
// FFmpeg's last lines. Any other error is a std::runtime_error with its text.
nlohmann::json child_error_json(const std::exception& error) {
    if (const auto* changed = dynamic_cast<const VideoSizeChanged*>(&error)) {
        nlohmann::json message = {{"error", error.what()}, {"size_changed", true}};
        if (changed->video()) {
            message["changed_video"] = platform::path_text(*changed->video());
        }
        if (changed->new_size()) {
            message["changed_size"] = *changed->new_size();
        }
        return message;
    }
    if (const auto* refusal = dynamic_cast<const FilmGrainRefusal*>(&error)) {
        return {{"error", error.what()}, {"film_grain_refused", true}, {"decode_failed", refusal->decode_failed()}};
    }
    if (const auto* short_of_memory = dynamic_cast<const MemoryShort*>(&error)) {
        return {{"error", error.what()}, {"memory_short", short_of_memory->gpu()}};
    }
    if (dynamic_cast<const GpuMetricsFailed*>(&error) != nullptr) {
        return {{"error", error.what()}, {"gpu_metrics_failed", true}};
    }
    if (dynamic_cast<const GpuDecodingWrong*>(&error) != nullptr) {
        return {{"error", error.what()}, {"gpu_decoding_wrong", true}};
    }
    if (dynamic_cast<const ComparisonCutShortError*>(&error) != nullptr) {  // before its base
        return {{"error", error.what()}, {"cut_short", true}};
    }
    if (const auto* failed = dynamic_cast<const PerceptualRunError*>(&error)) {
        return {{"error", error.what()}, {"stderr_tail", failed->stderr_tail()}};
    }
    return {{"error", error.what()}};
}

[[noreturn]] void throw_child_error(const nlohmann::json& message) {
    const nlohmann::json& error = message["error"];
    const std::string text = error.is_string() ? error.get<std::string>() : error.dump();
    if (message.value("size_changed", false)) {
        std::optional<std::filesystem::path> video;
        if (const auto found = message.find("changed_video"); found != message.end() && found->is_string()) {
            video = platform::path_from_text(found->get<std::string>());
        }
        std::optional<std::pair<int, int>> size;
        if (const auto found = message.find("changed_size"); found != message.end() && found->is_array()) {
            size = found->get<std::pair<int, int>>();
        }
        throw VideoSizeChanged(text, video, size);
    }
    if (message.value("film_grain_refused", false)) {
        throw FilmGrainRefusal(text, message.value("decode_failed", false));
    }
    if (const auto memory = message.find("memory_short"); memory != message.end() && memory->is_boolean()) {
        throw MemoryShort({memory->get<bool>(), text});
    }
    if (message.value("gpu_metrics_failed", false)) {
        throw GpuMetricsFailed(text);
    }
    if (message.value("gpu_decoding_wrong", false)) {
        throw GpuDecodingWrong(text);
    }
    if (message.value("cut_short", false)) {
        throw ComparisonCutShortError(text);
    }
    if (const auto tail = message.find("stderr_tail"); tail != message.end() && tail->is_string()) {
        throw PerceptualRunError(text, tail->get<std::string>());
    }
    throw std::runtime_error(text);
}

}  // namespace isolated_parts

}  // namespace vml
