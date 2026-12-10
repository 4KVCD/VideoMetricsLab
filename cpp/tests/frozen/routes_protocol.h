// What routes.cpp knows of how a pass is asked and how it answers: the request run_isolated hands a child, its messages
// and its files. Today's, as gpu_pass.cpp, vship_pass.cpp, perceptual_cpu.cpp and the GPU checks have it.
//
// routes_protocol.cpp is the only file of the recorder a lane edits when it changes that protocol, in a commit of its
// own: `asked` then puts the new request back into the words the expected texts have, which stay as they are.
#pragma once

#include <nlohmann/json.hpp>

#include <filesystem>
#include <string>
#include <string_view>

namespace vml::routes {

// The GPU this PC is taken to have.
enum class Gpu { vulkan, cuda, none };

// What a child is for, by its task's name: the pass that scores VMAF or the CPU metrics; the one that scores the
// perceptual metrics; one that decodes a video for FFmpeg; or else a check of the GPU.
enum class Work { scores, perceptual, pictures, check };
Work work_of(std::string_view task);

// The whole of a request, but a check's, in the expected texts' words.
nlohmann::json asked(std::string_view task, const nlohmann::json& request);

// Answers a check of the GPU as `gpu` would; false for a task this stand-in does not know.
bool answer_check(std::string_view task, const nlohmann::json& request, Gpu gpu);

// Answers VMAF's pass or the CPU metrics' with `frames` made-up scores of each metric it was asked for, left in
// `folder`, those the GPU would take marked so.
void answer_pass(const nlohmann::json& request, const std::filesystem::path& folder, int frames);

// Answers as a video's decoding for FFmpeg that fed it `frames` pictures.
void answer_pictures(int frames);

// Fails a pass, as one that ran and could not score.
void fail_pass();

}  // namespace vml::routes
