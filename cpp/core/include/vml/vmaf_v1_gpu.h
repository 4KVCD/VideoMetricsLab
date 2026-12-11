// VMAF v1 with the GPU: the score FFmpeg's libvmaf gives for a VMAF v1 model
// (vmaf_v1.0.16 and its variants), several times faster. A port of
// vmaf_app/core/vmaf_v1_gpu.py.
//
// VMAF v1 is predicted from four features:
// - ADM3 and motion3, about two thirds of the CPU's work, are calculated on
//   the GPU by the Vulkan engine's VMAF v1 mode, which follows libvmaf's CPU
//   code (integer_adm.c, integer_motion.c) in integer arithmetic and gives
//   the same values bit for bit on any GPU.
// - CAMBI and SpEED chroma are calculated on the GPU too when the engine
//   supports the model's options for them, again bit for bit as libvmaf's
//   CPU code; otherwise by the bundled libvmaf's own CPU extractors, on
//   threads beside the GPU: the same code on the same frames.
// libvmaf then predicts the score from the four features, so the score is
// libvmaf's CPU score.
//
// The frames decoded in the app stay on the GPU with NVIDIA's decoder, and
// with AMD's, which hands them over to Vulkan (gpu_frames.h); Windows' own
// decoder's pictures are even read where it left them, as textures.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <string>

#include "vml/pair_scorer.h"
#include "vml/vmaf_v1_check.h"
#include "vml/vmaf_v1_features.h"
#include "vml/vmaf_v1_model_options.h"
#include "vml/vmaf_v1_pass.h"
#include "vml/vmaf_vulkan.h"

namespace vml {

// What a score calculated this way records as having calculated it (its
// provenance): "libvmaf-fast v1 (Vulkan: ADM3, motion3, CAMBI, SpEED)".
std::string v1_library_build();

// How a V1Scorer scores, and from which decoders.
struct V1ScorerOptions {
    int n_subsample = 1;             // every which frame is scored
    std::optional<int> device{};     // Vulkan's number for the GPU (nothing: the best)
    std::optional<int> threads{};    // libvmaf's for CAMBI and SpEED on the CPU (nothing: as many as the cores allow)
    std::string name = "vmaf_v1";    // what the scores are given as
    // The decoder the frames come from on the GPU (add_decoded): the lumas, and the chroma SpEED reads, are copied on
    // the GPU into memory the decoder and Vulkan share, and the planes libvmaf's extractors read are downloaded
    // straight into their pictures. Null for frames in system memory.
    GpuFrameStream* shared = nullptr;
    // With `shared` (the test video's then), the source's decoder where it does not share that one's GPU memory
    // (SharedSlots): the engine must then calculate every feature itself from the planes copied on the GPU, as nothing
    // is downloaded from the decoders (VmafV1Error otherwise).
    GpuFrameStream* shared_reference = nullptr;
    bool gpu_speed = true;  // false: libvmaf's CPU code calculates SpEED even where the engine could
    // The decoders give their pictures as textures (GpuFrameStream::gives_textures): the engine then reads them where
    // they are, without copying them, if it can, and pictures() says whether it does; each pair's slots are then given
    // back through release_later.
    bool pictures = false;
    // The pictures are to be converted (convert_on_gpu, asked for before the first pair): the engine then copies them
    // out of the memory they come in, which costs time where no conversion follows.
    bool converts = false;
};

// Calculates VMAF v1 of frame pairs given in order: 4:2:0 frames packed as
// FFmpeg's rawvideo writes them (add) or as planes wherever they are
// (add_planes), at `bit_depth` bits (16-bit little-endian samples above 8
// bits), with their chroma, which SpEED reads.
class V1Scorer : public PairScorer {
public:
    // `model` is the model's file. Throws VmafV1Error (or VmafVulkanError,
    // LibvmafError).
    V1Scorer(int width, int height, int bit_depth, const std::filesystem::path& model, const V1ScorerOptions& how);
    ~V1Scorer() override;
    V1Scorer(const V1Scorer&) = delete;
    V1Scorer& operator=(const V1Scorer&) = delete;

    std::size_t frame_bytes() const override { return frame_bytes_; }

    void add(std::span<const std::uint8_t> reference, std::span<const std::uint8_t> distorted) override;
    void add_planes(const FramePlanes& reference, const FramePlanes& distorted) override;

    // Whether the next pair given is scored (every n_subsample-th): the
    // distorted frame of one that is not is not read (motion reads the
    // source's alone), and may be given as no planes.
    bool scores_next() const;

    // Scores one more pair held by the decoders, for a scorer made with
    // `shared`. The CPU copies none of it.
    void add_decoded(GpuFrameStream& reference, int reference_slot, GpuFrameStream& test, int test_slot);

    // Before the first pair, for a scorer made with `shared` alone: whether it
    // may take add_decoded_mixed's pairs, or why not (in `why`): not where the
    // engine reads or converts the decoder's pictures, nor with an engine that
    // takes no planes the CPU writes, nor where libvmaf's CPU extractors read
    // the pictures in system memory too. SpEED's chroma then goes through the
    // engine's host memory, as the CPU cannot write the decoder's shared one.
    bool start_mixed(std::string& why);

    // Scores one more pair of which `gpu` (the decoder the scorer was made
    // with as `shared`) holds one video's picture, copied on the GPU into the
    // engine's memory, and the other video's, `host`'s side, is in system
    // memory at `cpu`, written there by the CPU. The source's is read on
    // every pair (motion), the test video's only where the pair is scored
    // (`cpu` may then be no planes). After start_mixed.
    void add_decoded_mixed(VulkanScorer::HostSide host, const FramePlanes& cpu, GpuFrameStream& gpu, int gpu_slot);

    // Whether the engine calculates SpEED: not with `gpu_speed` false, nor
    // where the engine does not take the model's options for it. libvmaf's
    // CPU code then does.
    bool calculates_speed() const;

    // Whether the engine reads the decoders' pictures where they are.
    bool pictures() const;

    // In pictures mode, gives `stream`'s `slot`, which the pairs given so far
    // no longer need, back once the engine has read it: after the last frame
    // given, or for a source picture (`reference`) after the next frame too,
    // because the next frame's motion feature reads it.
    void release_later(GpuFrameStream& stream, int slot, bool reference);

    // Whether convert_on_gpu may be asked for, or why not (in `why`): not
    // where libvmaf's CPU extractors read the converted pictures (CAMBI or
    // SpEED off the GPU), nor with an engine without the conversion.
    bool can_convert_on_gpu(std::string& why) const;

    // For HDR VMAF, before the first pair: has the engine convert each pair
    // given from here on with `plans` (libvmaf's vmaf_picture_convert_gpu_plan,
    // the source's then the test video's) before scoring it, so that the
    // pairs given are the videos' own 4:2:0 pictures, 16-bit samples; for a
    // scorer made with `shared`, add_decoded then has the decoders copy all
    // three planes of each picture on the GPU. False, with why in `why`,
    // where the engine refuses the plans; the scorer must then not be used.
    bool convert_on_gpu(const std::array<std::span<const std::uint32_t>, 2>& plans, std::string& why);

    // Whether it was made with `shared` (it takes add_decoded's pairs, not
    // add_planes').
    bool shares_decoders() const;

    // With convert_on_gpu: one picture of side `side` (0 the source) converted
    // by the GPU into the three planes at `out`, to be checked against
    // libvmaf's conversion.
    void test_convert(int side, const std::array<const std::uint16_t*, 3>& planes,
                      const std::array<std::ptrdiff_t, 3>& strides, const std::array<std::uint16_t*, 3>& out,
                      const std::array<std::ptrdiff_t, 3>& out_strides);

    // The features of the frames scored. Call it once every frame has been
    // given.
    V1Features features();

    // The frames scored, and the model's scores for them (as `name`),
    // predicted by libvmaf and rounded as its JSON log rounds them.
    PairScores finish() override;

private:
    struct State;
    std::unique_ptr<State> state_;
    std::size_t frame_bytes_ = 0;
};

}  // namespace vml
