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
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "vml/cancel.h"
#include "vml/gpu_vmaf.h"
#include "vml/libvmaf.h"
#include "vml/pair_scorer.h"
#include "vml/threads.h"
#include "vml/vmaf_cuda.h"
#include "vml/vmaf_vulkan.h"
#include "vml/video.h"

namespace vml {

// VMAF v1 could not be calculated with the GPU; FFmpeg's libvmaf then
// calculates it on the CPU.
class VmafV1Error : public LibvmafError {
public:
    using LibvmafError::LibvmafError;
};

// libvmaf's names for VMAF v1's four features, as its models list them.
inline constexpr const char* v1_adm3 = "VMAF_integer_feature_adm3_score";
inline constexpr const char* v1_motion3 = "VMAF_integer_feature_motion3_score";
inline constexpr const char* v1_cambi = "Cambi_feature_cambi_score";
inline constexpr const char* v1_speed = "Speed_chroma_feature_speed_chroma_uv_score";

// What a score calculated this way records as having calculated it (its
// provenance): "libvmaf-fast v1 (Vulkan: ADM3, motion3, CAMBI, SpEED)".
std::string v1_library_build();

// vv_v1_cambi's nine numbers for CAMBI with these libvmaf options (name,
// value), or nothing when one is an option the GPU does not calculate (the
// enc_* and src_* sizes among them): libvmaf then calculates CAMBI.
std::optional<std::array<double, 9>> cambi_gpu_values(const std::vector<std::pair<std::string, std::string>>& options);

// The frames scored, and each of the four features' values for them (by
// the names above).
struct V1Features {
    std::vector<unsigned> frames;
    std::map<std::string, std::vector<double>> values;
};

// Calculates VMAF v1 of frame pairs given in order: 4:2:0 frames packed as
// FFmpeg's rawvideo writes them (add) or as planes wherever they are
// (add_planes), at `bit_depth` bits (16-bit little-endian samples above 8
// bits), with their chroma, which SpEED reads.
class V1Scorer : public PairScorer {
public:
    // `model` is the model's file. Every `n_subsample`th frame is scored.
    // `device` is Vulkan's number for the GPU (nothing: the best);
    // `threads`, libvmaf's for CAMBI and SpEED on the CPU (nothing: as many
    // as the cores allow). With `shared`, the frames come from that decoder
    // on the GPU (add_decoded): the lumas, and the chroma SpEED reads, are
    // copied on the GPU into memory the decoder and Vulkan share, and the
    // planes libvmaf's extractors read are downloaded straight into their
    // pictures. `gpu_cambi` and `gpu_speed` false calculate those two with
    // libvmaf's CPU code even where the engine could. `pictures` means the
    // decoders give their pictures as textures (GpuFrameStream::
    // gives_textures): the engine then reads them where they are, without
    // copying them, if it can, and pictures() says whether it does; each
    // pair's slots are then given back through release_later.
    // `shared_reference` is the source's decoder where it does not share the
    // test decoder's GPU memory (SharedSlots): the engine must then calculate
    // every feature itself from the planes copied on the GPU, as nothing is
    // downloaded from the decoders (VmafV1Error otherwise). `converts`, with
    // `shared`: the pictures are to be converted (convert_on_gpu, which must
    // then be asked for before the first pair). Throws VmafV1Error (or
    // VmafVulkanError, LibvmafError).
    V1Scorer(int width, int height, int bit_depth, const std::filesystem::path& model, int n_subsample = 1,
             std::optional<int> device = std::nullopt, std::optional<int> threads = std::nullopt,
             std::string name = "vmaf_v1", GpuFrameStream* shared = nullptr, bool gpu_cambi = true,
             bool gpu_speed = true, bool pictures = false, GpuFrameStream* shared_reference = nullptr,
             bool converts = false);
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

// The model's scores for its four features' values, predicted by libvmaf
// itself. Throws VmafV1Error, LibvmafError.
std::vector<double> predict_v1(const std::filesystem::path& model, const V1Features& features);

// VMAF v1 of frames in memory with libvmaf's CPU code alone: the frames
// scored and the features' values, and the scores rounded as V1Scorer
// rounds them. The probe and the tests hold V1Scorer to it.
struct V1Reference {
    V1Features features;
    std::vector<double> scores;
};
V1Reference v1_cpu_reference(const std::filesystem::path& model, int width, int height, int bit_depth,
                             const std::vector<std::vector<std::uint8_t>>& reference,
                             const std::vector<std::vector<std::uint8_t>>& distorted, int n_subsample = 1,
                             int threads = 0);

// The probe's frame pairs (reference frames, distorted frames), at 960x720:
// textured and moving, the test frames blurred and noisy, made with integer
// arithmetic only, so they are the same bytes on every PC, and the Python
// app's own.
VulkanProbeFrames v1_probe_frames(int bits, int count = 4);
inline constexpr int v1_probe_width = 960, v1_probe_height = 720;

// Feeds the same frames to a run's GPU scorers: the Vulkan engine's or
// libvmaf's CUDA code for VMAF v0.6.1 and NEG, and V1Scorer for VMAF v1
// (the Python app's MultiScorer).
class MultiScorer : public PairScorer {
public:
    // `models` as gpu_models gives them, VMAF v1's entry ("vmaf_v1") with
    // its model's "path=<file>". VMAF v0.6.1 and NEG are scored by
    // `backend`: "vulkan" on Vulkan's GPU `device` (nothing: the best), or
    // "cuda" by libvmaf's CUDA code, with VMAF v1 on the best GPU. `shared`,
    // `pictures` and `shared_reference` as V1Scorer's (`shared_reference`
    // with "vulkan" only).
    MultiScorer(int width, int height, int bit_depth, const GpuModels& models, int n_subsample,
                const std::string& backend, std::optional<int> device, GpuFrameStream* shared = nullptr,
                bool pictures = false, GpuFrameStream* shared_reference = nullptr);
    ~MultiScorer() override;

    std::size_t frame_bytes() const override;
    void add(std::span<const std::uint8_t> reference, std::span<const std::uint8_t> distorted) override;
    void add_planes(const FramePlanes& reference, const FramePlanes& distorted) override;

    // Whether a scorer reads the next pair's distorted frame: only on a
    // scored frame (every n_subsample-th), but libvmaf's CUDA code takes
    // every one. One not read may be given as no planes.
    bool reads_next_distorted() const;

    // Scores one more pair held by the decoders, without a copy through the
    // CPU (for scorers made with `shared`).
    void add_decoded(GpuFrameStream& reference, int reference_slot, GpuFrameStream& test, int test_slot);

    // V1Scorer::start_mixed and add_decoded_mixed for every scorer (VMAF
    // v0.6.1's and NEG's through VulkanScorer::add_shared_mixed): not with
    // libvmaf's CUDA code.
    bool start_mixed(std::string& why);
    void add_decoded_mixed(VulkanScorer::HostSide host, const FramePlanes& cpu, GpuFrameStream& gpu, int gpu_slot);

    // Whether VMAF v1's scorer reads the decoders' pictures where they are;
    // the decoders' slots are then given back through release_later.
    bool pictures() const;

    // In pictures mode, V1Scorer::release_later.
    void release_later(GpuFrameStream& stream, int slot, bool reference);

    // The frames scored, and every scorer's scores for them, VMAF v0.6.1's
    // and NEG's before VMAF v1's.
    PairScores finish() override;

private:
    // VMAF v0.6.1's and NEG's, one or neither.
    std::unique_ptr<VulkanScorer> vulkan_;
    std::unique_ptr<CudaScorer> cuda_;
    std::unique_ptr<V1Scorer> v1_;
    // A frame's luma rows: their bytes, and how many (add_decoded_mixed's
    // writes for VulkanScorer).
    std::size_t luma_row_bytes_ = 0;
    std::size_t luma_rows_ = 0;
    // Runs VMAF's copies beside VMAF v1's where two decoders copy into both
    // (shared_reference); null otherwise.
    std::unique_ptr<SideThread> side_;
};

// score_decoded (gpu_vmaf.h) for a run with VMAF v1: both videos decoded in
// this process as whole frames, because SpEED reads the chroma; with
// NVIDIA's decoder for both, or AMD's with Vulkan, the planes stay on the
// GPU, and the software decoder's are read where it holds them. Where one
// video has such a GPU decoder and the other the software decoder, the GPU
// decoder still copies its planes on the GPU and the CPU writes only the
// other video's (the mixed route). A VVC video
// is decoded on the GPU by vvdec-vulkan as score_decoded's are, its pictures
// copied by the GPU into host memory. Throws as score_decoded does, and
// VmafV1Error.
PairScores score_decoded_v1(const VideoInfo& source, const VideoInfo& distorted,
                            const std::optional<CropBox>& source_crop, const std::optional<CropBox>& distorted_crop,
                            const GpuPlan& plan, int n_subsample, const FrameRange& range,
                            long long total_frames, const std::string& scale_algorithm,
                            const std::pair<std::string, std::string>& decoders, const std::string& ffmpeg,
                            const std::string& ffprobe, bool want_vvdec,
                            const std::function<void()>& on_vvdec_opening,
                            const std::function<void(long long, long long, double)>& on_progress,
                            const CancelToken& cancel);

// Whether VMAF v1 is calculated with the GPU on this PC, and what the GPU
// is or why not.
struct V1Probe {
    bool available = false;
    std::string text;
    // The check crashed, failed with an error or gave wrong values, rather
    // than finding no GPU that calculates VMAF v1.
    bool failed = false;
};

// The check of the GPU, in this process: the Vulkan check of the shaders
// VMAF v0.6.1 shares with it, then the four features of a few frames at 8
// and at 10 bits, with the five-frame motion window, held to libvmaf's CPU
// values to the last bit. A driver that compiles a shader wrongly gives
// wrong scores, not an error.
V1Probe probe_v1();

// probe_v1's answer, found once, in a process of its own where a program to
// run it is set (isolated.h), under `cancel` (as gpu_vmaf_backend's).
V1Probe v1_available(const CancelToken& cancel);
// Whether v1_available would answer now, without probing or waiting for a
// probe in progress.
bool v1_probe_ready();

// Whether a run's VMAF v1 is calculated with the GPU: `model` (its
// "path=<file>", or empty while Auto is not yet resolved) is a VMAF v1 model,
// `size`, where known, leaves SpEED blocks to score, and the GPU passed its
// check. Where that check failed (V1Probe::failed), why goes to
// `check_failure`, where given. The check runs under `cancel`.
bool v1_on_gpu(const std::string& model, std::optional<std::pair<int, int>> size, const CancelToken& cancel,
               std::string* check_failure = nullptr);

// Why VMAF v1 with `model` (its "path=<file>") cannot score pictures of
// `width` x `height`, the size compared: its SpEED feature has no block to
// score. libvmaf refuses such a picture on every route (upstream libvmaf, as
// FFmpeg's, reads past its buffers instead), so a run fails VMAF v1 alone
// with this reason before scoring anything. Nothing where VMAF v1 can score
// that size, or `model` is not a VMAF v1 model file.
std::optional<std::string> vmaf_v1_size_refusal(const std::string& model, int width, int height);

}  // namespace vml
