// VMAF and VMAF NEG on the GPU: which runs score them there (VMAF v1 with
// them, vmaf_v1_gpu.h), the check of the GPU, and the frames' way to the
// scorer (the Vulkan engine, vmaf_vulkan.h, or libvmaf's CUDA code,
// vmaf_cuda.h), from one FFmpeg per video or from the app's own decoders,
// paired frame N with frame N. A port of the parts of
// vmaf_app/core/vmaf_gpu.py and vmaf_vulkan.py the C++ app has so far. Not
// yet: FFmpeg pairing them (VML_VMAF_PIPES=canvas).
#pragma once

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <nlohmann/json.hpp>

#include "vml/cancel.h"
#include "vml/libvmaf_cpu.h"
#include "vml/threads.h"
#include "vml/video.h"
#include "vml/vmaf_hdr.h"
#include "vml/vmaf_vulkan.h"

namespace vml {

struct DecodePlan;
struct PairRequest;  // pair_pass.h

// The models a run scores on the GPU: each metric's key ("vmaf",
// "vmaf_neg") with the libvmaf model it is scored with ("vmaf_v0.6.1"), and
// VMAF v1's ("vmaf_v1") with its model's "path=<file>".
using GpuModels = std::vector<std::pair<std::string, std::string>>;

// The models of VMAF, NEG and VMAF v1 a run scores on the GPU, or none.
// VMAF with a custom model file is calculated on the CPU, and so is NEG
// beside it. `model` is the run's model= value ("version=vmaf_v0.6.1");
// `model_v1`, VMAF v1's "path=<file>".
GpuModels gpu_models(bool compute_vmaf, bool compute_vmaf_neg, const std::string& model,
                     bool compute_vmaf_v1 = false, const std::string& model_v1 = "");

// What scores VMAF on this PC's GPU (GpuVmafBackend): the Vulkan engine,
// libvmaf's CUDA code (an NVIDIA GPU whose Vulkan cannot), or none (the CPU
// scores VMAF).
enum class GpuApi { none, vulkan, cuda };

// As the log writes it ("the vulkan VMAF probe failed").
constexpr std::string_view gpu_api_text(GpuApi api) {
    switch (api) {
    case GpuApi::vulkan:
        return "vulkan";
    case GpuApi::cuda:
        return "cuda";
    case GpuApi::none:
        break;
    }
    return "none";
}

// How a GpuPlan scores its frames: VMAF v0.6.1 and NEG with the Vulkan engine
// or libvmaf's CUDA code (VMAF v1 is Vulkan's on every GPU); PSNR, SSIM and
// XPSNR with libvmaf's CPU extractors (libvmaf_cpu.h), which take their
// frames the same way; or HDR VMAF (HdrScorer), whole frames.
enum class PlanRoute { vulkan, cuda, cpu, hdr };

// As the plan's JSON, the log and a score's implementation ("libvmaf/cuda")
// write it.
constexpr std::string_view plan_route_text(PlanRoute route) {
    switch (route) {
    case PlanRoute::cuda:
        return "cuda";
    case PlanRoute::cpu:
        return "cpu";
    case PlanRoute::hdr:
        return "hdr";
    case PlanRoute::vulkan:
        break;
    }
    return "vulkan";
}

// The route plan_route_text() writes as `text`; nothing for other text.
constexpr std::optional<PlanRoute> plan_route_named(std::string_view text) {
    for (const PlanRoute route : {PlanRoute::vulkan, PlanRoute::cuda, PlanRoute::cpu, PlanRoute::hdr}) {
        if (text == plan_route_text(route)) {
            return route;
        }
    }
    return std::nullopt;
}

// JSON holds a route as its words (plan_route_text); reading other text throws
// std::invalid_argument.
inline void to_json(nlohmann::json& json, PlanRoute route) { json = plan_route_text(route); }
inline void from_json(const nlohmann::json& json, PlanRoute& route) {
    const std::string text = json.get<std::string>();
    const std::optional<PlanRoute> named = plan_route_named(text);
    if (!named) {
        throw std::invalid_argument("Not a GPU plan's route: '" + text + "'");
    }
    route = *named;
}

// What scores VMAF on this PC's GPU: the Vulkan engine, or else libvmaf's
// CUDA code (an NVIDIA GPU whose Vulkan cannot), the first that scores VMAF
// here.
struct GpuVmafBackend {
    GpuApi backend = GpuApi::none;
    std::optional<int> device;  // Vulkan's number for the GPU
    std::string text;           // what scores it ("Vulkan on ..."), or why the GPU does not
    // With no backend: a check crashed, failed with an error or scored
    // wrongly, rather than finding no GPU that scores VMAF.
    bool check_failed = false;
};

// The GPU's answer, found once and kept. Each backend is checked in a
// process of its own where a program to run it is set (isolated.h), as the
// Python app checks it, under `cancel`: a run's own token inside a run,
// gpu_probes_token() elsewhere. A check cancelled throws Cancelled and keeps
// no answer.
GpuVmafBackend gpu_vmaf_backend(const CancelToken& cancel);
// Whether gpu_vmaf_backend would answer now, without probing or waiting for a
// probe in progress, with an answer a run keeps: not a failure the window
// asks about again (stale_failure).
bool gpu_vmaf_probe_ready();

// Whether an answer found `age` ago is one the window's next run asks about
// again: that the CPU scores VMAF (`on_cpu`), found a minute or more ago. The
// failure may have passed (a driver being updated or restarted); kept, VMAF
// would be calculated on the CPU until the app restarted.
bool stale_failure(bool on_cpu, std::chrono::steady_clock::duration age);

// The window's check before a run (off its thread): forgets such an answer,
// so that gpu_vmaf_backend asks again.
void forget_failed_gpu_vmaf_probe();

// The models a run scores on the GPU (gpu_models), or none when its VMAF is
// calculated on the CPU: VMAF set to the CPU (`enabled`), a custom model, a
// comparison deeper than 10 bits, an odd width or height (`size`, where
// known), or no GPU that scores VMAF here (gpu_vmaf_backend). VMAF v1 is
// included where the GPU calculates it (vmaf_v1_gpu.h's v1_on_gpu). What
// the GPU does not score is left out, and FFmpeg's libvmaf calculates it.
// Each metric left out because a check of the GPU failed (crashed, or gave
// an error or wrong scores) goes to `check_failures` with why, where given.
// The checks it asks for run under `cancel` (gpu_vmaf_backend); `backend`,
// where given, is gpu_vmaf_backend's answer, already asked (GpuAnswers).
GpuModels scores_on_gpu(bool compute_vmaf, bool compute_vmaf_neg, const std::string& model, bool enabled,
                        int bit_depth, std::optional<std::pair<int, int>> size, const CancelToken& cancel,
                        bool compute_vmaf_v1 = false, const std::string& model_v1 = "",
                        std::vector<std::pair<std::string, std::string>>* check_failures = nullptr,
                        const GpuVmafBackend* backend = nullptr);

// What a run scores outside FFmpeg, and how (the Python app's _GpuPlan):
// VMAF, NEG and VMAF v1 on the GPU, or PSNR, SSIM and XPSNR with libvmaf's
// CPU extractors, or HDR VMAF in the app (vmaf_hdr.h).
struct GpuPlan {
    // With PlanRoute::cpu: each metric's key with itself; with hdr:
    // "vmaf_hdr" with its model's file.
    GpuModels models;
    int width = 0;     // the size and depth frames are compared at
    int height = 0;
    int bit_depth = 8;
    // Vulkan's number for the GPU; -1 for the best one, for VMAF v1 where
    // the Vulkan engine does not score VMAF v0.6.1.
    int device = 0;
    PlanRoute backend = PlanRoute::vulkan;
    // With HDR VMAF (backend "hdr", or "vmaf_hdr" in `beside`): how the
    // videos' pictures are coded (hdr_colours), its model's file, and its
    // libvmaf threads.
    HdrColours hdr_colours;
    std::string hdr_model_file;
    int hdr_threads = 0;
    // The GPU its features go on (HdrScorer's `gpu`: Vulkan's number, -1 for
    // the best one), or nothing for libvmaf's on the CPU.
    std::optional<int> hdr_gpu;
    // What is scored beside the plan's own metrics from the frames decoded for
    // them (a run that decodes each video once for all): PSNR, SSIM and XPSNR
    // with libvmaf's CPU extractors, and "vmaf_hdr", HDR VMAF (HdrScorer).
    // `threads` and `frame_rate` are the CPU extractors'.
    std::vector<std::string> beside;
    int threads = 0;     // the CPU extractors' libvmaf threads
    int frame_rate = 0;  // XPSNR's, in whole frames per second
    CambiInput cambi;    // CAMBI's test video (libvmaf_cpu.h)
    // The GPU the CPU metrics' CIEDE2000, CAMBI and MS-SSIM go on (CpuScorer's `gpu`:
    // Vulkan's number, -1 for the one VMAF runs on) where the Vulkan engine
    // scores this PC's GPU VMAF, or nothing (cpu_plan); not those of them set to the CPU (`kept_on_cpu`:
    // kept_on_cpu_of).
    std::optional<int> extra_gpu;
    std::vector<std::string> kept_on_cpu;
    // With VMAF YUV's U and V among the CPU metrics: the run's VMAF model
    // (its model= value), and whether they go on extra_gpu too, where the
    // Vulkan engine scores this PC's GPU VMAF (not libvmaf's CUDA code).
    std::string vmaf_model;
    bool vmaf_on_vulkan = false;
    // Told, as each of the plan's CPU scorers starts (its own, the one beside),
    // which of its metrics the GPU calculates. Set by the process that scores
    // the plan, for its run line; not in the plan's JSON (plan_json).
    GpuMetricsReport on_gpu_metrics;
};

// HDR VMAF's scorer for a plan that scores it (GpuPlan::hdr_model_file,
// hdr_colours, hdr_threads, hdr_gpu), with HdrScorer's `shared`. Throws as
// HdrScorer does.
std::unique_ptr<HdrScorer> make_hdr_scorer(const GpuPlan& plan, int n_subsample, GpuFrameStream* shared = nullptr);

// What a pass scores beside its own metrics, from the same frames
// (GpuPlan::beside): PSNR, SSIM, XPSNR, PSNR YUV and SSIM YUV with libvmaf's
// CPU extractors (CpuScorer), HDR VMAF (HdrScorer), or both. Each scores every
// `n_subsample`th pair, as the pass's own scorers do.
class BesideScorer : public PairScorer {
public:
    // `shared` is HDR VMAF's (HdrScorer), `chroma_from_decoders` VMAF YUV's
    // (CpuScorer's, for a pass that gives every pair to add_decoded). Throws
    // LibvmafError, and std::invalid_argument for a size HDR VMAF's model
    // refuses.
    BesideScorer(const GpuPlan& plan, int n_subsample, GpuFrameStream* shared = nullptr,
                 std::optional<ChromaFromDecoders> chroma_from_decoders = std::nullopt);
    ~BesideScorer() override;
    BesideScorer(const BesideScorer&) = delete;
    BesideScorer& operator=(const BesideScorer&) = delete;

    std::size_t frame_bytes() const override;
    void add(std::span<const std::uint8_t> reference, std::span<const std::uint8_t> distorted) override;
    void add_planes(const FramePlanes& reference, const FramePlanes& distorted) override;

    // Whether it scores HDR VMAF, which reads whole pictures (its colour
    // conversion takes the chroma).
    bool reads_whole_frames() const { return hdr_ != nullptr; }

    // Whether add_decoded may be given the pairs: no HDR VMAF, or one that
    // takes them from the decoders on the GPU (HdrScorer::takes_decoded). A
    // pass otherwise gives them in system memory (HostPairs, or FFmpeg's
    // pipes).
    bool takes_decoded() const { return !hdr_ || hdr_->takes_decoded(); }

    // CpuScorer::add_decoded and HdrScorer::add_decoded.
    void add_decoded(GpuFrameStream& reference, int reference_slot, GpuFrameStream& test, int test_slot);
    // The same with CpuScorer's `also`, for a scorer without HDR VMAF
    // (std::logic_error otherwise).
    void add_decoded(GpuFrameStream& reference, int reference_slot, GpuFrameStream& test, int test_slot,
                     const std::function<void(Plane, Plane)>& also);
    // add_decoded beside `alongside`, the pass's GPU scorers taking the same
    // pair: from NVIDIA's decoders at the same time, on a thread of its own,
    // else one after the other. Returns once both are done; throws
    // `alongside`'s failure, else add_decoded's.
    void add_decoded_alongside(GpuFrameStream& reference, int reference_slot, GpuFrameStream& test, int test_slot,
                               const std::function<void()>& alongside);

    // The CPU extractors' scores, then HDR VMAF's. Throws LibvmafError when
    // the two were not scored for the same frames.
    PairScores finish() override;

    // Its CPU metrics' scorer, where it has one (what start_beside reports).
    const CpuScorer* cpu() const { return cpu_ ? &*cpu_ : nullptr; }

private:
    CpuScorer& cpu_alone();

    std::optional<CpuScorer> cpu_;
    std::unique_ptr<HdrScorer> hdr_;
    std::unique_ptr<SideThread> side_;  // add_decoded_alongside's, made at its first; last, as its jobs use the scorers
};

// Whether a pass (HDR VMAF's own) may ask for its pictures to stay on the GPU. Not with CPU metrics
// beside it: they read the frames in system memory anyway, and AMD's decoder then
// gives AMF's own download rather than Windows' decoder's pictures, the ones
// those metrics read in their own run. NVIDIA's and vvdec-vulkan's streams hand
// over whatever they are asked (GpuFrameStream).
inline bool pass_may_hand_over(const GpuPlan& plan) { return plan.beside.empty(); }

// The scorer of a plan's pass, the same whether FFmpeg decodes its videos (GpuAttempt) or the app does
// (score_decoded_cpu, score_decoded_hdr, score_decoded_v1, score_decoded_cuda, score_decoded): the CPU metrics,
// HDR VMAF, VMAF v1 (with either backend's VMAF), or VMAF with libvmaf's CUDA code or the Vulkan engine.
enum class PassKind { cpu, hdr, v1, cuda, vulkan };
PassKind pass_kind(const GpuPlan& plan);

// The same for the VMAF passes (score_decoded, score_decoded_v1), which may also hand over beside metrics that take
// the decoders' pictures on the GPU themselves: VMAF YUV's U and V (ChromaVmaf copies them from the decoders' memory,
// ChromaFromDecoders) and HDR VMAF (HdrScorer converts them there, `shared`). Where those cannot, they download
// them from the same decoders' pictures. Not beside any other metric (pass_may_hand_over). It matters for AMD's
// decoder only: NVIDIA's and vvdec-vulkan's always hand over, the others never.
bool pass_may_hand_over_beside(const GpuPlan& plan);

// Whether both videos' decoders can copy their pictures on the GPU into a
// Vulkan scorer's memory that each imports (SharedSlots with the source's
// decoder too): vvdec-vulkan's and NVIDIA's, one for each video, at least one
// vvdec-vulkan's (two NVIDIA ones share one import). AMD's and Intel's
// decoders keep their own routes. Taken only where pass_may_hand_over.
bool both_copy_on_gpu(const GpuFrameStream& test, const GpuFrameStream& reference);

// For a pair of which a GPU decoder that can copy its pictures into the Vulkan engine's memory (NVIDIA's, or AMD's
// where it hands them over: can_hand_over) decodes one video and the software decoder the other: the side whose
// pictures come from the CPU, as the GPU decoder's can then be copied on the GPU into the engine's memory
// (add_shared_mixed) instead of going down to system memory and back up. Else none. Each video's plan with its
// decoder's name (gpu_decoders.h).
std::optional<VulkanScorer::HostSide> gpu_beside_cpu(const DecodePlan& test, std::string_view test_library,
                                                     const DecodePlan& source, std::string_view source_library);

// The scorer of a plan's metrics beside its own (GpuPlan::beside), made in
// `scorer` where the plan has any (and logged, with the pass it joins), with
// BesideScorer's `shared` and `chroma_from_decoders`. Throws as BesideScorer
// does.
void start_beside(std::optional<BesideScorer>& scorer, const GpuPlan& plan, int n_subsample,
                  GpuFrameStream* shared = nullptr, std::optional<ChromaFromDecoders> chroma_from_decoders = std::nullopt);

// The pass's `scores` with those of the metrics scored beside them (if any)
// added after theirs. Throws LibvmafError when the two were not scored for
// the same frames.
void add_beside(PairScores& scores, std::optional<BesideScorer>& beside);

// FFmpeg's output options for VMAF on the GPU, the test video's FFmpeg's and
// the source's: the video's frames ([vmaf_dist] or [vmaf_ref]) as they come
// (a range's kept by the chains' heads), as YUV4MPEG into the pipe at
// `test_pipe` or `source_pipe` (GpuAttempt's).
std::pair<std::vector<std::string>, std::vector<std::string>> gpu_output_args(const std::string& test_pipe,
                                                                              const std::string& source_pipe);

// One video as FFmpeg's filter chain gives it: its frames as a YUV4MPEG
// stream (FFmpeg's yuv4mpegpipe output), or as bare frames one after the
// other (its rawvideo output), on a pipe this process serves. A thread reads
// the frames ahead into a few buffers; pull() gives them in order, and each
// is given back with release().
class StreamReader {
public:
    // How the frames come.
    enum class Framing {
        yuv4mpeg,  // a header line, then a "FRAME" line before each frame
        raw,       // nothing but the frames
    };

    // A reader of frames of `frame_bytes` each, its pipe's path ending in
    // `name`, with `buffers` buffers: the frame being used and those read
    // ahead (by default 3) before the feeder takes them. Throws
    // platform::PipeError.
    StreamReader(std::string_view name, std::size_t frame_bytes, Framing framing = Framing::yuv4mpeg,
                 std::size_t buffers = 4);
    ~StreamReader();
    StreamReader(const StreamReader&) = delete;
    StreamReader& operator=(const StreamReader&) = delete;

    // What FFmpeg writes to.
    const std::string& path() const;

    // The descriptor the FFmpeg writing to path() inherits, as
    // platform::InboundPipe::take_writer: -1 when it opens path() as a file.
    int take_writer();

    // Starts the reading thread.
    void start();

    // The next frame, or nullptr at the video's end. Throws LibvmafError
    // when the stream is not what FFmpeg writes.
    std::vector<std::uint8_t>* pull();

    // Gives a frame's buffer back for the next frame.
    void release(std::vector<std::uint8_t>* frame);

    // Says the comparison is over: whatever FFmpeg still writes is read and
    // dropped.
    void drop_rest();

    // Says FFmpeg has gone, so the reader stops waiting for more. FFmpeg
    // opens no output that got no frame, and one that never started opens
    // none: a wait for a writer that will not come ends here.
    void ffmpeg_ended();

    // Stops reading, even while waiting for FFmpeg.
    void stop();

    // Whether stop() came while the pipe was still being read: the app then
    // closed it, and an FFmpeg still writing into it fails because of that.
    bool stopped_while_reading() const;

    // Waits for the reading thread to end, and throws its error, if any.
    void join();

private:
    void read_frames();
    void read_yuv4mpeg_frames();
    void read_raw_frames();

    struct State;
    std::unique_ptr<State> state_;
};

// The app's side of one FFmpeg attempt: the pipes FFmpeg writes the two
// videos' frames to, and the thread that pairs them, frame N with frame N
// until either video ends, and has the plan's scorer score each pair: the
// Vulkan engine, libvmaf's CUDA code, or libvmaf's CPU extractors (and those
// beside the GPU's, GpuPlan::beside).
class GpuAttempt {
public:
    // Opens the pipes and starts building the plan's scorer on the thread
    // that will feed it, so that the FFmpegs can start meanwhile. Throws
    // platform::PipeError.
    GpuAttempt(const GpuPlan& plan, int n_subsample);
    ~GpuAttempt();
    GpuAttempt(const GpuAttempt&) = delete;
    GpuAttempt& operator=(const GpuAttempt&) = delete;

    // FFmpeg's output options for the test video's FFmpeg and the source's:
    // the video's frames ([vmaf_dist] or [vmaf_ref]) as they come, as
    // YUV4MPEG into its pipe (gpu_output_args).
    std::pair<std::vector<std::string>, std::vector<std::string>> output_args() const;

    // The descriptors output_args's first FFmpeg (0) or second (1) inherits
    // (platform::ProcessOptions::inherited_descriptors), for the moment it
    // starts: once taken they are that FFmpeg's to close. None on Windows.
    std::vector<int> take_output_descriptors(std::size_t output);

    // Waits until the scorer is built. Throws what building it threw:
    // LibvmafError (VmafVulkanError) when the scorer cannot start. Its
    // failure also closes the pipes, so the FFmpegs end on their own.
    void wait_started() const;

    // Call once FFmpeg has ended: the scores, or nothing when FFmpeg failed
    // (the caller then retries or gives up), a video's frames cut short by
    // that included. Throws LibvmafError when the scoring failed.
    std::optional<PairScores> finish(bool ffmpeg_succeeded);

    // Whether the app closed the pipe of output_args's first FFmpeg (0, the
    // test video's) or second (1) while it could still write into it, as it
    // does to both once one video's frames stop
    // (StreamReader::stopped_while_reading).
    bool closed_pipe_of(std::size_t output) const;

private:
    void start_scorer(const GpuPlan& plan, int n_subsample);
    void feed(const GpuPlan& plan, int n_subsample);
    void feed_pairs();
    void stop();

    struct State;
    std::unique_ptr<State> state_;
};

// VMAF and NEG of a plan with the Vulkan backend (PassKind::vulkan), both
// videos decoded in this process (gpu_frames.h) instead of by FFmpeg: the
// frames GpuAttempt's FFmpegs would give, cropped, scaled and widened by the
// decoders, and paired frame N with frame N, those `range` decodes
// (score_frame_pairs). `decoders` are the source's and the test video's
// (decoders_here); `ffmpeg` copies their packets out of their containers.
// The pictures reach the Vulkan engine as choose_transport (pair_transport.h)
// decides: on the GPU where the decoders copy them into the memory the
// engine reads, otherwise written by the CPU into the memory the engine
// copies to the GPU. The metrics beside the GPU's (GpuPlan::beside) are
// scored from the same decoded pictures. A VVC video, either one, is decoded
// on the GPU by vvdec-vulkan where `want_vvdec` and it can (vvdec_chosen,
// vvdec_use), `on_vvdec_opening` called before it opens. Throws
// GpuDecodeUnavailableError before the first picture when the app cannot
// decode a video (backend() vvdec_decoder where vvdec-vulkan refused),
// GpuDecodeFailedError after it, LibvmafError (VmafVulkanError), and
// Cancelled.
PairScores score_decoded(const VideoInfo& source, const VideoInfo& distorted,
                         const std::optional<CropBox>& source_crop,
                         const std::optional<CropBox>& distorted_crop, const GpuPlan& plan,
                         int n_subsample, const FrameRange& range,
                         long long total_frames, const std::string& scale_algorithm,
                         const std::pair<std::string, std::string>& decoders, const std::string& ffmpeg,
                         const std::string& ffprobe, bool want_vvdec,
                         const std::function<void()>& on_vvdec_opening,
                         const std::function<void(long long, long long, double)>& on_progress,
                         const CancelToken& cancel);

// VMAF and NEG of a plan with libvmaf's CUDA code (PassKind::cuda), both
// videos of `request` decoded in this process (PairStreams) as score_decoded
// decodes them, luma only, by NVIDIA's decoder or the software decoder alone
// (libvmaf's CUDA code takes no other's pictures, and no metrics beside):
// NVIDIA's pictures are copied on the GPU into libvmaf's, the software
// decoder's written into the memory they are uploaded from. Throws as
// score_decoded does (std::invalid_argument for a plan with metrics beside).
PairScores score_decoded_cuda(const PairRequest& request, const GpuPlan& plan);

}  // namespace vml
