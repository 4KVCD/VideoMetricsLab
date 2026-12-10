#include "vml/vmaf_v1_gpu.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <filesystem>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "vmaf_v1_parts.h"
#include "vml/app_log.h"
#include "vml/geometry.h"
#include "vml/gpu_decoders.h"
#include "vml/gpu_frames.h"
#include "vml/libvmaf.h"
#include "vml/libvmaf_cpu.h"
#include "vml/pair_scorer.h"
#include "vml/platform/machine.h"
#include "vml/platform/this_process.h"
#include "vml/threads.h"
#include "vml/vmaf_v1_features.h"
#include "vml/vmaf_v1_model_options.h"
#include "vml/vmaf_vulkan.h"

namespace vml {

using namespace v1_parts;

namespace {

const app_log::Logger logger("vml.vmaf_v1_gpu");

// What vv_v1_cambi and vv_v1_speed answer for options they do not
// calculate: libvmaf's CPU code calculates that feature.
constexpr int unsupported_options = -4;

// The flag of a context that reads the decoders' pictures where they left
// them (vv_pictures).
constexpr int pictures_flag = 1 << 2;

// An option as Python's bool() takes it.
bool option_truthy(const Options& value) {
    if (value.is_boolean()) {
        return value.get<bool>();
    }
    if (value.is_number()) {
        return value.get<double>() != 0.0;
    }
    if (value.is_string() || value.is_array() || value.is_object()) {
        return !value.empty();
    }
    return false;
}

}  // namespace

std::string v1_library_build() {
    return "libvmaf-fast " + libvmaf_fast_version() + " (Vulkan: ADM3, motion3, CAMBI, SpEED)";
}

struct V1Scorer::State {
    const Libvmaf& library = libvmaf();
    const VulkanEngine& engine = vulkan_engine();
    std::filesystem::path model;
    std::string name;
    unsigned step = 1;
    unsigned count = 0;
    int frame_width = 0;
    int frame_height = 0;
    std::size_t sample = 1;
    PackedFrame packed;  // add's frames
    const FeatureNames* names = nullptr;
    VulkanContext* gpu = nullptr;
    VmafContext* cpu = nullptr;  // libvmaf's extractors, for the features the GPU does not calculate
    std::optional<SharedSlots> shared;
    // The features the GPU calculates beyond ADM3 and motion3.
    std::set<std::string> on_gpu;
    // Where a decoder handing frames over puts its chroma planes in each
    // shared buffer: from `offset`, `spacing` bytes apart, rows `stride`
    // bytes apart. Nothing: they go through the engine's host memory.
    struct SharedChroma {
        std::uint64_t offset = 0;
        std::uint32_t spacing = 0;
        std::uint32_t stride = 0;
    };
    std::optional<SharedChroma> shared_chroma;
    // The decoder whose copies into the shared buffers the GPU, rather than
    // this thread, waits for (through its timeline semaphore, imported), and
    // those sharing its memory (waits_for); nullptr for none. This thread
    // then goes on to the next pair at once.
    const GpuFrameStream* after = nullptr;
    // Whether the engine reads the decoders' pictures where they are
    // (vv_pictures).
    bool pictures = false;
    // Whether the engine converts each pair before scoring it (convert_on_gpu).
    bool converting = false;
    // Whether one video of each pair is the decoder's, the other's written by
    // the CPU (start_mixed).
    bool mixed = false;
    // Converting a decoder's pictures: where in a slot's shared buffer each
    // side's planes go (the source's, then the test video's Y, U and V), rows
    // packed.
    struct SourcePlane {
        std::uint64_t offset = 0;
        std::int64_t pitch = 0;
    };
    std::array<std::array<SourcePlane, 3>, 2> convert_sources{};
    // The decoders' slots given back through release_later that the engine
    // may still read: the last frame that reads each, its stream and slot.
    struct Held {
        long long last = 0;
        GpuFrameStream* stream = nullptr;
        int slot = 0;
    };
    std::deque<Held> held;
    // libvmaf's pictures page-locked for the decoder that downloads into
    // them, or nullptr for those it could not lock.
    std::map<void*, GpuFrameStream*> pinned;
    // Mixed pairs (start_mixed): the engine's chroma staging of each slot,
    // page-locked for NVIDIA's decoder, which downloads into it, or nullptr where it
    // could not lock it (a download into memory CUDA has not locked is copied
    // a second time by its driver, on the CPU: VMAF v1 of a 1080p film scored
    // 8 % slower on an RTX 5090 that way); and the thread that waits
    // for the decoder's copies while this one writes the other video's planes.
    std::map<void*, GpuFrameStream*> pinned_staging;
    std::optional<SideThread> side;

    bool cpu_features() const { return cpu != nullptr; }

    // Page-locks a slot's chroma staging (its four planes, `planes` from
    // chroma_staging) for `stream` the first time the slot comes round.
    void pin_staging(const std::array<std::uint8_t*, 4>& planes, std::uint32_t stride, std::size_t rows,
                     GpuFrameStream& stream) {
        if (pinned_staging.contains(planes[0])) {
            return;
        }
        const std::uint64_t bytes =
            static_cast<std::uint64_t>(planes[3] - planes[0]) + static_cast<std::uint64_t>(stride) * rows;
        const bool locked = stream.pin(planes[0], bytes);
        const auto unlocked = [](const auto& slot) { return slot.second == nullptr; };
        if (!locked && std::ranges::none_of(pinned_staging, unlocked)) {  // said once
            logger.info("VMAF v1 with the GPU: the " + stream.backend() +
                        " decoder could not page-lock the scorer's chroma memory; its driver copies each download "
                        "again on the CPU");
        }
        pinned_staging[planes[0]] = locked ? &stream : nullptr;
    }

    // Whether the engine waits for `stream`'s copies (after).
    bool waits_for(const GpuFrameStream& stream) const {
        return after != nullptr && (after == &stream || after->shares_gpu_memory_with(stream));
    }

    void check(int error, const std::string& what) const { check_vulkan(engine, error, what); }

    // CAMBI on the GPU, where the engine and the model's options allow.
    void start_cambi_on_gpu(const ModelOptions& options) {
        if (engine.v1_cambi == nullptr || engine.v1_cambi_scores == nullptr) {
            return;
        }
        if (const std::optional<std::array<double, 9>> cambi = cambi_gpu_options(options.at(v1_cambi))) {
            const int code = engine.v1_cambi(gpu, cambi->data());
            if (code == 0) {
                on_gpu.insert(v1_cambi);
            } else if (code != unsupported_options) {
                check(code, "Starting CAMBI");
            }
        }
    }
    // SpEED on the GPU, where the engine and the model's options allow. Not
    // on arm64 (Apple silicon): libvmaf's SpEED there is its arm64 code (a
    // NEON covariance kernel, the filter and the decimation in one, its
    // multiplies and adds fused), which the engine, a port of its x86 code,
    // does not give bit for bit; libvmaf calculates it.
    void start_speed_on_gpu(const ModelOptions& options) {
#ifdef __aarch64__
        static_cast<void>(options);
        return;
#endif
        if (engine.v1_speed == nullptr || engine.submit_v1 == nullptr || engine.chroma_staging == nullptr ||
            engine.v1_speed_scores == nullptr) {
            return;
        }
        if (const std::optional<std::array<double, 7>> speed = speed_gpu_options(options.at(v1_speed))) {
            const int code = engine.v1_speed(gpu, speed->data());
            if (code == 0) {
                on_gpu.insert(v1_speed);
            } else if (code != unsupported_options) {
                check(code, "Starting SpEED");
            }
        }
    }
    // What the decoders' hand-over gives besides the luma: the chroma in
    // place for SpEED, and a timeline, to start after the copies: the test
    // video's decoder's, else the source's own decoder's (`reference`, where
    // it does not share the test decoder's memory). A frame waits for one
    // timeline's value, so the other decoder's copies are waited for here.
    void connect_handover(GpuFrameStream& test, GpuFrameStream* reference) {
        if (on_gpu.contains(v1_speed) && engine.shared_chroma != nullptr && test.copies_planes() &&
            (reference == nullptr || reference->copies_planes())) {
            SharedChroma chroma;
            if (engine.shared_chroma(gpu, &chroma.offset, &chroma.spacing, &chroma.stride) == 0) {
                shared_chroma = chroma;
            }
        }
        if (engine.import_timeline == nullptr || engine.commit_after == nullptr) {
            return;
        }
        for (GpuFrameStream* stream : {&test, reference}) {
            if (stream == nullptr) {
                continue;
            }
            if (void* const timeline = stream->timeline(); timeline != nullptr) {
                const bool imported = engine.import_timeline(gpu, timeline) == 0;
                platform::close_native_handle(timeline);
                if (imported) {
                    after = stream;
                    return;
                }
            }
        }
    }
    // Whether a pair's planes are downloaded from the decoders (libvmaf's
    // extractors' pictures, or SpEED's chroma where it is not copied on the
    // GPU).
    bool downloads() const {
        return cpu_features() || (on_gpu.contains(v1_speed) && !shared_chroma);
    }
    // libvmaf's CPU extractors, which run only for the features the GPU
    // does not calculate, on `threads` workers (else as many as the cores
    // allow, or three for SpEED alone), with a pool of pictures for `width`
    // x `height` x `bit_depth`.
    void start_cpu_features(const ModelOptions& options, int width, int height, int bit_depth,
                            std::optional<int> threads) {
        int workers = threads ? *threads : std::max(2, std::min(16, static_cast<int>(platform::logical_cores()) - 2));
        // SpEED's chroma alone (arm64, start_speed_on_gpu) keeps up with the
        // GPU on three: an M1 Pro scored 4K 10-bit and 1080p as fast on two
        // as on eight, and the pool of pictures for eight was 380 MB more at
        // 4K (two pictures for each worker and two more pairs).
#ifdef __aarch64__
        if (!threads && on_gpu.contains(v1_cambi) && !on_gpu.contains(v1_speed)) {
            workers = std::min(workers, 3);
        }
#endif
        LibvmafHandles handles(library);
        handles.start(workers, 1);
        use_cpu_features(library, handles.context, options, on_gpu);
        const VmafPictureConfiguration pool{
            {static_cast<unsigned>(width), static_cast<unsigned>(height), static_cast<unsigned>(bit_depth),
             VMAF_PIX_FMT_YUV420P},
            static_cast<unsigned>(2 * (workers + 2))};
        check_libvmaf(library.preallocate_pictures(handles.context, pool), "Allocating pictures");
        cpu = std::exchange(handles.context, nullptr);
    }

    ~State() {
        // The staging is the engine's memory: unlocked before the engine frees it. No download into it is under
        // way (each returns once its copy is done).
        for (const auto& [address, stream] : pinned_staging) {
            if (stream != nullptr) {
                stream->unpin(address);
            }
        }
        shared.reset();  // the decoder's imports go back before the context that allocated them
        if (gpu != nullptr) {
            engine.destroy(gpu);  // waits for its frames
        }
        release_all();
        // Locked memory is unlocked before vmaf_close frees the pictures it
        // is in: CUDA must let go of memory before it is freed. No download
        // into it is under way (each returns once its copy is done).
        for (const auto& [address, stream] : pinned) {
            if (stream != nullptr) {
                stream->unpin(address);
            }
        }
        if (cpu != nullptr) {
            library.close(cpu);  // waits for the extractors
        }
    }

    // Takes two pictures from libvmaf's pool, fills them with `fill` and
    // gives them to libvmaf as frame `index`.
    void to_libvmaf(const std::function<void(VmafPicture&, VmafPicture&)>& fill, unsigned index) {
        VmafPicture reference{};
        VmafPicture distorted{};
        check_libvmaf(library.fetch_preallocated_picture(cpu, &reference), "Taking a picture");
        if (const int error = library.fetch_preallocated_picture(cpu, &distorted); error != 0) {
            library.picture_unref(&reference);  // a picture never given back would keep vmaf_close waiting
            check_libvmaf(error, "Taking a picture");
        }
        try {
            fill(reference, distorted);
        } catch (...) {
            library.picture_unref(&reference);
            library.picture_unref(&distorted);
            throw;
        }
        // libvmaf takes both pictures, even when it fails.
        check_libvmaf(library.read_pictures(cpu, &reference, &distorted, index),
                      "Scoring frame " + std::to_string(index));
    }

    // Page-locks a picture from libvmaf's pool the first time it is used, so
    // that the decoder can write into it by itself. The pool's pictures are
    // used again and again, so each is locked once.
    void pin(VmafPicture& picture, GpuFrameStream& stream) {
        void* const address = picture.data[0];
        if (!pinned.contains(address)) {
            const std::uint64_t size = static_cast<std::uint64_t>(picture.stride[0]) * picture.h[0] +
                                       2 * static_cast<std::uint64_t>(picture.stride[1]) * picture.h[1];
            pinned[address] = stream.pin(address, size) ? &stream : nullptr;
        }
    }

    // Gives libvmaf's extractors a pair the decoders hold, as frame `count`:
    // the whole test frame (CAMBI reads its luma) and the source's chroma
    // (SpEED reads both videos' chroma; nothing here reads the source's
    // luma), downloaded straight into libvmaf's pictures.
    void to_libvmaf_decoded(GpuFrameStream& reference, int reference_slot, GpuFrameStream& test, int test_slot) {
        to_libvmaf(
            [&](VmafPicture& reference_picture, VmafPicture& distorted_picture) {
                pin(reference_picture, test);
                pin(distorted_picture, test);
                const std::array<std::int64_t, 3> pitches{distorted_picture.stride[0], distorted_picture.stride[1],
                                                          distorted_picture.stride[2]};
                test.download_planes(test_slot,
                                     {distorted_picture.data[0], distorted_picture.data[1], distorted_picture.data[2]},
                                     pitches);
                reference.download_planes(reference_slot,
                                          {nullptr, reference_picture.data[1], reference_picture.data[2]}, pitches);
            },
            count);
    }

    // Gives back the slots held by release_later that the engine is done
    // with. The engine has finished every frame up to one round of shared
    // slots back, because starting a frame in a shared slot waits for the
    // frame that used the slot before.
    void release_done() {
        const long long done = static_cast<long long>(count) - static_cast<long long>(shared->count());
        while (!held.empty() && held.front().last <= done) {
            const Held given = held.front();
            held.pop_front();
            given.stream->release(given.slot);
        }
    }

    // Gives back every slot release_later holds, once the engine is done.
    void release_all() {
        while (!held.empty()) {
            const Held given = held.front();
            held.pop_front();
            given.stream->release(given.slot);
        }
    }
};

// The ADM and motion options of a VMAF v1 model as the GPU takes them, in
// its order (vv_create_v1_ex's ten: vv_create_v1's nine, then
// adm_skip_scale0, which the HDR VMAF models set); throws for one it does not
// calculate.
std::array<double, 10> adm_motion_values(const Options& adm, const Options& motion) {
    const std::array<double, 10> values{
        option_number(option_or(adm, "adm_norm_view_dist", 3.0)),
        option_number(option_or(adm, "adm_ref_display_height", 1080)),
        option_number(option_or(adm, "adm_csf_mode", 0)),
        option_number(option_or(adm, "adm_noise_weight", 0.03125)),
        option_number(option_or(adm, "adm_dlm_weight", 1.0)),
        option_number(option_or(adm, "adm_min_val", 0.0)),
        option_number(option_or(motion, "motion_max_val", 10000.0)),
        option_truthy(option_or(motion, "motion_five_frame_window", false)) ? 1.0 : 0.0,
        option_truthy(option_or(motion, "motion_moving_average", false)) ? 1.0 : 0.0,
        option_truthy(option_or(adm, "adm_skip_scale0", false)) ? 1.0 : 0.0};
    static const std::set<std::string> adm_known{"adm_norm_view_dist", "adm_ref_display_height", "adm_csf_mode",
                                                 "adm_noise_weight",   "adm_dlm_weight",         "adm_min_val",
                                                 "adm_enhn_gain_limit", "adm_skip_scale0"};
    static const std::set<std::string> motion_known{"motion_max_val", "motion_five_frame_window",
                                                    "motion_moving_average"};
    std::set<std::string> unsupported;
    for (const auto& [key, value] : adm.items()) {
        if (!adm_known.contains(key)) {
            unsupported.insert(key);
        }
    }
    for (const auto& [key, value] : motion.items()) {
        if (!motion_known.contains(key)) {
            unsupported.insert(key);
        }
    }
    if (!unsupported.empty() || option_number(option_or(adm, "adm_enhn_gain_limit", 100.0)) != 1.0) {
        std::string listed;
        for (const std::string& key : unsupported) {
            listed += (listed.empty() ? "" : ", ") + key;
        }
        throw VmafV1Error("the model has ADM or motion options the GPU does not calculate: " + listed);
    }
    return values;
}

V1Scorer::V1Scorer(int width, int height, int bit_depth, const std::filesystem::path& model, int n_subsample,
                   std::optional<int> device, std::optional<int> threads, std::string name, GpuFrameStream* shared,
                   bool gpu_cambi, bool gpu_speed, bool pictures, GpuFrameStream* shared_reference, bool converts)
    : state_(std::make_unique<State>()) {
    State& s = *state_;
    const VulkanEngine& engine = s.engine;
    if (engine.create_v1 == nullptr || engine.features_v1 == nullptr) {
        throw VmafV1Error("the bundled Vulkan engine has no VMAF v1");
    }
    s.model = model;
    s.name = std::move(name);
    s.step = static_cast<unsigned>(std::max(1, n_subsample));
    const ModelOptions options = model_options(model);
    if (speed_too_small(options.at(v1_speed), width, height)) {
        throw VmafV1Error(std::to_string(width) + "x" + std::to_string(height) +
                          " is too small for this VMAF v1 model's SpEED feature");
    }
    s.names = &feature_names(model);
    if (!device) {
        const std::optional<VulkanDevice> chosen = chosen_vulkan_device(vulkan_devices());
        if (!chosen) {
            throw VmafV1Error("no GPU that Vulkan can calculate VMAF on");
        }
        device = chosen->index;
    }
    const std::array<double, 10> values = adm_motion_values(options.at(v1_adm3), options.at(v1_motion3));
    const bool skip_scale0 = values[9] != 0.0;
    if (skip_scale0 && engine.create_v1_ex == nullptr) {
        throw VmafV1Error("the bundled Vulkan engine has no ADM adm_skip_scale0 (HDR VMAF)");
    }
    int flags = vulkan_context_flags(shared != nullptr, shared != nullptr && shared_reference != nullptr);
    if (converts && shared != nullptr) {
        flags |= vulkan_convert_flag;
    } else if (pictures && shared != nullptr && engine.pictures != nullptr && engine.pictures_mode != nullptr) {
        flags |= pictures_flag;
    }
    s.check(engine.create_v1_ex != nullptr
                ? engine.create_v1_ex(&s.gpu, *device, width, height, bit_depth, flags, values.data(),
                                      static_cast<int>(values.size()))
                : engine.create_v1(&s.gpu, *device, width, height, bit_depth, flags, values.data()),
            "Starting Vulkan");
    if (shared != nullptr) {
        if (is_odd_size(width, height)) {
            throw VmafV1Error("an odd size is not handed over on the GPU");
        }
        s.shared.emplace(engine, s.gpu, *shared, shared_reference);
    }
    if (gpu_cambi) {
        s.start_cambi_on_gpu(options);
    }
    if (gpu_speed) {
        s.start_speed_on_gpu(options);
    }
    if (s.shared) {
        s.connect_handover(*shared, shared_reference);
    }
    s.pictures = (flags & pictures_flag) != 0 && engine.pictures_mode(s.gpu) == 1;
    if (!s.on_gpu.contains(v1_cambi) || !s.on_gpu.contains(v1_speed)) {
        s.start_cpu_features(options, width, height, bit_depth, threads);
    }
    // With two decoders that share no memory (vvdec-vulkan's among them), nothing is downloaded from them:
    // vvdec-vulkan downloads no planes into libvmaf's pictures, which here are page-locked for one decoder only.
    if (shared_reference != nullptr && s.downloads()) {
        throw VmafV1Error("the GPU does not calculate every VMAF v1 feature of two decoders' pictures it shares");
    }
    s.frame_width = width;
    s.frame_height = height;
    s.sample = bytes_per_sample(bit_depth);
    s.packed = PackedFrame(width, height, bit_depth);
    frame_bytes_ = s.packed.bytes();
}

V1Scorer::~V1Scorer() = default;

void V1Scorer::add(std::span<const std::uint8_t> reference, std::span<const std::uint8_t> distorted) {
    State& s = *state_;
    if (std::min(reference.size(), distorted.size()) < frame_bytes_) {
        throw VmafV1Error("frame " + std::to_string(s.count) + " is cut short");
    }
    add_planes(s.packed.planes(reference.data()), s.packed.planes(distorted.data()));
}

bool V1Scorer::scores_next() const { return state_->count % state_->step == 0; }

void V1Scorer::add_planes(const FramePlanes& reference, const FramePlanes& distorted) {
    State& s = *state_;
    const bool score = s.count % s.step == 0;
    int code = 0;
    if (s.on_gpu.contains(v1_speed) || s.converting) {  // the GPU needs the chroma planes too
        std::array<const std::uint8_t*, 6> planes{};
        std::array<std::ptrdiff_t, 6> strides{};
        for (std::size_t plane = 0; plane < 3; ++plane) {
            planes[plane] = reference[plane].data;
            planes[3 + plane] = distorted[plane].data;
            strides[plane] = reference[plane].stride;
            strides[3 + plane] = distorted[plane].stride;
        }
        code = s.engine.submit_v1(s.gpu, planes.data(), strides.data(), score ? 1 : 0);
    } else {
        code = s.engine.submit(s.gpu, reference[0].data, reference[0].stride, distorted[0].data, distorted[0].stride,
                               score ? 1 : 0);
    }
    if (code < 0) {
        s.check(code, "Scoring frame " + std::to_string(s.count));
    }
    if (score && s.cpu_features()) {
        // The whole test frame (CAMBI reads its luma) and the source's chroma
        // (SpEED reads both videos' chroma; nothing here reads the source's
        // luma).
        s.to_libvmaf(
            [&](VmafPicture& reference_picture, VmafPicture& distorted_picture) {
                fill_picture(reference_picture, reference, s.sample, {1, 2});
                fill_picture(distorted_picture, distorted, s.sample, {0, 1, 2});
            },
            s.count);
    }
    ++s.count;
}

void V1Scorer::add_decoded(GpuFrameStream& reference, int reference_slot, GpuFrameStream& test, int test_slot) {
    State& s = *state_;
    if (!s.shared) {
        throw std::logic_error("a decoder's pictures for a scorer that shares no memory with it");
    }
    const bool score = s.count % s.step == 0;
    const std::string what = "Scoring frame " + std::to_string(s.count);
    const SharedSlots::Next next = s.shared->next();
    if (s.pictures) {
        // The engine reads both pictures where the decoders left them.
        s.release_done();
        const GpuFrameStream::Texture ref = reference.slot_texture(reference_slot);
        const GpuFrameStream::Texture dis = test.slot_texture(test_slot);
        s.check(s.engine.pictures(s.gpu, ref.handle, ref.width, ref.height, ref.x, ref.y, dis.handle, dis.width,
                                  dis.height, dis.x, dis.y),
                what);
        s.check(s.engine.commit(s.gpu, score ? 1 : 0), what);
        if (score && s.cpu_features()) {
            s.to_libvmaf_decoded(reference, reference_slot, test, test_slot);
        }
        ++s.count;
        return;
    }
    // The copies into the shared buffers. When the engine waits for them
    // (after), this thread does not: each copy gives the value the decoder's
    // timeline reaches once it is done, else 0.
    const auto copy_luma = [&s, &next](GpuFrameStream& stream, int slot, std::uint64_t address) -> std::uint64_t {
        if (s.waits_for(stream)) {
            return stream.copy_luma_async(slot, address, next.pitch);
        }
        stream.copy_luma(slot, address, next.pitch);
        return 0;
    };
    const auto copy_planes = [&s](GpuFrameStream& stream, int slot, const std::array<std::uint64_t, 3>& addresses,
                                  const std::array<std::int64_t, 3>& pitches) -> std::uint64_t {
        if (s.waits_for(stream)) {
            return stream.copy_planes_async(slot, addresses, pitches);
        }
        stream.copy_planes(slot, addresses, pitches);
        return 0;
    };
    std::uint64_t copied = 0;
    const bool chroma_copied = !s.converting && score && s.on_gpu.contains(v1_speed) && s.shared_chroma;
    if (s.converting) {
        // Each picture's three planes where the engine converts them from:
        // the source's always (motion reads it), the test video's when the
        // pair is scored.
        const auto copy_source = [&](GpuFrameStream& stream, int slot, std::uint64_t base, std::size_t side) {
            const std::array<State::SourcePlane, 3>& places = s.convert_sources[side];
            return copy_planes(stream, slot, {base + places[0].offset, base + places[1].offset, base + places[2].offset},
                               {places[0].pitch, places[1].pitch, places[2].pitch});
        };
        copied = copy_source(reference, reference_slot, next.base, 0);
        if (score) {
            copied = std::max(copied, copy_source(test, test_slot, next.distorted_base, 1));
        }
    } else if (chroma_copied) {
        // Each picture's chroma planes go into the slot's shared buffer along
        // with its luma: one copy on the GPU per picture, at the slot's
        // address as that picture's decoder imported it. The source's U and V
        // are its first two chroma planes; the test video's the next two, or
        // the first two of its own part where each decoder has one.
        const State::SharedChroma& chroma = *s.shared_chroma;
        const auto at = [&](std::uint64_t base, std::uint64_t plane) {
            return base + chroma.offset + plane * chroma.spacing;
        };
        const std::uint64_t test_u = s.shared->parts() ? 0 : 2;
        const std::array<std::int64_t, 3> pitches{next.pitch, chroma.stride, chroma.stride};
        const std::uint64_t reference_copied = copy_planes(
            reference, reference_slot, {next.reference, at(next.base, 0), at(next.base, 1)}, pitches);
        const std::array<std::uint64_t, 3> test_planes = {next.distorted, at(next.distorted_base, test_u),
                                                          at(next.distorted_base, test_u + 1)};
        const std::uint64_t test_copied = copy_planes(test, test_slot, test_planes, pitches);
        copied = std::max(reference_copied, test_copied);
    } else {
        copied = copy_luma(reference, reference_slot, next.reference);
        if (score) {
            copied = std::max(copied, copy_luma(test, test_slot, next.distorted));
        }
    }
    if (copied != 0) {
        s.check(s.engine.commit_after(s.gpu, copied), what);
    }
    if (score && s.on_gpu.contains(v1_speed) && !chroma_copied && !s.converting) {
        // The chroma planes are downloaded into the engine's memory for them.
        std::array<std::uint8_t*, 4> chroma{};
        std::uint32_t stride = 0;
        s.check(s.engine.chroma_staging(s.gpu, chroma.data(), &stride), what);
        const std::array<std::int64_t, 3> pitches{0, stride, stride};
        reference.download_planes(reference_slot, {nullptr, chroma[0], chroma[1]}, pitches);
        test.download_planes(test_slot, {nullptr, chroma[2], chroma[3]}, pitches);
    }
    s.check(s.engine.commit(s.gpu, score ? 1 : 0), what);
    if (score && s.cpu_features()) {
        s.to_libvmaf_decoded(reference, reference_slot, test, test_slot);
    }
    ++s.count;
}

bool V1Scorer::start_mixed(std::string& why) {
    State& s = *state_;
    if (!s.shared) {
        why = "the scorer shares no memory with a decoder";
        return false;
    }
    if (s.engine.shared_host_plane == nullptr) {
        why = "this libvmaf-fast takes no host planes beside a decoder's";
        return false;
    }
    if (s.pictures || s.converting) {
        why = "the engine reads or converts the decoder's pictures";
        return false;
    }
    if (s.cpu_features()) {
        // libvmaf's extractors read the decoder's pictures in system memory as well: with its chroma downloaded
        // for the GPU too, more would cross PCIe than without the GPU's copy.
        why = "libvmaf calculates CAMBI or SpEED on the CPU";
        return false;
    }
    s.shared_chroma.reset();
    s.side.emplace();
    s.mixed = true;
    return true;
}

void V1Scorer::add_decoded_mixed(VulkanScorer::HostSide host, const FramePlanes& cpu, GpuFrameStream& gpu,
                                 int gpu_slot) {
    State& s = *state_;
    if (!s.mixed) {
        throw std::logic_error("a mixed pair for a scorer not started mixed");
    }
    const bool score = s.count % s.step == 0;
    const std::string what = "Scoring frame " + std::to_string(s.count);
    const SharedSlots::Next next = s.shared->next();
    const bool host_test = host == VulkanScorer::HostSide::distorted;
    // The source's luma on every pair (motion), the test video's on the pairs scored; SpEED's chroma on those.
    const bool cpu_luma = !host_test || score;
    const bool gpu_luma = host_test || score;
    const bool chroma = score && s.on_gpu.contains(v1_speed);
    const auto rows = static_cast<std::size_t>(s.frame_height);
    const std::size_t row_bytes = static_cast<std::size_t>(s.frame_width) * s.sample;
    const auto chroma_rows = static_cast<std::size_t>((s.frame_height + 1) / 2);
    const std::size_t chroma_bytes = static_cast<std::size_t>((s.frame_width + 1) / 2) * s.sample;
    // Where the CPU writes: the engine's host memory for the software decoder's luma, and for the chroma planes
    // (the source's U and V, then the test video's), asked for before the work is split between two threads.
    std::uint8_t* plane = nullptr;
    std::uint32_t stride = 0;
    if (cpu_luma) {
        s.check(s.engine.shared_host_plane(s.gpu, static_cast<int>(host), &plane, &stride), what);
    }
    std::array<std::uint8_t*, 4> staging{};
    std::uint32_t chroma_stride = 0;
    if (chroma) {
        s.check(s.engine.chroma_staging(s.gpu, staging.data(), &chroma_stride), what);
        // CUDA may lock memory that Vulkan mapped. A decoder that copies with Vulkan (AMD's) would import it into
        // its own device, which Vulkan does not allow (VkImportMemoryHostPointerInfoEXT): its copies then failed.
        if (gpu_decoder(gpu.backend()).cuda_copies) {
            s.pin_staging(staging, chroma_stride, chroma_rows, gpu);
        }
    }
    const std::size_t cpu_u = host_test ? 2 : 0;
    const std::size_t gpu_u = 2 - cpu_u;
    // The decoder's luma copy on the GPU and chroma download each wait for its GPU before they return (NVIDIA's
    // give the engine nothing to wait for): on the side thread, while this one copies the software decoder's planes.
    std::uint64_t copied = 0;
    s.side->both(
        [&] {
            if (gpu_luma) {
                const std::uint64_t address = host_test ? next.reference : next.distorted;
                if (s.waits_for(gpu)) {
                    copied = gpu.copy_luma_async(gpu_slot, address, next.pitch);
                } else {
                    gpu.copy_luma(gpu_slot, address, next.pitch);
                }
            }
            if (chroma) {
                gpu.download_planes(gpu_slot, {nullptr, staging[gpu_u], staging[gpu_u + 1]},
                                    {0, chroma_stride, chroma_stride});
            }
        },
        [&] {
            if (cpu_luma) {
                copy_rows(cpu[0], row_bytes, rows, plane, stride);
            }
            if (chroma) {
                copy_rows(cpu[1], chroma_bytes, chroma_rows, staging[cpu_u], chroma_stride);
                copy_rows(cpu[2], chroma_bytes, chroma_rows, staging[cpu_u + 1], chroma_stride);
            }
        });
    if (copied != 0) {
        s.check(s.engine.commit_after(s.gpu, copied), what);
    }
    s.check(s.engine.commit(s.gpu, score ? 1 : 0), what);
    ++s.count;
}

bool V1Scorer::pictures() const { return state_->pictures; }

void V1Scorer::release_later(GpuFrameStream& stream, int slot, bool reference) {
    State& s = *state_;
    s.held.push_back({static_cast<long long>(s.count) - 1 + (reference ? 1 : 0), &stream, slot});
}

bool V1Scorer::can_convert_on_gpu(std::string& why) const {
    const State& s = *state_;
    if (s.cpu_features()) {
        why = "libvmaf's CPU code calculates CAMBI or SpEED here, from the converted pictures";
        return false;
    }
    if (s.engine.v1_convert == nullptr || s.engine.test_convert == nullptr) {
        why = "the bundled Vulkan engine has no picture conversion";
        return false;
    }
    return true;
}

bool V1Scorer::convert_on_gpu(const std::array<std::span<const std::uint32_t>, 2>& plans, std::string& why) {
    State& s = *state_;
    if (!can_convert_on_gpu(why)) {
        return false;
    }
    const std::array<const std::uint32_t*, 2> words{plans[0].data(), plans[1].data()};
    const std::array<std::size_t, 2> counts{plans[0].size(), plans[1].size()};
    if (s.shared && s.engine.convert_source == nullptr) {
        why = "the bundled Vulkan engine converts no decoder's pictures";
        return false;
    }
    const auto refused = [&s, &why] {
        const char* said = s.engine.error();
        why = std::string("the Vulkan engine refused the conversion: ") + (said != nullptr ? said : "");
        return false;
    };
    if (s.engine.v1_convert(s.gpu, words.data(), counts.data()) != 0) {
        return refused();
    }
    if (s.shared) {
        for (int side = 0; side < 2; ++side) {
            for (int plane = 0; plane < 3; ++plane) {
                std::uint32_t width = 0;
                std::uint32_t height = 0;
                State::SourcePlane& place = s.convert_sources[side][plane];
                if (s.engine.convert_source(s.gpu, side, plane, &place.offset, &width, &height) != 0) {
                    return refused();
                }
                place.pitch = static_cast<std::int64_t>(width) * 2;
            }
        }
    }
    s.converting = true;
    return true;
}

bool V1Scorer::shares_decoders() const { return state_->shared.has_value(); }

void V1Scorer::test_convert(int side, const std::array<const std::uint16_t*, 3>& planes,
                            const std::array<std::ptrdiff_t, 3>& strides, const std::array<std::uint16_t*, 3>& out,
                            const std::array<std::ptrdiff_t, 3>& out_strides) {
    State& s = *state_;
    s.check(s.engine.test_convert(s.gpu, side, planes.data(), strides.data(), out.data(), out_strides.data()),
            "Converting a picture on the GPU");
}

V1Features V1Scorer::features() {
    State& s = *state_;
    s.check(s.engine.flush(s.gpu), "Scoring");
    V1Features result;
    for (unsigned frame = 0; frame < s.count; frame += s.step) {
        result.frames.push_back(frame);
    }
    constexpr double missing = std::numeric_limits<double>::quiet_NaN();
    std::vector<double> rows(static_cast<std::size_t>(s.count) * 6);
    if (s.count != 0) {
        if (s.cpu_features()) {
            check_libvmaf(s.library.read_pictures(s.cpu, nullptr, nullptr, 0), "Finishing");
        }
        s.check(s.engine.features_v1(s.gpu, rows.data(), s.count), "Reading the features");
    }
    // A column of `values`, `width` values per frame, at `column`, for the
    // frames scored.
    const auto pick = [&result](const std::vector<double>& values, std::size_t width, std::size_t column) {
        std::vector<double> picked;
        picked.reserve(result.frames.size());
        for (const unsigned frame : result.frames) {
            picked.push_back(values[frame * width + column]);
        }
        return picked;
    };
    result.values[v1_adm3] = pick(rows, 6, 0);
    result.values[v1_motion3] = pick(rows, 6, 3);
    if (s.on_gpu.contains(v1_speed)) {
        std::vector<double> speed(static_cast<std::size_t>(s.count) * 3, missing);
        if (s.count != 0) {
            s.check(s.engine.v1_speed_scores(s.gpu, speed.data(), s.count), "Reading SpEED");
        }
        result.values[v1_speed] = pick(speed, 3, 2);  // speed_chroma_uv_score
    }
    if (s.on_gpu.contains(v1_cambi)) {
        std::vector<double> cambi(s.count, missing);
        if (s.count != 0) {
            s.check(s.engine.v1_cambi_scores(s.gpu, cambi.data(), s.count), "Reading CAMBI");
        }
        result.values[v1_cambi] = pick(cambi, 1, 0);
    }
    for (const auto& [feature, name] : s.names->cpu) {
        if (s.on_gpu.contains(feature)) {
            continue;
        }
        std::vector<double>& column = result.values[feature];
        for (const unsigned frame : result.frames) {
            double value = 0;
            check_libvmaf(s.library.feature_score_at_index(s.cpu, name.c_str(), &value, frame),
                          "Reading frame " + std::to_string(frame));
            column.push_back(value);
        }
    }
    return result;
}

PairScores V1Scorer::finish() {
    State& s = *state_;
    PairScores result;
    if (s.count == 0) {
        s.release_all();
        result.by_metric.emplace_back(s.name, std::vector<double>());
        return result;
    }
    const V1Features measured = features();
    s.release_all();  // the engine has finished every frame
    result.by_metric.emplace_back(s.name, predict_v1(s.model, measured));
    result.frames = measured.frames;
    return result;
}

}  // namespace vml
