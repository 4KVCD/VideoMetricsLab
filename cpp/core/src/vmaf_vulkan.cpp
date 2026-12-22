#include "vml/vmaf_vulkan.h"

#include <algorithm>
#include <system_error>

#include "vml/app_log.h"
#include "vml/append.h"
#include "vml/gpu_choice.h"
#include "vml/gpu_decoders.h"
#include "vml/gpu_frames.h"
#include "vml/libvmaf_cpu.h"
#include "vml/model_select.h"
#include "vml/platform/system.h"
#include "vml/python_text.h"
#include "vml/sha256.h"

namespace vml {

namespace {

// Column indices in the Vulkan engine's per-frame feature row.
constexpr std::size_t vif = 0, adm2 = 4, motion2 = 5, vif_neg = 6, adm2_neg = 10;

using ModelFeatures = std::vector<std::pair<std::string, std::size_t>>;

// Maps libvmaf feature names to their column indices in the engine's output row.
const ModelFeatures& model_features(bool neg) {
    static const ModelFeatures plain{
        {"VMAF_integer_feature_adm2_score", adm2},
        {"VMAF_integer_feature_motion2_score", motion2},
        {"VMAF_integer_feature_vif_scale0_score", vif},
        {"VMAF_integer_feature_vif_scale1_score", vif + 1},
        {"VMAF_integer_feature_vif_scale2_score", vif + 2},
        {"VMAF_integer_feature_vif_scale3_score", vif + 3},
    };
    // VMAF NEG encodes the enhancement gain limit in its feature names.
    static const ModelFeatures negative{
        {"integer_adm2_egl_1", adm2_neg},
        {"VMAF_integer_feature_motion2_score", motion2},
        {"integer_vif_scale0_egl_1", vif_neg},
        {"integer_vif_scale1_egl_1", vif_neg + 1},
        {"integer_vif_scale2_egl_1", vif_neg + 2},
        {"integer_vif_scale3_egl_1", vif_neg + 3},
    };
    return neg ? negative : plain;
}

bool is_neg_model(const std::string& version) {
    return version == "vmaf_v0.6.1neg" || version == "vmaf_4k_v0.6.1neg";
}

// VkPhysicalDeviceType values for real hardware GPUs (excluding virtual/CPU renderers).
constexpr std::uint32_t type_integrated = 1, type_discrete = 2;

// Optional env var override for the Vulkan device index (for testing an iGPU alongside a dGPU).
constexpr const char* device_variable = "VML_VMAF_VULKAN_DEVICE";

// Number of per-frame VMAF v0.6.1 sum slots checked by the probe: motion (1), VIF (4x9),
// ADM denominators (4x3), and ADM numerators (2 limits x 4x3). CAMBI sums follow.
constexpr std::size_t probe_slots = 1 + 4 * 9 + 4 * 3 + 2 * 4 * 3;
// Expected SHA-256 digests of the 8-bit and 10-bit probe sums (matching libvmaf CUDA).
constexpr std::array<const char*, 2> probe_digests{
    "33668b74708340de30734d996e3b60ea025c4c55a5d977707ea6482467f85dee",
    "76f6f75034298e831c97642952e3682d896b85713efddf8e32d65a19c09bc3b1",
};
constexpr int probe_width = 320, probe_height = 192;

// Throws VmafVulkanError with the engine's thread-local error message (must be called on the failing thread).
[[noreturn]] void fail(const VulkanEngine& engine, const std::string& what) {
    const char* said = engine.error();
    throw VmafVulkanError(what + " failed: " + replace_invalid_utf8(said != nullptr ? said : ""));
}

// Looks up an optional symbol in the engine library, returning nullptr if absent.
template <typename F>
F optional_function(const platform::DynamicLibrary& library, const char* name) {
    return reinterpret_cast<F>(library.find(name));
}

// Appends one 8-bit or little-endian 16-bit sample to a synthetic probe frame.
void append_sample(std::vector<std::uint8_t>& frame, std::int64_t value, bool wide) {
    frame.push_back(static_cast<std::uint8_t>(value & 0xFF));
    if (wide) {
        frame.push_back(static_cast<std::uint8_t>(value >> 8));
    }
}

}  // namespace

VulkanEngine::VulkanEngine(const std::filesystem::path& path)
    : library(path),
      device(library.function<decltype(device)>("vv_device")),
      device_luid(optional_function<decltype(device_luid)>(library, "vv_device_luid")),
      create(library.function<decltype(create)>("vv_create")),
      destroy(library.function<decltype(destroy)>("vv_destroy")),
      error(library.function<decltype(error)>("vv_error")),
      submit(library.function<decltype(submit)>("vv_submit")),
      flush(library.function<decltype(flush)>("vv_flush")),
      features(library.function<decltype(features)>("vv_features")),
      sums(library.function<decltype(sums)>("vv_sums")),
      staging(library.function<decltype(staging)>("vv_staging")),
      commit(library.function<decltype(commit)>("vv_commit")),
      export_memory(library.function<decltype(export_memory)>("vv_export")),
      shared_next(library.function<decltype(shared_next)>("vv_shared_next")),
      create_v1(optional_function<decltype(create_v1)>(library, "vv_create_v1")),
      create_v1_ex(optional_function<decltype(create_v1_ex)>(library, "vv_create_v1_ex")),
      features_v1(optional_function<decltype(features_v1)>(library, "vv_features_v1")),
      v1_cambi(optional_function<decltype(v1_cambi)>(library, "vv_v1_cambi")),
      v1_cambi_scores(optional_function<decltype(v1_cambi_scores)>(library, "vv_v1_cambi_scores")),
      v1_speed(optional_function<decltype(v1_speed)>(library, "vv_v1_speed")),
      v1_speed_scores(optional_function<decltype(v1_speed_scores)>(library, "vv_v1_speed_scores")),
      v1_ciede(optional_function<decltype(v1_ciede)>(library, "vv_v1_ciede")),
      v1_ciede_scores(optional_function<decltype(v1_ciede_scores)>(library, "vv_v1_ciede_scores")),
      v1_ms_ssim(optional_function<decltype(v1_ms_ssim)>(library, "vv_v1_ms_ssim")),
      v1_ms_ssim_scores(optional_function<decltype(v1_ms_ssim_scores)>(library, "vv_v1_ms_ssim_scores")),
      v1_vmaf(optional_function<decltype(v1_vmaf)>(library, "vv_v1_vmaf")),
      v1_vmaf_features(optional_function<decltype(v1_vmaf_features)>(library, "vv_v1_vmaf_features")),
      submit_v1(optional_function<decltype(submit_v1)>(library, "vv_submit_v1")),
      chroma_staging(optional_function<decltype(chroma_staging)>(library, "vv_chroma_staging")),
      shared_chroma(optional_function<decltype(shared_chroma)>(library, "vv_shared_chroma")),
      shared_device(optional_function<decltype(shared_device)>(library, "vv_shared_device")),
      import_timeline(optional_function<decltype(import_timeline)>(library, "vv_import_timeline")),
      commit_after(optional_function<decltype(commit_after)>(library, "vv_commit_after")),
      pictures(optional_function<decltype(pictures)>(library, "vv_pictures")),
      pictures_mode(optional_function<decltype(pictures_mode)>(library, "vv_pictures_mode")),
      shared_host_plane(optional_function<decltype(shared_host_plane)>(library, "vv_shared_host_plane")),
      export_part(optional_function<decltype(export_part)>(library, "vv_export_part")),
      v1_convert(optional_function<decltype(v1_convert)>(library, "vv_v1_convert")),
      test_convert(optional_function<decltype(test_convert)>(library, "vv_test_convert")),
      convert_source(optional_function<decltype(convert_source)>(library, "vv_convert_source")),
      memory(optional_function<decltype(memory)>(library, "vv_memory")) {}

void check_vulkan(const VulkanEngine& engine, int error, const std::string& what) {
    if (error < 0) {
        fail(engine, what);
    }
}

std::filesystem::path vulkan_engine_path() {
    return resource_folder() / "tools" / "vmaf_vulkan" / platform::shared_library_name("vmaf_vulkan");
}

const VulkanEngine& vulkan_engine() {
    try {
        static const VulkanEngine loaded(vulkan_engine_path());
        return loaded;
    } catch (const platform::LibraryError& error) {
        throw VmafVulkanError(error.what());
    }
}

std::optional<GpuMemory> vulkan_memory(int device) {
    try {
        const VulkanEngine& engine = vulkan_engine();
        if (engine.memory == nullptr) {
            return std::nullopt;
        }
        GpuMemory memory;
        if (engine.memory(device, &memory.used, &memory.budget, &memory.spilled) < 0) {
            return std::nullopt;
        }
        return memory;
    } catch (const std::exception&) {
        return std::nullopt;
    }
}

std::string vulkan_library_build() { return "libvmaf-fast " + libvmaf_fast_version() + " (Vulkan)"; }

std::vector<VulkanDevice> vulkan_devices() {
    const VulkanEngine& engine = vulkan_engine();
    const int count = engine.device(-1, nullptr, 0, nullptr, nullptr, nullptr);
    check_vulkan(engine, count, "Listing the GPUs");
    std::vector<VulkanDevice> found;
    for (int index = 0; index < count; ++index) {
        std::array<char, 256> name{};
        std::uint32_t vendor = 0, kind = 0, flags = 0;
        engine.device(index, name.data(), static_cast<int>(name.size()), &vendor, &kind, &flags);
        found.push_back({index, replace_invalid_utf8(name.data()), vendor, kind, (flags & 1) != 0, (flags & 2) != 0});
    }
    return found;
}

std::optional<VulkanDevice> best_vulkan_device(const std::vector<VulkanDevice>& found) {
    const auto order = [](const VulkanDevice& device) { return std::pair(device.kind != type_discrete, device.index); };
    std::optional<VulkanDevice> best;
    for (const VulkanDevice& device : found) {
        if (device.usable && (device.kind == type_discrete || device.kind == type_integrated) &&
            (!best || order(device) < order(*best))) {
            best = device;
        }
    }
    return best;
}

std::optional<VulkanDevice> chosen_vulkan_device(const std::vector<VulkanDevice>& found) {
    const std::string numbered(python_strip(platform::environment_variable(device_variable).value_or("")));
    if (!numbered.empty()) {
        const auto named = std::find_if(found.begin(), found.end(),
                                        [&](const VulkanDevice& d) { return std::to_string(d.index) == numbered; });
        return named != found.end() && named->usable ? std::optional(*named) : std::nullopt;
    }
    if (const std::optional<std::string> chosen = chosen_gpu()) {
        // Include unusable GPUs when matching "... #2" so indices align with Vulkan's list.
        std::vector<std::string> names;
        for (const VulkanDevice& device : found) {
            names.push_back(device.name);
        }
        if (const std::optional<std::size_t> index = chosen_among(names, *chosen); index && found[*index].usable) {
            return found[*index];
        }
        // Fall back to CPU rather than picking a different GPU the user didn't choose.
        app_log::write(app_log::Level::warning, "vml.vmaf_gpu",
                       "The GPU chosen, " + *chosen + ", is not one Vulkan can calculate VMAF on: VMAF is calculated "
                                                      "on the CPU");
        return std::nullopt;
    }
    return best_vulkan_device(found);
}

SharedSlots::SharedSlots(const VulkanEngine& engine, VulkanContext* context, GpuFrameStream& decoder,
                         GpuFrameStream* reference)
    : engine_(engine), context_(context), decoder_(decoder), reference_(reference) {
    try {
        // Query exporter UUIDs/memory type (required for AMD decoder Vulkan imports).
        std::optional<SharedDevice> exporter;
        if (engine_.shared_device != nullptr) {
            SharedDevice described;
            check_vulkan(engine_,
                         engine_.shared_device(context_, described.device_uuid.data(), described.driver_uuid.data(),
                                               &described.memory_type),
                         "Sharing Vulkan's memory");
            exporter = described;
        }
        // With two decoders, export separate allocations per side (a second import of one handle fails).
        if (reference_ != nullptr && engine_.export_part == nullptr) {
            throw VmafVulkanError("the bundled Vulkan engine cannot give each decoder memory of its own");
        }
        const auto import_slot = [&](GpuFrameStream& into, Imports& imports, int part) {
            void* handle = nullptr;
            std::uint64_t size = 0;
            const int slot = static_cast<int>(imports.size());
            if ((reference_ != nullptr ? engine_.export_part(context_, slot, part, &handle, &size)
                                       : engine_.export_memory(context_, slot, &handle, &size)) != 0) {
                return false;  // No more slots.
            }
            const std::optional<std::pair<std::uint64_t, void*>> imported =
                into.import_memory(handle, size, exporter ? &*exporter : nullptr);
            platform::close_native_handle(handle);
            if (!imported) {
                throw VmafVulkanError("the decoder cannot write into Vulkan's memory");
            }
            imports.push_back(*imported);
            return true;
        };
        while (import_slot(decoder_, imports_, 1)) {
            if (reference_ != nullptr && !import_slot(*reference_, reference_imports_, 0)) {
                throw VmafVulkanError("Vulkan's memory is not shared with the source's decoder");
            }
        }
        if (imports_.empty()) {
            const char* said = engine_.error();
            throw VmafVulkanError("Vulkan's memory is not shared: " + replace_invalid_utf8(said != nullptr ? said : ""));
        }
    } catch (...) {
        give_back(decoder_, imports_);
        if (reference_ != nullptr) {
            give_back(*reference_, reference_imports_);
        }
        throw;
    }
}

SharedSlots::~SharedSlots() {
    give_back(decoder_, imports_);
    if (reference_ != nullptr) {
        give_back(*reference_, reference_imports_);
    }
}

void SharedSlots::give_back(GpuFrameStream& decoder, const Imports& imports) {
    for (const auto& [address, memory] : imports) {
        decoder.unimport(memory);
    }
}

SharedSlots::Next SharedSlots::next() {
    int slot = 0;
    std::uint32_t stride = 0;
    std::uint32_t distorted_offset = 0;
    check_vulkan(engine_, engine_.shared_next(context_, &slot, &stride, &distorted_offset), "Scoring a frame");
    const auto index = static_cast<std::size_t>(slot);
    const std::uint64_t base = imports_.at(index).first;
    const std::uint64_t reference_base = reference_ != nullptr ? reference_imports_.at(index).first : base;
    return {reference_base, base + distorted_offset, stride, reference_base, base};
}

VulkanScorer::VulkanScorer(int width, int height, int bit_depth,
                           std::vector<std::pair<std::string, std::string>> models, int n_subsample,
                           std::optional<int> device, GpuFrameStream* shared, GpuFrameStream* shared_reference,
                           int cpu_threads_limit)
    : engine_(vulkan_engine()), models_(std::move(models)), step_(static_cast<unsigned>(std::max(1, n_subsample))) {
    libvmaf();  // Fail fast if libvmaf cannot load (needed for score prediction at finish()).
    if (!device) {
        const std::optional<VulkanDevice> chosen = chosen_vulkan_device(vulkan_devices());
        if (!chosen) {
            throw VmafVulkanError("no GPU that Vulkan can calculate VMAF on");
        }
        device = chosen->index;
    }
    // The CPU filters frame differences, while the Vulkan v0 kernel subtracts
    // separately rounded blurs. Preserve the existing 12-bit motion scores.
    if (bit_depth == 12 && !models_.empty()) {
        // Radeon passed the integer probe but its 12-bit ADM2 still differed
        // from libvmaf on real frames. Share motion's luma pool for ADM.
        cpu_adm_ = std::ranges::any_of(vulkan_devices(), [&](const VulkanDevice& gpu) {
            return gpu.index == *device && gpu.is_radeon();
        });
        const int threads = cpu_adm_ ? std::clamp(cpu_threads_limit, 1, 6) : 0;
        const int pairs = cpu_adm_ ? cpu_pairs(width, height, bit_depth, threads, false, false, CpuMetricsCost::heavy)
                                   : 2;
        auto& cpu = cpu_features_.emplace(libvmaf());
        cpu.start(std::min(threads, pairs - 1), n_subsample);
        check_libvmaf(cpu.library.use_feature(cpu.context, "motion", nullptr), "Starting motion");
        cpu_columns_.emplace_back("VMAF_integer_feature_motion2_score", motion2);
        if (cpu_adm_) {
            for (const bool neg : {false, true}) {
                const auto matches = [neg](const auto& model) { return is_neg_model(model.second) == neg; };
                if (std::ranges::none_of(models_, matches)) {
                    continue;
                }
                VmafFeatureDictionary* options = nullptr;
                if (neg && cpu.library.feature_dictionary_set(&options, "adm_enhn_gain_limit", "1.0") != 0) {
                    cpu.library.feature_dictionary_free(&options);
                    throw LibvmafError("Setting the ADM enhancement gain limit failed");
                }
                check_libvmaf(cpu.library.use_feature(cpu.context, "adm", options), "Starting ADM");
                cpu_columns_.emplace_back(neg ? "integer_adm2_egl_1" : "VMAF_integer_feature_adm2_score",
                                          neg ? adm2_neg : adm2);
            }
        }
        const VmafPictureConfiguration pool{
            {static_cast<unsigned>(width), static_cast<unsigned>(height), 12, VMAF_PIX_FMT_YUV400P},
            static_cast<unsigned>(2 * pairs)};
        check_libvmaf(cpu.library.preallocate_pictures(cpu.context, pool), "Allocating feature pictures");
    }
    int flags = vulkan_context_flags(shared != nullptr, shared != nullptr && shared_reference != nullptr);
    if (cpu_features_) {
        flags |= 1 << 16;  // skip motion
        if (cpu_adm_) {
            flags |= 4 << 16;  // skip ADM
        }
    }
    check(engine_.create(&context_, *device, width, height, bit_depth, flags), "Starting Vulkan");
    if (shared != nullptr) {
        try {
            shared_.emplace(engine_, context_, *shared, shared_reference);
        } catch (...) {
            release();
            throw;
        }
        // Import one Vulkan decoder's timeline semaphore (preferring distorted) for GPU-side copy sync.
        for (GpuFrameStream* decoder : {shared, shared_reference}) {
            if (decoder == nullptr || !decodes_with_vulkan(decoder->backend()) || engine_.import_timeline == nullptr ||
                engine_.commit_after == nullptr) {
                continue;
            }
            if (void* const timeline = decoder->timeline(); timeline != nullptr) {
                const bool imported = engine_.import_timeline(context_, timeline) == 0;
                platform::close_native_handle(timeline);
                if (imported) {
                    waits_on_ = decoder;
                    break;
                }
            }
        }
    }
    const std::size_t sample = bytes_per_sample(bit_depth);
    const auto columns = static_cast<std::size_t>(width), rows = static_cast<std::size_t>(height);
    luma_stride_ = static_cast<std::ptrdiff_t>(columns * sample);
    luma_bytes_ = columns * rows * sample;
    frame_bytes_ = PackedFrame(width, height, bit_depth).bytes();
}

VulkanScorer::~VulkanScorer() { release(); }

void VulkanScorer::release() {
    shared_.reset();  // Unimport shared memory before destroying the Vulkan context that owns it.
    if (context_ != nullptr) {
        engine_.destroy(context_);
        context_ = nullptr;
    }
}

void VulkanScorer::check(int error, const std::string& what) const { check_vulkan(engine_, error, what); }

void VulkanScorer::add(std::span<const std::uint8_t> reference, std::span<const std::uint8_t> distorted) {
    if (std::min(reference.size(), distorted.size()) < luma_bytes_) {  // Engine reads luma only.
        throw VmafVulkanError("frame " + std::to_string(count_) + " is shorter than its luma plane");
    }
    add_planes(FramePlanes{Plane{reference.data(), luma_stride_}}, FramePlanes{Plane{distorted.data(), luma_stride_}});
}

// Both piped and directly decoded 12-bit frames need CPU motion. Read
// staging planes before commit hands their storage back to the GPU.
static void score_cpu_features(LibvmafHandles& cpu, unsigned index, Plane reference, Plane distorted,
                               std::ptrdiff_t row_bytes, bool adm) {
    PooledPair pair(cpu.library, cpu.context);
    copy_rows(reference, static_cast<std::size_t>(row_bytes), pair.reference.h[0],
              static_cast<std::uint8_t*>(pair.reference.data[0]), pair.reference.stride[0]);
    if (adm) {
        fill_picture(pair.distorted, FramePlanes{distorted}, 2, {0});
    }
    pair.score(index);
}

void VulkanScorer::add_planes(const FramePlanes& reference, const FramePlanes& distorted) {
    const bool score = count_ % step_ == 0;
    // Format the error string only on failure to avoid per-frame allocations.
    if (engine_.submit(context_, reference[0].data, reference[0].stride, distorted[0].data, distorted[0].stride,
                       score ? 1 : 0) < 0) {
        fail(engine_, "Scoring frame " + std::to_string(count_));
    }
    if (cpu_features_) {
        score_cpu_features(*cpu_features_, count_, reference[0], distorted[0], luma_stride_, score && cpu_adm_);
    }
    ++count_;
}

void VulkanScorer::add_decoded(const std::function<void(std::uint8_t*)>& reference,
                               const std::function<void(std::uint8_t*)>& distorted) {
    const bool score = count_ % step_ == 0;
    std::uint8_t* reference_plane = nullptr;
    std::uint8_t* distorted_plane = nullptr;
    std::uint32_t stride = 0;
    if (engine_.staging(context_, &reference_plane, &distorted_plane, &stride) < 0) {
        fail(engine_, "Scoring frame " + std::to_string(count_));
    }
    const auto fill = [&](const std::function<void(std::uint8_t*)>& write, std::uint8_t* plane) {
        if (static_cast<std::ptrdiff_t>(stride) == luma_stride_) {
            write(plane);
            return;
        }
        // Engine pads row stride to 4 bytes; stage packed luma and copy row-by-row.
        packed_.resize(luma_bytes_);
        write(packed_.data());
        const auto row_bytes = static_cast<std::size_t>(luma_stride_);
        copy_packed_rows(packed_.data(), row_bytes, luma_bytes_ / row_bytes, plane, stride);
    };
    fill(reference, reference_plane);
    if (score) {
        fill(distorted, distorted_plane);
    }
    if (cpu_features_) {
        score_cpu_features(*cpu_features_, count_, {reference_plane, stride}, {distorted_plane, stride},
                           luma_stride_, score && cpu_adm_);
    }
    if (engine_.commit(context_, score ? 1 : 0) < 0) {
        fail(engine_, "Scoring frame " + std::to_string(count_));
    }
    ++count_;
}

void VulkanScorer::add_shared(const std::function<std::uint64_t(std::uint64_t, std::int64_t)>& reference,
                              const std::function<std::uint64_t(std::uint64_t, std::int64_t)>& distorted,
                              bool at_once) {
    const SharedSlots::Next next = shared_->next();
    // At most one decoder uses GPU timeline sync (`waits_on`), so at most one value is non-zero.
    std::uint64_t copied = 0;
    std::uint64_t distorted_copied = 0;
    const auto copy_reference = [&] { copied = reference(next.reference, next.pitch); };
    const auto copy_distorted = [&] { distorted_copied = distorted(next.distorted, next.pitch); };
    if (!scores_next()) {
        copy_reference();
    } else if (at_once) {
        if (!side_) {
            side_ = std::make_unique<SideThread>();
        }
        side_->both(copy_distorted, copy_reference);
    } else {
        copy_reference();
        copy_distorted();
    }
    copied = std::max(copied, distorted_copied);
    if (copied != 0) {
        check_vulkan(engine_, engine_.commit_after(context_, copied), "Scoring frame " + std::to_string(count_));
    }
    if (engine_.commit(context_, scores_next() ? 1 : 0) < 0) {
        fail(engine_, "Scoring frame " + std::to_string(count_));
    }
    ++count_;
}

std::function<std::uint64_t(std::uint64_t, std::int64_t)> luma_copy(const VulkanScorer& scorer,
                                                                    GpuFrameStream& decoder, int slot) {
    const bool waits_on = scorer.waits_on(decoder);
    return [&decoder, slot, waits_on](std::uint64_t address, std::int64_t pitch) -> std::uint64_t {
        if (waits_on) {
            return decoder.copy_luma_async(slot, address, pitch);
        }
        decoder.copy_luma(slot, address, pitch);
        return 0;
    };
}

void copy_packed_rows(const std::uint8_t* packed, std::size_t row_bytes, std::size_t rows, std::uint8_t* plane,
                      std::ptrdiff_t stride) {
    for (std::size_t row = 0; row < rows; ++row) {
        std::copy_n(packed + row * row_bytes, row_bytes, plane + row * stride);
    }
}

bool VulkanScorer::takes_host_planes() const { return shared_.has_value() && engine_.shared_host_plane != nullptr; }

void VulkanScorer::add_shared_mixed(HostSide host, const std::function<void(std::uint8_t*)>& write,
                                    const std::function<std::uint64_t(std::uint64_t, std::int64_t)>& copy) {
    const bool score = count_ % step_ == 0;
    const std::string what = "Scoring frame " + std::to_string(count_);
    const SharedSlots::Next next = shared_->next();
    // Reference luma is needed every frame (motion); distorted luma only on scored frames.
    const bool host_test = host == HostSide::distorted;
    if (!host_test || score) {
        std::uint8_t* plane = nullptr;
        std::uint32_t stride = 0;
        check_vulkan(engine_, engine_.shared_host_plane(context_, static_cast<int>(host), &plane, &stride), what);
        if (static_cast<std::ptrdiff_t>(stride) == luma_stride_) {
            write(plane);
        } else {  // Engine pads row stride to 4 bytes; write packed then copy row-by-row.
            packed_.resize(luma_bytes_);
            write(packed_.data());
            const auto row_bytes = static_cast<std::size_t>(luma_stride_);
            copy_packed_rows(packed_.data(), row_bytes, luma_bytes_ / row_bytes, plane, stride);
        }
    }
    if (host_test || score) {
        if (const std::uint64_t copied = copy(host_test ? next.reference : next.distorted, next.pitch); copied != 0) {
            check_vulkan(engine_, engine_.commit_after(context_, copied), what);
        }
    }
    if (engine_.commit(context_, score ? 1 : 0) < 0) {
        fail(engine_, "Scoring frame " + std::to_string(count_));
    }
    ++count_;
}

VulkanFeatures VulkanScorer::features() {
    check(engine_.flush(context_), "Scoring");
    if (cpu_features_) {
        check_libvmaf(cpu_features_->library.read_pictures(cpu_features_->context, nullptr, nullptr, 0),
                      "Finishing CPU features");
    }
    VulkanFeatures result;
    for (unsigned frame = 0; frame < count_; frame += step_) {
        result.frames.push_back(frame);
    }
    for (std::vector<double>& column : result.columns) {
        column.resize(result.frames.size());
    }
    for (std::size_t slot = 0; slot < result.frames.size(); ++slot) {
        std::array<double, vulkan_feature_count> row{};
        if (engine_.features(context_, result.frames[slot], row.data()) < 0) {
            fail(engine_, "Reading frame " + std::to_string(result.frames[slot]));
        }
        for (const auto& [name, column] : cpu_columns_) {
            const int error = cpu_features_->library.feature_score_at_index(
                cpu_features_->context, name.c_str(), &row[column], result.frames[slot]);
            check_libvmaf(error, "Reading CPU features");
        }
        for (std::size_t feature = 0; feature < vulkan_feature_count; ++feature) {
            result.columns[feature][slot] = row[feature];
        }
    }
    return result;
}

std::vector<std::uint64_t> VulkanScorer::sums(unsigned frame) const {
    std::vector<std::uint64_t> out(128);
    const int count = engine_.sums(context_, frame, out.data(), static_cast<int>(out.size()));
    check(count, "Reading frame " + std::to_string(frame));
    out.resize(std::min(static_cast<std::size_t>(count), out.size()));
    return out;
}

std::vector<double> vmaf_scores(const std::string& version, const VulkanFeatures& measured) {
    std::vector<FeatureValues> given;
    for (const auto& [feature, column] : model_features(is_neg_model(version))) {
        given.emplace_back(feature, measured.columns[column]);
    }
    return predict_scores(version, measured.frames, given);
}

PairScores VulkanScorer::finish() {
    PairScores result;
    if (count_ == 0) {
        for (const auto& [name, version] : models_) {
            result.by_metric.emplace_back(name, std::vector<double>());
        }
        return result;
    }
    VulkanFeatures measured = features();
    for (const auto& [name, version] : models_) {
        result.by_metric.emplace_back(name, vmaf_scores(version, measured));
    }
    result.frames = std::move(measured.frames);
    return result;
}

VulkanProbeFrames vulkan_probe_frames(int bits, int count, int width, int height) {
    const std::int64_t peak = (std::int64_t{1} << bits) - 1;
    const bool wide = bits != 8;
    std::vector<std::uint8_t> chroma;
    for (int i = 0; i < 2 * (width / 2) * (height / 2); ++i) {
        append_sample(chroma, peak / 2, wide);
    }
    const auto pixels = static_cast<std::size_t>(width) * static_cast<std::size_t>(height);
    std::vector<std::int64_t> noise(pixels), reference(pixels), blurred(pixels);
    VulkanProbeFrames frames;
    for (int index = 0; index < count; ++index) {
        for (int y = 0; y < height; ++y) {
            for (int x = 0; x < width; ++x) {
                // Unsigned wrap-around multiply followed by signed shift for cross-platform determinism.
                const auto mixed = static_cast<std::uint64_t>(std::int64_t{x} * 2654435761LL +
                                                              std::int64_t{y} * 40503LL + std::int64_t{index} * 69069LL);
                const auto product = static_cast<std::int64_t>(mixed * 1103515245ULL);
                const std::int64_t grain = (product >> 16) & 0xFF;
                const std::int64_t ramp = (x * 3 + y * 2 + index * 5) % 256;
                const std::int64_t blocks = ((x / 16 + y / 16 + index) % 2) * 160 + 40;
                const std::size_t at = static_cast<std::size_t>(y) * static_cast<std::size_t>(width) +
                                       static_cast<std::size_t>(x);
                noise[at] = grain;
                reference[at] = x < width / 3 ? blocks : x < 2 * width / 3 ? ramp : (ramp + grain) / 2;
            }
        }
        blurred = reference;
        for (int y = 0; y < height; ++y) {
            const std::int64_t* row = reference.data() + static_cast<std::size_t>(y) * static_cast<std::size_t>(width);
            std::int64_t* out = blurred.data() + static_cast<std::size_t>(y) * static_cast<std::size_t>(width);
            for (int x = 1; x < width - 1; ++x) {
                out[x] = (row[x - 1] + 2 * row[x] + row[x + 1]) / 4;
            }
        }
        std::vector<std::uint8_t> ref_frame, dis_frame;
        const std::size_t sample = wide ? 2 : 1;
        ref_frame.reserve(pixels * sample + chroma.size());
        dis_frame.reserve(pixels * sample + chroma.size());
        for (std::size_t at = 0; at < pixels; ++at) {
            std::int64_t distorted = 0;
            if (index % 3 == 0) {
                distorted = blurred[at] + noise[at] % 7 - 3;
            } else if (index % 3 == 1) {
                distorted = 2 * reference[at] - blurred[at];  // Sharpened (gain > 1) to exercise VMAF NEG clamping.
            } else {
                distorted = (blurred[at] * 7 + noise[at]) / 8;
            }
            append_sample(ref_frame, std::clamp<std::int64_t>(reference[at], 0, 255) * peak / 255, wide);
            append_sample(dis_frame, std::clamp<std::int64_t>(distorted, 0, 255) * peak / 255, wide);
        }
        append(ref_frame, chroma);
        append(dis_frame, chroma);
        frames.reference.push_back(std::move(ref_frame));
        frames.distorted.push_back(std::move(dis_frame));
    }
    return frames;
}

std::string vulkan_probe_sums(int device, int bits) {
    const VulkanProbeFrames frames = vulkan_probe_frames(bits);
    VulkanScorer scorer(probe_width, probe_height, bits, {}, 1, device);
    for (std::size_t i = 0; i < frames.reference.size(); ++i) {
        scorer.add(frames.reference[i], frames.distorted[i]);
    }
    scorer.features();
    Sha256 digest;
    for (unsigned frame = 0; frame < frames.reference.size(); ++frame) {
        // Hash only VMAF v0.6.1's sum slots (VMAF v1's CAMBI sums follow them).
        const std::vector<std::uint64_t> sums = scorer.sums(frame);
        for (std::size_t i = 0; i < std::min(sums.size(), probe_slots); ++i) {
            std::uint8_t bytes[8];
            for (int b = 0; b < 8; ++b) {
                bytes[b] = static_cast<std::uint8_t>(sums[i] >> (8 * b));  // Little-endian
            }
            digest.update(bytes, sizeof bytes);
        }
    }
    return digest.hexdigest();
}

bool vulkan_12_bit_matches(int device) {
    return vulkan_probe_sums(device, 12) == "ac9d371a78d8a7313d1595e387b667c9a6026de9699f841a5239c684b5991fa6";
}

VulkanProbe probe_vulkan() {
    std::error_code error;
    if (!std::filesystem::is_regular_file(vulkan_engine_path(), error)) {
        return {false, std::nullopt, platform::shared_library_name("vmaf_vulkan") + " is not bundled"};
    }
    if (!std::filesystem::is_regular_file(libvmaf_folder() / platform::shared_library_name("libvmaf"), error)) {
        return {false, std::nullopt, "libvmaf, which predicts the score, is not bundled"};
    }
    try {
        const std::optional<VulkanDevice> device = chosen_vulkan_device(vulkan_devices());
        if (!device || !device->usable) {
            const std::optional<std::string> chosen = chosen_gpu();
            return {false, std::nullopt,
                    chosen ? "the GPU chosen, " + *chosen + ", is not one Vulkan can calculate VMAF on"
                           : std::string("no GPU that Vulkan can calculate VMAF on")};
        }
        for (std::size_t i = 0; i < probe_digests.size(); ++i) {
            const int bits = i == 0 ? 8 : 10;
            if (vulkan_probe_sums(device->index, bits) != probe_digests[i]) {
                return {false, std::nullopt,
                        device->name + "'s driver calculates VMAF wrongly (" + std::to_string(bits) + "-bit self-test)",
                        true};
            }
        }
        return {true, device->index, "Vulkan on " + device->name};
    } catch (const LibvmafError& failure) {
        return {false, std::nullopt, failure.what()};
    }
}

}  // namespace vml
