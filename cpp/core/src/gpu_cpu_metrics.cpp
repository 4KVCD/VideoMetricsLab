#include "vml/gpu_cpu_metrics.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <iterator>
#include <optional>
#include <stdexcept>

#include "vml/app_log.h"
#include "vml/chroma_vmaf.h"
#include "vml/geometry.h"
#include "vml/gpu_frames.h"
#include "vml/gpu_vmaf_backend.h"
#include "vml/libvmaf_cpu.h"
#include "vml/memory_fit.h"
#include "vml/metrics.h"
#include "vml/vmaf_v1_gpu.h"
#include "vml/vmaf_vulkan.h"

namespace vml {

namespace {

const app_log::Logger logger("vml.gpu_cpu_metrics");

// What the engine answers for a metric or options it does not calculate.
constexpr int unsupported_options = -4;

// vv_create_v1's options of VMAF v1's ADM and motion, libvmaf's defaults:
// unused, as the context calculates neither.
constexpr std::array<double, 9> unused_adm_motion{3.0, 1080, 0, 0.03125, 1.0, 0.0, 10000.0, 0, 0};

bool has(const std::vector<std::string>& metrics, const std::string& key) {
    return std::find(metrics.begin(), metrics.end(), key) != metrics.end();
}

// MS-SSIM YUV or one of its planes.
bool of_ms_ssim_yuv(const std::string& key) { return scored_by(key) == "ms_ssim_yuv"; }

// The engine's columns of MS-SSIM's planes, Y, Cb and Cr, by libvmaf's feature names.
constexpr std::array<const char*, 3> ms_ssim_features{"float_ms_ssim", "float_ms_ssim_cb", "float_ms_ssim_cr"};

}  // namespace

std::vector<std::string> gpu_metrics_of(const std::vector<std::string>& offered,
                                        const std::vector<std::pair<std::string, std::string>>& cambi_options,
                                        const std::vector<std::string>& kept_on_cpu) {
    std::vector<std::string> metrics = offered;
    std::erase_if(metrics, [&kept_on_cpu](const std::string& key) { return has(kept_on_cpu, key); });
    std::vector<std::string> on_gpu;
    if (has(metrics, "ciede2000")) {
        on_gpu.emplace_back("ciede2000");
    }
    if (has(metrics, "cambi") && cambi_gpu_values(cambi_options)) {
        on_gpu.emplace_back("cambi");
    }
    if (has(metrics, "ms_ssim")) {
        on_gpu.emplace_back("ms_ssim");
    }
    std::copy_if(metrics.begin(), metrics.end(), std::back_inserter(on_gpu), of_ms_ssim_yuv);
    return on_gpu;
}

bool engine_takes_cpu_metric(std::string_view key) {
    return scorer_of(key) == MetricScorer::libvmaf_or_engine;
}

std::vector<std::string> kept_on_cpu_of(const std::vector<std::string>& keys, const VmafOptions& options) {
    std::vector<std::string> kept;
    std::copy_if(keys.begin(), keys.end(), std::back_inserter(kept), [&options](const std::string& key) {
        return engine_takes_cpu_metric(key) && !options.on_gpu_chosen(key);
    });
    return kept;
}

std::vector<std::string> may_run_on_gpu(const std::vector<std::string>& keys, bool extra_gpu_offered,
                                        bool chroma_vmaf_offered, const std::vector<std::string>& kept_on_cpu) {
    const std::vector<std::string> extra =
        extra_gpu_offered ? gpu_metrics_of(keys, {}, kept_on_cpu) : std::vector<std::string>{};
    // VMAF YUV, as a task names U and V asked for it alone (job_runner's as_asked), is VMAF's Y and those planes.
    const auto chroma_vmaf = [](const std::string& key) { return is_chroma_vmaf(key) || key == "vmaf_yuv"; };
    std::vector<std::string> maybe;
    for (const std::string& key : keys) {
        if (has(extra, key) || (chroma_vmaf_offered && chroma_vmaf(key))) {
            maybe.push_back(key);
        }
    }
    return maybe;
}

std::string cpu_metrics_text(const std::vector<std::string>& keys, const std::vector<std::string>& maybe_gpu) {
    std::vector<std::string> here;
    std::vector<std::string> gpu;  // in `keys`' order
    for (const std::string& key : keys) {
        (has(maybe_gpu, key) ? gpu : here).push_back(key);
    }
    std::string text = metric_labels(here);
    if (!gpu.empty()) {
        text += (text.empty() ? "" : "; ") + metric_labels(gpu, " and ") + " on the GPU where it can";
    }
    return text;
}

std::string cpu_metrics_text(const std::vector<std::string>& keys, const VmafOptions& options, bool vmaf_offered) {
    std::vector<std::string> maybe_gpu = may_run_on_gpu(keys, true, vmaf_offered, kept_on_cpu_of(keys, options));
    // HDR VMAF, scored in the app rather than by CpuScorer, follows VMAF's place too: its features on the engine
    // (hdr_plan). maybe_gpu is a set to cpu_metrics_text, so its order does not matter.
    if (vmaf_offered && has(keys, "vmaf_hdr")) {
        maybe_gpu.emplace_back("vmaf_hdr");
    }
    return cpu_metrics_text(keys, maybe_gpu);
}

struct GpuMetricsScorer::State {
    const VulkanEngine& engine = vulkan_engine();
    VulkanContext* gpu = nullptr;
    std::vector<std::string> metrics;
    int ms_ssim_planes = 0;    // 1: the luma (MS-SSIM), 3: Y, Cb and Cr (MS-SSIM YUV); 0: none
    unsigned vmaf_planes = 0;  // whose VMAF it scores: 2 Cb, 4 Cr (VMAF YUV's U and V)
    std::string vmaf_version;  // and the built-in model they are scored with
    unsigned step = 1;
    unsigned count = 0;      // the pairs given
    unsigned submitted = 0;  // those of them the engine was given (reads_next)
    // A luma plane written packed: its row's bytes and the whole plane's. Where the engine pads its rows, a decoder
    // writes the plane into `packed` first (the source's, then the test video's), and it is copied from there.
    std::size_t luma_row_bytes = 0;
    std::size_t luma_bytes = 0;
    std::array<std::vector<std::uint8_t>, 2> packed;
    // The slots' memory the decoders copy the luma planes into, where they share it (takes_shared).
    std::optional<SharedSlots> shared;
    // Where in each shared slot the chroma planes go, for metrics that read them (reads_chroma): the source's U and
    // V, then the test video's, from `offset`, `spacing` bytes apart, rows `stride` bytes apart (engine.shared_chroma).
    struct SharedChroma {
        std::uint64_t offset = 0;
        std::uint32_t spacing = 0;
        std::uint32_t stride = 0;
    };
    std::optional<SharedChroma> shared_chroma;

    void check(int error, const std::string& what) const { check_vulkan(engine, error, what); }
    // A call for the pair being scored: the words for what failed are made only when it does, not on every pair.
    void check_pair(int error) const {
        if (error < 0) {
            check(error, "Scoring pair " + std::to_string(count));
        }
    }
    bool reads_chroma() const { return cpu_metrics_read_chroma(metrics); }
    // Whether a metric but U's and V's VMAF, which reads its one chroma plane, reads the chroma planes, the source's
    // luma, or a luma plane at all.
    bool pairs_chroma() const { return any_but_chroma_vmaf(&MetricDefinition::reads_chroma); }
    bool reads_reference_luma() const { return any_but_chroma_vmaf(&MetricDefinition::reads_reference); }
    bool reads_luma() const { return !std::ranges::all_of(metrics, is_chroma_vmaf); }
    bool any_but_chroma_vmaf(bool MetricDefinition::* reads) const {
        return std::ranges::any_of(metrics, [reads](const std::string& key) {
            return !is_chroma_vmaf(key) && metric_definition(key).*reads;
        });
    }
    bool scores_next() const { return count % step == 0; }
    bool reads_next() const { return scores_next() || vmaf_planes != 0; }
    // The pair given to the engine, in its words.
    void submit_done(int error) {
        check_pair(error);
        ++count;
        ++submitted;
    }

    ~State() {
        shared.reset();  // the decoder's imports go back before the context that allocated them
        if (gpu != nullptr) {
            engine.destroy(gpu);  // waits for its frames
        }
    }
    // A pair given the way a context without `shared` takes it.
    void require_unshared() const {
        if (shared) {
            throw std::logic_error("a pair in system memory for a GPU scorer that takes the decoders' pictures");
        }
    }
};

GpuMetricsScorer::GpuMetricsScorer(int width, int height, int bit_depth, int device, std::vector<std::string> metrics,
                                   int n_subsample,
                                   const std::vector<std::pair<std::string, std::string>>& cambi_options,
                                   const std::string& vmaf_model, GpuFrameStream* shared)
    : state_(std::make_unique<State>()) {
    State& s = *state_;
    s.step = static_cast<unsigned>(std::max(1, n_subsample));
    s.luma_row_bytes = static_cast<std::size_t>(width) * bytes_per_sample(bit_depth);
    s.luma_bytes = s.luma_row_bytes * static_cast<std::size_t>(height);
    const VulkanEngine& engine = s.engine;
    if (engine.create_v1 == nullptr || engine.submit_v1 == nullptr) {
        throw VmafVulkanError("the bundled Vulkan engine has no VMAF v1 context");
    }
    if (device < 0) {
        const std::optional<VulkanDevice> chosen = chosen_vulkan_device(vulkan_devices());
        if (!chosen) {
            throw VmafVulkanError("no GPU that Vulkan can calculate on");
        }
        device = chosen->index;
    }
    std::vector<std::string> left_out;  // left to libvmaf (below)
    const auto create = [&](bool sharing) {
        const bool chroma_only = std::all_of(metrics.begin(), metrics.end(), [&](const std::string& key) {
            return is_chroma_vmaf(key) || has(left_out, key);
        });
        return engine.create_v1(&s.gpu, device, width, height, bit_depth,
                                vulkan_context_flags(sharing, false) | vulkan_no_vmaf_features_flags |
                                    (chroma_only ? vulkan_chroma_only_flag : 0),
                                unused_adm_motion.data());
    };
    // The decoders' pictures on the GPU. For a metric that reads the chroma,
    // each decoder copies its picture's planes, where it can (copies_planes)
    // and the engine takes the chroma there (shared_chroma). The test video's
    // decoder is asked: the source's is one of the same kind, its memory
    // shared. Not at an odd size, as V1Scorer's hand-over: the decoders' chroma
    // planes are larger there.
    const bool shares =
        shared != nullptr && !is_odd_size(width, height) &&
        (!cpu_metrics_read_chroma(metrics) || (engine.shared_chroma != nullptr && shared->copies_planes()));
    // Each metric the engine refuses (one it lacks, or cambi.c refusing the
    // options or the size) is left to libvmaf (`left_out`). `keys` are started
    // together. In a shared context a refusal is only noted (`refused`): the
    // context is then made again without sharing, which may start it.
    std::string refused;
    // The context is not to be used, so nothing more is started in it: a shared context lacks a metric, or a start
    // failed (any answer but unsupported_options), maybe part-way: a shader the driver does not compile, no memory
    // left. libvmaf-fast up to v1.4.1 would record the passes such a start had made, those without a shader too;
    // later ones refuse every frame after it.
    bool unusable = false;
    const auto start = [&](std::vector<std::string> keys, auto&& begin) {
        std::erase_if(keys, [&](const std::string& key) { return !has(metrics, key) || has(left_out, key); });
        if (keys.empty() || unusable) {
            return false;
        }
        const int code = begin();
        if (code == 0) {
            s.metrics.insert(s.metrics.end(), keys.begin(), keys.end());
            return true;
        }
        const std::string why =
            code == unsupported_options ? std::string("options it does not take") : std::string(engine.error());
        if (s.shared) {
            refused = metric_labels(keys, " and ") + ": " + why;
            unusable = true;
        } else if (const VmafVulkanError error(why); memory_refused(error) == true) {
            throw error;  // not a metric the GPU cannot calculate: the caller decides (CpuScorer::start_gpu)
        } else {
            logger.warning(metric_labels(keys, " and ") + " on the CPU: the GPU did not start " +
                           (keys.size() == 1 ? "it" : "them") + " (" + why + ")");
            left_out.insert(left_out.end(), keys.begin(), keys.end());
            unusable = code != unsupported_options;
        }
        return false;
    };
    // MS-SSIM and MS-SSIM YUV share the luma's scales.
    const int ms_ssim_planes = std::any_of(metrics.begin(), metrics.end(), of_ms_ssim_yuv) ? 3 : 1;
    const unsigned vmaf_planes = (has(metrics, vmaf_u_key) ? 2U : 0U) | (has(metrics, vmaf_v_key) ? 4U : 0U);
    if (vmaf_planes != 0) {
        s.vmaf_version = gpu_models(true, false, vmaf_model).at(0).second;
        libvmaf();  // it predicts their scores at the end: one that cannot load fails the run now
    }
    const auto start_all = [&] {
        start({"ciede2000"}, [&] {
            return engine.v1_ciede != nullptr && engine.v1_ciede_scores != nullptr ? engine.v1_ciede(s.gpu)
                                                                                   : unsupported_options;
        });
        start({"cambi"}, [&] {
            const std::optional<std::array<double, 9>> values = cambi_gpu_values(cambi_options);
            return engine.v1_cambi != nullptr && engine.v1_cambi_scores != nullptr && values
                       ? engine.v1_cambi(s.gpu, values->data())
                       : unsupported_options;
        });
        if (start({"ms_ssim", "ms_ssim_yuv", "ms_ssim_yuv_y", "ms_ssim_yuv_u", "ms_ssim_yuv_v"}, [&] {
                return engine.v1_ms_ssim != nullptr && engine.v1_ms_ssim_scores != nullptr
                           ? engine.v1_ms_ssim(s.gpu, ms_ssim_planes)
                           : unsupported_options;
            })) {
            s.ms_ssim_planes = ms_ssim_planes;
        }
        if (start({vmaf_u_key, vmaf_v_key}, [&] {
                return engine.v1_vmaf != nullptr && engine.v1_vmaf_features != nullptr
                           ? engine.v1_vmaf(s.gpu, vmaf_planes)
                           : unsupported_options;
            })) {
            s.vmaf_planes = vmaf_planes;
        }
    };
    const auto drop_context = [&] {
        s.metrics.clear();
        s.ms_ssim_planes = 0;
        s.vmaf_planes = 0;
        s.shared_chroma.reset();
        s.shared.reset();  // the decoder's imports go back before the context
        engine.destroy(s.gpu);
        s.gpu = nullptr;
        unusable = false;
    };
    if (shares) {
        // A VMAF v1 context made with vulkan_shared_flag: the engine's passes
        // read the planes where the decoders copy them (its `direct`), with no
        // copy of their own.
        if (create(true) != 0) {
            const char* said = engine.error();
            refused = said != nullptr ? said : "";
        } else {
            try {
                s.shared.emplace(engine, s.gpu, *shared);
            } catch (const LibvmafError& error) {  // VmafVulkanError among them
                refused = error.what();
                engine.destroy(s.gpu);
                s.gpu = nullptr;
            }
        }
        if (s.shared) {
            start_all();
            if (s.metrics.size() == metrics.size() && s.reads_chroma()) {
                State::SharedChroma chroma;
                if (engine.shared_chroma(s.gpu, &chroma.offset, &chroma.spacing, &chroma.stride) == 0) {
                    s.shared_chroma = chroma;
                } else {
                    const char* said = engine.error();
                    refused = said != nullptr ? said : "";
                }
            }
            if (s.metrics.size() != metrics.size() || (s.reads_chroma() && !s.shared_chroma)) {
                // A metric the engine does not calculate from shared memory
                // (an older engine's): all through system memory.
                drop_context();
            }
        }
        if (s.shared) {
            logger.info(metric_labels(metrics, " and ") +
                        " on the GPU: the decoders' pictures copied on the GPU into its memory");
        } else {
            logger.info(metric_labels(metrics, " and ") + " on the GPU: the frames go through system memory (" +
                        refused + ")");
        }
    }
    while (s.gpu == nullptr) {
        s.check(create(false), "Starting Vulkan");
        start_all();
        if (unusable && left_out.size() < metrics.size()) {
            drop_context();  // the others start in a new one
        }
    }
    if (s.metrics.empty()) {
        throw VmafVulkanError("the GPU started none of " + std::to_string(metrics.size()) + " metrics");
    }
}

GpuMetricsScorer::~GpuMetricsScorer() = default;

const std::vector<std::string>& GpuMetricsScorer::metrics() const { return state_->metrics; }

bool GpuMetricsScorer::scores_next() const { return state_->scores_next(); }

bool GpuMetricsScorer::reads_next() const { return state_->reads_next(); }

bool GpuMetricsScorer::reads_reference() const {
    return std::ranges::any_of(state_->metrics,
                               [](const std::string& key) { return metric_definition(key).reads_reference; });
}

void GpuMetricsScorer::add(const FramePlanes& reference, const FramePlanes& distorted) {
    State& s = *state_;
    s.require_unshared();
    if (!s.reads_next()) {
        ++s.count;
        return;
    }
    const int score = s.scores_next() ? 1 : 0;
    if (!s.reads_chroma()) {
        s.submit_done(s.engine.submit(s.gpu, reference[0].data, reference[0].stride, distorted[0].data,
                                      distorted[0].stride, score));
        return;
    }
    std::array<const std::uint8_t*, 6> planes{};
    std::array<std::ptrdiff_t, 6> strides{};
    for (std::size_t plane = 0; plane < 3; ++plane) {
        planes[plane] = reference[plane].data;
        strides[plane] = reference[plane].stride;
        planes[plane + 3] = distorted[plane].data;
        strides[plane + 3] = distorted[plane].stride;
    }
    s.submit_done(s.engine.submit_v1(s.gpu, planes.data(), strides.data(), score));
}

bool GpuMetricsScorer::takes_luma_alone() const {
    return !state_->reads_chroma() && state_->reads_reference_luma();
}

void GpuMetricsScorer::add_decoded(const std::function<void(std::uint8_t*, std::uint8_t*)>& write) {
    State& s = *state_;
    s.require_unshared();
    std::uint8_t* reference_plane = nullptr;
    std::uint8_t* distorted_plane = nullptr;
    std::uint32_t stride = 0;
    // The engine's next frame's memory, which its copy into the GPU reads once committed: the planes go straight
    // there, rather than into libvmaf's picture and from there into this memory (add).
    s.check_pair(s.engine.staging(s.gpu, &reference_plane, &distorted_plane, &stride));
    if (stride == s.luma_row_bytes) {
        write(reference_plane, distorted_plane);
    } else {
        // A width whose rows the engine pads to four bytes: written packed, then copied row by row.
        for (std::vector<std::uint8_t>& buffer : s.packed) {
            buffer.resize(s.luma_bytes);
        }
        write(s.packed[0].data(), s.packed[1].data());
        const std::size_t rows = s.luma_bytes / s.luma_row_bytes;
        copy_packed_rows(s.packed[0].data(), s.luma_row_bytes, rows, reference_plane, stride);
        copy_packed_rows(s.packed[1].data(), s.luma_row_bytes, rows, distorted_plane, stride);
    }
    s.submit_done(s.engine.commit(s.gpu, 1));
}

bool GpuMetricsScorer::takes_shared() const { return state_->shared.has_value(); }

void GpuMetricsScorer::add_shared(GpuFrameStream& reference, int reference_slot, GpuFrameStream& test,
                                  int test_slot) {
    State& s = *state_;
    if (!s.shared) {
        throw std::logic_error("a decoder's pictures for a GPU scorer that shares no memory with it");
    }
    if (!s.reads_next()) {
        ++s.count;
        return;
    }
    const bool score = s.scores_next();
    // Waits for the slot, then the copies, each done before it returns, as
    // VulkanScorer's from NVIDIA's and AMD's decoders (vvdec-vulkan's
    // pictures do not come here).
    const SharedSlots::Next next = s.shared->next();
    if (s.shared_chroma) {
        // Each picture's planes in one copy on the GPU, those that a metric
        // reads of this pair: the source's U and V are the slot's first two
        // chroma planes, the test video's the next two (one decoder's memory:
        // base and distorted_base the same). The decoders hold the chroma, as
        // they are opened luma-only only where nothing reads it (plan_pair).
        const State::SharedChroma& chroma = *s.shared_chroma;
        const std::array<std::int64_t, 3> pitches{next.pitch, chroma.stride, chroma.stride};
        // The address of chroma plane `plane` (1 U, 2 V) as the slot's `index`th, 0 (not copied) where none reads it.
        const auto at = [&](unsigned plane, std::uint64_t base, std::uint64_t index) -> std::uint64_t {
            const bool read = (score && s.pairs_chroma()) || (s.vmaf_planes & (1U << plane)) != 0;
            return read ? base + chroma.offset + index * chroma.spacing : 0;
        };
        reference.copy_planes(reference_slot,
                              {score && s.reads_reference_luma() ? next.reference : 0, at(1, next.base, 0),
                               at(2, next.base, 1)},
                              pitches);
        if (score) {
            test.copy_planes(test_slot,
                             {s.reads_luma() ? next.distorted : 0, at(1, next.distorted_base, 2),
                              at(2, next.distorted_base, 3)},
                             pitches);
        }
    } else {
        if (s.reads_reference_luma()) {
            reference.copy_luma(reference_slot, next.reference, next.pitch);
        }
        test.copy_luma(test_slot, next.distorted, next.pitch);
    }
    s.submit_done(s.engine.commit(s.gpu, score ? 1 : 0));
}

std::map<std::string, std::vector<double>> GpuMetricsScorer::finish() {
    State& s = *state_;
    std::map<std::string, std::vector<double>> scores;
    if (s.submitted != 0) {
        s.check(s.engine.flush(s.gpu), "Scoring");
    }
    // The engine's rows are the pairs it was given: every pair with U or V, whose scores are every step-th's, else
    // those scored alone.
    const unsigned stride = s.vmaf_planes != 0 ? s.step : 1;
    std::vector<unsigned> scored;
    for (unsigned row = 0; row < s.submitted; row += stride) {
        scored.push_back(row);
    }
    std::vector<double> rows(s.submitted);
    const auto read = [&](const std::string& column_name, auto&& into) {
        std::vector<double>& column = scores[column_name];
        if (scored.empty()) {
            return;
        }
        s.check(into(rows.data()), "Reading " + column_name);
        for (const unsigned row : scored) {
            column.push_back(rows[row]);
        }
    };
    if (has(s.metrics, "ciede2000")) {
        read("ciede2000", [&](double* out) { return s.engine.v1_ciede_scores(s.gpu, out, s.submitted); });
    }
    if (has(s.metrics, "cambi")) {
        read("cambi", [&](double* out) { return s.engine.v1_cambi_scores(s.gpu, out, s.submitted); });
    }
    for (int plane = 0; plane < s.ms_ssim_planes; ++plane) {
        read(ms_ssim_features[plane],
             [&](double* out) { return s.engine.v1_ms_ssim_scores(s.gpu, out, s.submitted, plane); });
    }
    for (const auto& [key, plane] : {std::pair(vmaf_u_key, 1), std::pair(vmaf_v_key, 2)}) {
        if ((s.vmaf_planes & (1U << plane)) == 0) {
            continue;
        }
        std::vector<double>& column = scores[key];
        if (scored.empty()) {
            continue;
        }
        VulkanFeatures measured;
        measured.frames = scored;  // with U or V the engine's rows are the frames
        for (const unsigned frame : scored) {
            std::array<double, vulkan_feature_count> row{};
            if (const int error = s.engine.v1_vmaf_features(s.gpu, plane, frame, row.data()); error < 0) {
                s.check(error, "Reading " + std::string(key) + " for frame " + std::to_string(frame));
            }
            for (std::size_t feature = 0; feature < vulkan_feature_count; ++feature) {
                measured.columns[feature].push_back(row[feature]);
            }
        }
        column = vmaf_scores(s.vmaf_version, measured);
    }
    return scores;
}

}  // namespace vml
